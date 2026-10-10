"""Группы признаков, кодирование и масштабирование (раздел «Группы признаков и предобработка»).

Все препроцессоры (OneHotEncoder, MultiLabelBinarizer, топ-20 секций, словари props и
директорий, StandardScaler) обучаются только на обучающей выборке в fit(); к остальным
выборкам применяется только transform(). HashingVectorizer обучения не требует.

Столбцы итоговой матрицы идут группами в порядке GROUP_ORDER, поэтому каждая группа —
непрерывный диапазон столбцов (group_slices). Для каждого столбца хранится его имя
(feature_names) и исходный признак, из которого он получен (origins) — это нужно для
агрегации SHAP-значений.
"""
import logging
import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler

from . import config as C
from .utils import parse_value, to_numeric

log = logging.getLogger("exp")


def identity_analyzer(tokens):
    """Анализатор HashingVectorizer: список токенов передаётся как есть."""
    return tokens


def _log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0, None))


# ---------------------------------------------------------------- разбор сложных полей
# Поддерживаются два формата:
#   1) оригинальный EMBER (JSON-списки и словари);
#   2) Tabular EMBER с Kaggle: значения через "|", у имён удалены гласные, например
#      sections:        ".txt_s_26600|.txt_e_6.53|.txt_vs_26100|.txt_CNT_CD|.txt_MM_XCT|.rsrc_s_..."
#      datadirectories: "XPRT_TBL_s_0|XPRT_TBL_va_0|MPRT_TBL_s_200|MPRT_TBL_va_35300|..."
#      imports:         "KRNL32_StFlTm|KRNL32_CmprFlTm|..."  (библиотека_функция)
#      exports, coff.characteristics, optional.dll_characteristics: "A|B|C";  histogram и др.: "1|2|3"
def _is_structured(v) -> bool:
    return isinstance(v, str) and v.lstrip()[:1] in ("[", "{")


def _pipe(v) -> list[str]:
    if not isinstance(v, str):
        return []
    return [t for t in v.split("|") if t]


# флаги исполняемой и записываемой секции в обоих форматах (в Tabular EMBER гласные удалены)
EXEC_FLAGS = {"MEM_EXECUTE", "MM_XCT"}
WRITE_FLAGS = {"MEM_WRITE", "MM_WRT"}

_FIELD_RE = re.compile(r"^(?P<name>.*)_(?P<key>s|e|vs|va)_(?P<val>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")


def _sections_list(v) -> list[dict]:
    """Список секций: [{"name", "size", "entropy", "vsize", "props"}, ...]."""
    if _is_structured(v):
        obj = parse_value(v)
        if isinstance(obj, dict):  # формат {"entry": ..., "sections": [...]}
            obj = obj.get("sections", [])
        return [s for s in obj if isinstance(s, dict)] if isinstance(obj, list) else []
    secs: list[dict] = []
    cur = None
    for tok in _pipe(v):
        m = _FIELD_RE.match(tok)
        if m and m["key"] == "s":  # "<имя>_s_<размер>" начинает новую секцию
            cur = {"name": m["name"], "size": float(m["val"]), "entropy": 0.0, "vsize": 0.0, "props": []}
            secs.append(cur)
        elif cur is None:
            continue
        elif m and m["name"] == cur["name"] and m["key"] in ("e", "vs"):
            cur["entropy" if m["key"] == "e" else "vsize"] = float(m["val"])
        elif tok.startswith(cur["name"] + "_"):  # флаг props: "<имя>_<флаг>"
            cur["props"].append(tok[len(cur["name"]) + 1:])
    return secs


def _datadirs_list(v) -> list[dict]:
    """Список директорий: [{"name", "size", "virtual_address"}, ...]."""
    if _is_structured(v):
        obj = parse_value(v)
        return [d for d in obj if isinstance(d, dict) and "name" in d] if isinstance(obj, list) else []
    dirs: dict[str, dict] = {}
    for tok in _pipe(v):
        m = _FIELD_RE.match(tok)
        if m and m["key"] in ("s", "va"):
            d = dirs.setdefault(m["name"], {"name": m["name"], "size": 0.0, "virtual_address": 0.0})
            d["size" if m["key"] == "s" else "virtual_address"] = float(m["val"])
    return list(dirs.values())


def _str_list(v) -> list[str]:
    if _is_structured(v):
        obj = parse_value(v)
        return [str(t) for t in obj] if isinstance(obj, (list, tuple)) else []
    return _pipe(v)


def _import_tokens(v) -> list[str]:
    """Токен импорта — пара библиотека+функция («kernel32.dll:Sleep» или «KRNL32_Slp» в Tabular EMBER)."""
    if _is_structured(v):
        obj = parse_value(v)
        if isinstance(obj, dict):
            return [f"{str(lib).lower()}:{fn}" for lib, fns in obj.items() for fn in (fns or [])]
        return [str(t) for t in obj] if isinstance(obj, (list, tuple)) else []
    return _pipe(v)


_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_numbers(v) -> np.ndarray:
    """Числовой список из строки любого вида: "[1, 2, 3]", "[1 2 3]" (repr numpy), "1;2;3" и т.п."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=np.float64)
    if not isinstance(v, str):
        return np.zeros(0)
    return np.array(_NUM_RE.findall(v), dtype=np.float64)


def _num_list(v, length: int) -> np.ndarray:
    arr = _parse_numbers(v)[:length]
    out = np.zeros(length, dtype=np.float64)
    out[: len(arr)] = arr
    return out


class FeatureBuilder:
    def __init__(self, columns):
        self.col = self._resolve_columns(list(columns))

    # ------------------------------------------------------------ поиск столбцов
    @staticmethod
    def _resolve_columns(columns: list[str]) -> dict[str, str]:
        names = (C.HEADER_NUMERIC + C.HEADER_CATEGORICAL
                 + C.HEADER_FLAGS + [C.HEADER_SECTIONS, C.HEADER_DATADIRS]
                 + C.STRINGS_NUMERIC + [C.STRINGS_DIST] + C.BYTES_LISTS
                 + [C.API_IMPORTS, C.API_EXPORTS])
        found, problems = {}, []
        for name in names:
            if name in C.COLUMN_ALIASES:
                found[name] = C.COLUMN_ALIASES[name]
            elif name in columns:
                found[name] = name
            else:
                cand = [c for c in columns if c.endswith("." + name) or c.endswith("_" + name)]
                if len(cand) == 1:
                    found[name] = cand[0]
                else:
                    problems.append(f"{name}: кандидаты {cand or 'не найдены'}")
        if problems:
            raise KeyError("Не удалось однозначно найти столбцы (укажите COLUMN_ALIASES в config.py):\n  "
                           + "\n  ".join(problems))
        renamed = {k: v for k, v in found.items() if k != v}
        if renamed:
            log.info("Сопоставление столбцов: %s", renamed)
        return found

    def _get(self, df, name):
        return df[self.col[name]]

    # ------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        y = df[C.LABEL_COL].to_numpy()

        # One-hot для одиночных строковых признаков
        cats = self._categorical_frame(df)
        self.ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=C.OHE_MIN_FREQUENCY,
                                 sparse_output=True, dtype=np.float32).fit(cats)

        # MultiLabelBinarizer для наборов флагов (coff.characteristics, optional.dll_characteristics)
        self.mlb = {}
        for name in C.HEADER_FLAGS:
            self.mlb[name] = MultiLabelBinarizer(sparse_output=True).fit(
                [_str_list(v) for v in self._get(df, name)])
            log.info("Флаги %s (%d): %s", name, len(self.mlb[name].classes_), list(self.mlb[name].classes_))

        # Секции: топ-K имён (по числу файлов, где имя встречается), словарь props
        name_cnt, props_cnt = Counter(), Counter()
        for v in self._get(df, C.HEADER_SECTIONS):
            secs = _sections_list(v)
            name_cnt.update({str(s.get("name", "")) for s in secs})
            for s in secs:
                props_cnt.update(s.get("props") or [])
        if not name_cnt:
            raise ValueError(f"Признак 'sections' не распознан ни в одной строке. Пример: "
                             f"{str(self._get(df, C.HEADER_SECTIONS).iloc[0])[:300]!r}")
        self.top_sections = [n for n, _ in name_cnt.most_common(C.TOP_SECTIONS)]
        self.props_vocab = [p for p, _ in props_cnt.most_common()]
        log.info("Топ-%d секций: %s", C.TOP_SECTIONS, self.top_sections)
        log.info("Возможные значения props (%d): %s", len(self.props_vocab), self.props_vocab)

        # Директории: словарь имён из обучающей выборки (в PE их 15)
        dd_names: dict[str, None] = {}
        for v in self._get(df, C.HEADER_DATADIRS):
            for d in _datadirs_list(v):
                dd_names.setdefault(str(d["name"]), None)
        self.datadir_names = list(dd_names)
        if not self.datadir_names:
            raise ValueError(f"Признак 'datadirectories' не распознан. Пример: "
                             f"{str(self._get(df, C.HEADER_DATADIRS).iloc[0])[:300]!r}")
        if len(self.datadir_names) != 15:
            log.warning("Найдено %d директорий вместо 15: %s", len(self.datadir_names), self.datadir_names)

        # Длины числовых списков
        # Длины числовых списков: проверяются по обучающей выборке, иначе группа может
        # молча оказаться пустой (так было бы, если формат строки не распознан)
        self.list_len = {}
        for name in C.BYTES_LISTS + [C.STRINGS_DIST]:
            col = self._get(df, name)
            lens = np.array([len(_parse_numbers(v)) for v in col.head(2000)])
            expected = C.LIST_LENGTHS[name]
            bad = float(np.mean(lens != expected))
            if bad > 0.01:
                sample = next((v for v in col.head(2000) if isinstance(v, str)), col.iloc[0])
                raise ValueError(
                    f"Признак '{name}': ожидалось {expected} чисел в строке, но у {bad:.0%} объектов длина другая "
                    f"(встречаются длины {sorted(set(lens.tolist()))[:10]}). Пример значения: {str(sample)[:300]!r}")
            self.list_len[name] = expected
        log.info("Числовые списки распознаны: %s", self.list_len)

        self.hash_imports = HashingVectorizer(n_features=C.HASH_IMPORTS, analyzer=identity_analyzer,
                                              alternate_sign=False, norm=None, dtype=np.float32)
        self.hash_exports = HashingVectorizer(n_features=C.HASH_EXPORTS, analyzer=identity_analyzer,
                                              alternate_sign=False, norm=None, dtype=np.float32)

        # Немасштабированная матрица train -> StandardScaler(with_mean=False)
        X_raw = self._build(df, record_names=True)
        self.scaler = StandardScaler(with_mean=False).fit(X_raw)
        self.hash_reverse = self._hash_reverse_table(df, y)
        log.info("Признаков всего: %d; по группам: %s", X_raw.shape[1],
                 {g: e - s for g, (s, e) in self.group_slices.items()})
        return self

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        X = self.scaler.transform(self._build(df, record_names=False))
        return sp.csr_matrix(X, dtype=np.float32)

    # ------------------------------------------------------------ сборка матрицы
    def _categorical_frame(self, df):
        return pd.DataFrame({n: self._get(df, n).fillna("<NA>").astype(str) for n in C.HEADER_CATEGORICAL})

    def _build(self, df: pd.DataFrame, record_names: bool) -> sp.csr_matrix:
        blocks, names, origins, slices = [], [], [], {}
        start = 0
        for group in C.GROUP_ORDER:
            g_blocks = getattr(self, f"_group_{group}")(df)
            for mat, n, o in g_blocks:
                blocks.append(sp.csr_matrix(mat, dtype=np.float32))
                names += n
                origins += o
            end = start + sum(b.shape[1] for b in blocks[len(blocks) - len(g_blocks):])
            slices[group] = (start, end)
            start = end
        if record_names:
            self.feature_names, self.origins, self.group_slices = names, origins, slices
        return sp.hstack(blocks, format="csr", dtype=np.float32)

    def _group_headers(self, df):
        out = []
        # числовые скаляры (+ log(1+x) для размеров и счётчиков)
        num = np.column_stack([
            _log1p(to_numeric(self._get(df, n))) if n in C.HEADER_LOG else to_numeric(self._get(df, n))
            for n in C.HEADER_NUMERIC])
        out.append((num, list(C.HEADER_NUMERIC), list(C.HEADER_NUMERIC)))

        # one-hot
        ohe = self.ohe.transform(self._categorical_frame(df))
        ohe_names = list(self.ohe.get_feature_names_out(C.HEADER_CATEGORICAL))
        # имена выходных столбцов OneHotEncoder имеют вид "<признак>_<значение>"
        ohe_orig = [next(f for f in C.HEADER_CATEGORICAL if n.startswith(f + "_")) for n in ohe_names]
        out.append((ohe, ohe_names, ohe_orig))

        # наборы флагов (неизвестные в train флаги отбрасываются)
        for name in C.HEADER_FLAGS:
            mlb = self.mlb[name]
            known = set(mlb.classes_)
            flags = [[t for t in _str_list(v) if t in known] for v in self._get(df, name)]
            out.append((mlb.transform(flags), [f"{name}={c}" for c in mlb.classes_], [name] * len(mlb.classes_)))

        out.append(self._sections_block(df))
        out.append(self._datadirs_block(df))
        return out

    def _sections_block(self, df):
        top = {n: i for i, n in enumerate(self.top_sections)}
        props = {p: j for j, p in enumerate(self.props_vocab)}
        P = len(self.props_vocab)
        per = 4 + P  # size, vsize, entropy, count, флаги props
        n_top = len(self.top_sections) * per
        names = []
        for n in self.top_sections:
            names += [f"{n}_size", f"{n}_vsize", f"{n}_entropy", f"{n}_count"] + [f"{n}_{p}" for p in self.props_vocab]
        names += ["other_sections_count", "other_sections_size", "other_sections_max_entropy",
                  "other_sections_exec_write", "sections_count", "sections_max_entropy", "sections_mean_entropy"]
        M = np.zeros((len(df), n_top + 7), dtype=np.float64)
        for r, v in enumerate(self._get(df, C.HEADER_SECTIONS)):
            secs = _sections_list(v)
            seen = set()
            ents = []
            o_cnt = o_size = 0.0
            o_ent = 0.0
            o_xw = 0.0
            for s in secs:
                name = str(s.get("name", ""))
                ent = float(s.get("entropy") or 0.0)
                size = float(s.get("size") or 0.0)
                pr = s.get("props") or []
                ents.append(ent)
                if name in top:
                    base = top[name] * per
                    M[r, base + 3] += 1  # {имя}_count
                    if name not in seen:  # в {имя}_* — первая секция с этим именем
                        seen.add(name)
                        M[r, base + 0] = _log1p(np.array(size))
                        M[r, base + 1] = _log1p(np.array(float(s.get("vsize") or 0.0)))
                        M[r, base + 2] = ent
                        for p in pr:
                            if p in props:
                                M[r, base + 4 + props[p]] = 1.0
                        continue
                # секции не из топ-20 и повторы имён -> «прочие»
                o_cnt += 1
                o_size += size
                o_ent = max(o_ent, ent)
                if set(pr) & EXEC_FLAGS and set(pr) & WRITE_FLAGS:
                    o_xw = 1.0
            M[r, n_top:n_top + 4] = [o_cnt, _log1p(np.array(o_size)), o_ent, o_xw]
            M[r, n_top + 4:] = [len(secs), max(ents) if ents else 0.0, np.mean(ents) if ents else 0.0]
        # log(1+x) для счётчиков
        for i in range(len(self.top_sections)):
            M[:, i * per + 3] = _log1p(M[:, i * per + 3])
        M[:, n_top] = _log1p(M[:, n_top])
        M[:, n_top + 4] = _log1p(M[:, n_top + 4])
        return M, names, [C.HEADER_SECTIONS] * len(names)

    def _datadirs_block(self, df):
        idx = {n: i for i, n in enumerate(self.datadir_names)}
        M = np.zeros((len(df), 2 * len(idx)), dtype=np.float64)
        for r, v in enumerate(self._get(df, C.HEADER_DATADIRS)):
            for d in _datadirs_list(v):
                if str(d.get("name")) in idx:
                    i = idx[str(d["name"])]
                    M[r, 2 * i] = float(d.get("size") or 0)
                    M[r, 2 * i + 1] = float(d.get("virtual_address") or 0)
        names = [f"{n}_{k}" for n in self.datadir_names for k in ("size", "virtual_address")]
        return _log1p(M), names, [C.HEADER_DATADIRS] * len(names)

    def _distribution(self, df, name):
        L = self.list_len[name]
        M = np.vstack([_num_list(v, L) for v in self._get(df, name)]) if len(df) else np.zeros((0, L))
        if C.NORMALIZE_DISTRIBUTIONS:
            s = M.sum(axis=1, keepdims=True)
            M = np.divide(M, s, out=np.zeros_like(M), where=s > 0)
        return M, [f"{name}_{i}" for i in range(L)], [name] * L

    def _group_strings(self, df):
        num = np.column_stack([
            _log1p(to_numeric(self._get(df, n))) if n in C.STRINGS_LOG else to_numeric(self._get(df, n))
            for n in C.STRINGS_NUMERIC])
        return [(num, list(C.STRINGS_NUMERIC), list(C.STRINGS_NUMERIC)),
                self._distribution(df, C.STRINGS_DIST)]

    def _group_bytes(self, df):
        return [self._distribution(df, n) for n in C.BYTES_LISTS]

    def _group_api(self, df):
        imp = self.hash_imports.transform([_import_tokens(v) for v in self._get(df, C.API_IMPORTS)])
        exp = self.hash_exports.transform([_str_list(v) for v in self._get(df, C.API_EXPORTS)])
        imp.data = np.log1p(imp.data)
        exp.data = np.log1p(exp.data)
        return [(imp, [f"imports#{i}" for i in range(C.HASH_IMPORTS)], [C.API_IMPORTS] * C.HASH_IMPORTS),
                (exp, [f"exports#{i}" for i in range(C.HASH_EXPORTS)], [C.API_EXPORTS] * C.HASH_EXPORTS)]

    # ------------------------------------------------------------ обратная таблица хеширования
    def _hash_reverse_table(self, df, y) -> dict:
        """столбец -> [(токен, число файлов ВПО, число легитимных файлов), ...] по обучающей выборке."""
        table = {}
        for feat, vec, parse in [(C.API_IMPORTS, self.hash_imports, _import_tokens),
                                 (C.API_EXPORTS, self.hash_exports, _str_list)]:
            cnt = {0: Counter(), 1: Counter()}
            for v, label in zip(self._get(df, feat), y):
                cnt[int(label)].update(set(parse(v)))
            tokens = sorted(set(cnt[0]) | set(cnt[1]))
            if not tokens:
                if feat == C.API_IMPORTS:  # импорты есть почти у всех PE-файлов: пусто = формат не распознан
                    raise ValueError(f"Признак 'imports' не распознан. Пример: {str(self._get(df, feat).iloc[0])[:300]!r}")
                log.warning("В обучающей выборке нет ни одного токена '%s'", feat)
                table[feat] = {}
                continue
            buckets = vec.transform([[t] for t in tokens]).tocsr().indices  # ровно один столбец на токен
            by_bucket: dict[int, list] = {}
            for t, b in zip(tokens, buckets):
                by_bucket.setdefault(int(b), []).append((t, cnt[1][t], cnt[0][t]))
            for b in by_bucket:
                by_bucket[b].sort(key=lambda x: -(x[1] + x[2]))
            table[feat] = by_bucket
        return table

    def column_label(self, j: int) -> str:
        """Читаемое имя столбца; для хешированных — доминирующий токен или список при коллизии."""
        name = self.feature_names[j]
        if "#" not in name:
            return name
        feat, b = name.split("#")
        entries = self.hash_reverse.get(feat, {}).get(int(b), [])
        if not entries:
            return f"{name} (нет токенов в train)"
        total = sum(m + n for _, m, n in entries)
        top_t, m, n = entries[0]
        if total and (m + n) / total >= 0.8:  # один токен даёт ≥80% вхождений в столбец
            return f"{feat}[{top_t}]"
        return f"{feat}[{' | '.join(t for t, _, _ in entries[:3])}{' | …' if len(entries) > 3 else ''}]"
