"""Загрузка официального EMBER 2024 и формирование выборок плана V2.

Источник — сырые *.jsonl (только метаданные) и векторизованные thrember
X_<subset>.dat. Строки обоих источников должны идти в одном порядке.
Дубликаты удаляются по sha256 (баг EMBER 2024 с CAPA), затем из каждой
недели train-части берётся 50% файлов. Недели 1-40 — обучение,
41-46 — ранняя остановка (5/95), 47-52 — подбор порога (50/50).
Тест A — 50/50, тест B — 5/95 (10 вариантов), challenge — 5% challenge
и 95% легитимных из test-части (общих с B).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from . import config as C

log = logging.getLogger("exp")

_WEEK_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_")


# ---------------------------------------------------------------- файлы EMBER
def jsonl_paths(subset: str) -> list[Path]:
    """Файлы сырых признаков подмножества в том же порядке, что у thrember."""
    paths = sorted(p for p in C.DATA_DIR.glob("*.jsonl") if subset in p.name)
    if not paths:
        raise FileNotFoundError(
            f"В {C.DATA_DIR} нет *.jsonl для '{subset}'. "
            "Нужны официальные сырые файлы EMBER 2024 (Win32, Win64, Dot_Net)."
        )
    return paths


def vector_rows(path: Path) -> int:
    """Число строк в X_<subset>.dat по размеру файла."""
    if not path.exists():
        raise FileNotFoundError(
            f"Нет {path}. Сначала выполните векторизацию EMBER 2024 пакетом thrember "
            "(этап vectorize или thrember.create_vectorized_features)."
        )
    size = path.stat().st_size
    row_bytes = 4 * C.EXPECTED_DIM
    if size % row_bytes:
        raise ValueError(
            f"Размер {path} ({size} байт) не делится на {row_bytes}: "
            f"ожидается float32-вектор EMBER v3 размерности {C.EXPECTED_DIM}."
        )
    return size // row_bytes


def open_vector(subset: str):
    """Открыть X_<subset>.dat как memmap."""
    path = C.VECTOR_FILE[subset]
    n = vector_rows(path)
    return np.memmap(path, dtype=np.float32, mode="r", shape=(n, C.EXPECTED_DIM))


def week_start(path: Path) -> str:
    """Дата начала недели из имени официального файла EMBER 2024."""
    m = _WEEK_RE.match(path.name)
    if not m:
        raise ValueError(
            f"Не удалось извлечь неделю из имени {path.name}. "
            "Ожидается формат ГГГГ-ММ-ДД_ГГГГ-ММ-ДД_..._train.jsonl."
        )
    return m.group(1)


def _week_starts(paths: list[Path]) -> list[str]:
    return [week_start(p) for p in paths]


def _week_map(paths: list[Path], offset: int = 0) -> dict[str, int]:
    starts = sorted(set(_week_starts(paths)))
    return {d: offset + i for i, d in enumerate(starts)}


# ---------------------------------------------------------------- чтение метаданных
def read_subset(subset: str) -> dict:
    """Прочитать метаданные subset, отфильтровать PE и убрать дубли по sha256.

    Возвращает массив номеров строк в X_<subset>.dat, метки, недели и (для
    challenge) family / family_confidence / sha256. Дубликаты удаляются
    глобально внутри subset; сохраняется первое вхождение.
    """
    paths = jsonl_paths(subset)
    n_x = vector_rows(C.VECTOR_FILE[subset])

    if subset == "challenge":
        week_of_path = {p: -1 for p in paths}
    else:
        wmap = _week_map(paths, offset=C.EXPECTED_TRAIN_WEEKS if subset == "test" else 0)
        week_of_path = {p: wmap[_WEEK_RE.match(p.name).group(1)] for p in paths}
        n_weeks = len(wmap)
        expected = C.EXPECTED_TRAIN_WEEKS if subset == "train" else C.EXPECTED_TEST_WEEKS
        if n_weeks != expected:
            raise ValueError(
                f"В {subset}-части найдено {n_weeks} недель, а по плану EMBER 2024 "
                f"должно быть {expected}. Проверьте состав скачанных файлов."
            )

    rows: list[int] = []
    labels: list[int] = []
    weeks: list[int] = []
    sha_list: list[str] = []
    family: list[str] = []
    family_conf: list[float] = []
    seen: set[str] = set()
    keep_meta = subset == "challenge"

    total = 0
    duplicates = 0
    filtered = 0
    for path in paths:
        week = week_of_path[path]
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = total
                total += 1
                obj = json.loads(line)

                label = obj.get(C.LABEL_FIELD)
                if label is None:
                    filtered += 1
                    continue
                try:
                    label = int(label)
                except (TypeError, ValueError):
                    filtered += 1
                    continue
                if label not in (0, 1):
                    filtered += 1
                    continue

                file_type = obj.get(C.FILE_TYPE_FIELD)
                if isinstance(file_type, str):
                    file_type = file_type.strip()
                if file_type not in C.PE_TYPES:
                    filtered += 1
                    continue

                sha = obj.get(C.SHA256_FIELD)
                if not sha:
                    raise KeyError(f"В записи {path.name} (строка {row}) нет {C.SHA256_FIELD}")
                sha = str(sha).strip().lower()
                if sha in seen:
                    duplicates += 1
                    continue
                seen.add(sha)

                rows.append(row)
                labels.append(label)
                weeks.append(week)
                if keep_meta:
                    fam = obj.get(C.FAMILY_FIELD)
                    conf = obj.get(C.FAMILY_CONFIDENCE_FIELD)
                    sha_list.append(str(sha))
                    family.append("" if fam is None else str(fam))
                    try:
                        family_conf.append(np.nan if conf is None else float(conf))
                    except (TypeError, ValueError):
                        family_conf.append(np.nan)

    if total != n_x:
        raise ValueError(
            f"Число строк в {subset}-JSONL ({total}) не совпадает с числом строк "
            f"в {C.VECTOR_FILE[subset]} ({n_x}). X_*.dat должен быть получен thrember "
            "из тех же самых сырых файлов и в том же порядке."
        )

    log.info("%s: всего строк %d, после PE/меток %d, дубликатов по sha256 %d, "
             "отброшено (не PE или без метки) %d; недель: %d",
             subset, total, len(rows), duplicates, filtered, len(set(weeks)))
    return {
        "subset": subset,
        "paths": paths,
        "rows": np.asarray(rows, dtype=np.int64),
        "label": np.asarray(labels, dtype=np.int8),
        "week": np.asarray(weeks, dtype=np.int16),
        "sha256": np.asarray(sha_list) if keep_meta else None,
        "family": np.asarray(family) if keep_meta else None,
        "family_confidence": np.asarray(family_conf, dtype=np.float32) if keep_meta else None,
        "stats": {
            "rows_total": total,
            "rows_kept": len(rows),
            "duplicates_sha256": duplicates,
            "filtered_not_pe_or_unlabeled": filtered,
        },
    }


# ---------------------------------------------------------------- выборки
def _sample(idx: np.ndarray, k: int, rng) -> np.ndarray:
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    return rng.choice(idx, size=k, replace=False)


# Необходимо из-за 1) удаления дубликатов по sha256 2) удаления 50% из каждой недели для уменьшения обучающей выборки
def balance_50_50(idx: np.ndarray, y: np.ndarray, rng) -> np.ndarray:
    """Случайная сбалансированная 50/50 подвыборка (min класса с обеих сторон)."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    k = min(len(pos), len(neg))
    if k == 0:
        raise ValueError("В выборке отсутствует один из классов — нельзя сделать 50/50")
    if len(pos) == len(neg):
        return np.sort(idx)
    return np.sort(np.concatenate([_sample(pos, k, rng), _sample(neg, k, rng)]))


def with_malware_share(idx: np.ndarray, y: np.ndarray, share: float, rng) -> np.ndarray:
    """Все легитимные + случайные ВПО до заданной доли (5/95 и т.п.)."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("В выборке отсутствует один из классов")
    n_mal = int(round(len(neg) * share / (1.0 - share)))
    if n_mal > len(pos):
        log.warning("ВПО не хватает для доли %.3f: всего %d, нужно %d; "
                    "уменьшаю число легитимных", share, len(pos), n_mal)
        n_mal = len(pos)
        n_neg = int(round(n_mal * (1.0 - share) / share))
        neg = _sample(neg, min(n_neg, len(neg)), rng)
    return np.sort(np.concatenate([neg, _sample(pos, n_mal, rng)]))


def weekly_sample(week: np.ndarray, fraction: float, rng) -> np.ndarray:
    """Индексы случайной доли fraction из каждой недели."""
    chosen = []
    for w in np.unique(week):
        idx = np.flatnonzero(week == w)
        chosen.append(_sample(idx, int(round(fraction * len(idx))), rng))
    return np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, dtype=np.int64)


def challenge_with_legit(chal: dict, test: dict, share: float, rng) -> dict:
    """Официальный challenge + 95% легитимных из test-части (общие с B).

    Как в плане: все PE-файлы challenge считаются вредоносными, число
    легитимных подбирается так, чтобы доля challenge была share.
    """
    n_chal = len(chal["rows"])
    n_legit = int(round(n_chal * (1.0 - share) / share))
    benign = np.flatnonzero(test["label"] == 0)
    if n_legit > len(benign):
        log.warning("Легитимных в test-части %d, а для доли %.3f нужно %d: использую все",
                    len(benign), share, n_legit)
        n_legit = len(benign)
    legit = _sample(benign, n_legit, rng)

    # Первые строки — challenge, затем легитимные (в порядке test-части).
    rows = np.concatenate([chal["rows"], test["rows"][legit]])
    labels = np.concatenate([chal["label"], np.zeros(len(legit), dtype=np.int8)])
    family = np.concatenate([chal["family"], np.full(len(legit), "", dtype=chal["family"].dtype)])
    conf = np.concatenate([chal["family_confidence"], np.full(len(legit), np.nan, dtype=np.float32)])
    sha = np.concatenate([chal["sha256"], np.full(len(legit), "", dtype=chal["sha256"].dtype)])
    return {
        "rows_challenge": chal["rows"],
        "rows_legit": test["rows"][legit],
        "label": labels,
        "family": family,
        "family_confidence": conf,
        "sha256": sha,
    }


def make_splits(train: dict, test: dict, chal: dict) -> dict:
    """Сформировать все выборки плана и вернуть индексы/метаданные."""
    rng = np.random.default_rng(C.DATA_SEED + 1)
    y_tr, weeks = train["label"], train["week"]

    # 50% из каждой недели train-части (все 52 недели).
    sampled = weekly_sample(weeks, C.TRAIN_WEEK_FRACTION, rng)
    tr_idx = sampled[weeks[sampled] < C.TRAIN_WEEKS]
    es_idx = sampled[(weeks[sampled] >= C.TRAIN_WEEKS)
                     & (weeks[sampled] < C.TRAIN_WEEKS + C.EARLY_STOP_WEEKS)]
    cal_idx = sampled[weeks[sampled] >= C.TRAIN_WEEKS + C.EARLY_STOP_WEEKS]

    # Балансы окон: train 50/50, ранняя остановка 5/95, калибровка 50/50.
    train_idx = balance_50_50(tr_idx, y_tr, rng)
    es_idx = with_malware_share(es_idx, y_tr, C.VALIDATION_ES_MALWARE_SHARE, rng)
    cal_idx = balance_50_50(cal_idx, y_tr, rng)

    y_te = test["label"]
    all_test = np.arange(len(y_te))
    test_a = balance_50_50(all_test, y_te, rng)
    test_b = []
    for v in range(C.TEST_B_VARIANTS):
        rng_v = np.random.default_rng(C.DATA_SEED + 1000 + v)
        test_b.append(with_malware_share(all_test, y_te, C.TEST_B_MALWARE_SHARE, rng_v))

    challenge = challenge_with_legit(
        chal, test, C.CHALLENGE_MALWARE_SHARE,
        np.random.default_rng(C.CHALLENGE_LEGIT_SEED),
    )

    return {
        "train": train_idx,
        "val_es": es_idx,
        "val_cal": cal_idx,
        "test_pool": all_test,
        "test_a": test_a,
        "test_b": test_b,
        "challenge": challenge,
    }
