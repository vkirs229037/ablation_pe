"""Загрузка Tabular EMBER и формирование выборок (раздел «Датасет» плана)."""
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

log = logging.getLogger("exp")


# ---------------------------------------------------------------- чтение CSV
def _read_meta(path) -> pd.DataFrame:
    """Первый проход: только метка и дата появления (если есть)."""
    wanted = {C.LABEL_COL, C.APPEARED_COL}
    meta = pd.read_csv(path, usecols=lambda c: c in wanted, dtype=str, low_memory=False)
    if C.LABEL_COL not in meta.columns:
        raise KeyError(f"В {path} нет столбца метки '{C.LABEL_COL}' (см. LABEL_COL в config.py)")
    meta[C.LABEL_COL] = pd.to_numeric(meta[C.LABEL_COL], errors="coerce").fillna(-1).astype(int)
    return meta


def _stratified_sample(positions: np.ndarray, labels: np.ndarray, frac: float, rng) -> np.ndarray:
    """Стратифицированная случайная подвыборка: доля frac из каждого класса."""
    chosen = []
    for cls in (0, 1):
        pos = positions[labels == cls]
        k = int(round(frac * len(pos)))
        chosen.append(rng.choice(pos, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


def _auto_cutoff(months: pd.Series) -> str:
    """Месяц-граница, при которой доля размеченных объектов в test ближе всего к TEMPORAL_TEST_FRACTION."""
    tail_share = months[::-1].cumsum()[::-1] / months.sum()  # доля объектов, появившихся в этом месяце и позже
    candidates = tail_share.iloc[1:]  # первый месяц не может быть границей: train-часть была бы пустой
    return str((candidates - C.TEMPORAL_TEST_FRACTION).abs().idxmin())


def _read_rows(path, part_of_row: np.ndarray, n_parts: int) -> list[pd.DataFrame]:
    """Второй проход по CSV чанками: сохраняются только выбранные строки.

    part_of_row[i] = номер части (0..n_parts-1) для строки i или -1, если строка не нужна.
    """
    parts = [[] for _ in range(n_parts)]
    offset = 0
    for chunk in pd.read_csv(path, chunksize=C.CSV_CHUNKSIZE, low_memory=False):
        sel = part_of_row[offset: offset + len(chunk)]
        chunk = chunk.assign(_row=np.arange(offset, offset + len(chunk)))
        for k in range(n_parts):
            mask = sel == k
            if mask.any():
                parts[k].append(chunk.loc[mask])
        offset += len(chunk)
        log.info("  прочитано строк: %d", offset)
    out = []
    for p in parts:
        df = pd.concat(p, ignore_index=True)
        df[C.LABEL_COL] = pd.to_numeric(df[C.LABEL_COL], errors="coerce").astype(int)
        out.append(df)
    return out


def load_parts() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Возвращает (train-часть, test-часть) — уже подвыборки 20% без неразмеченных."""
    rng = np.random.default_rng(C.DATA_SEED)
    info: dict = {}

    meta = _read_meta(C.TRAIN_CSV)
    labeled = meta[C.LABEL_COL].to_numpy() != -1
    info["train_csv_rows"] = len(meta)
    info["train_csv_unlabeled_removed"] = int((~labeled).sum())

    if C.TEST_CSV.exists():
        info["test_source"] = f"отдельный файл {C.TEST_CSV}"
        pos = np.flatnonzero(labeled)
        lab = meta[C.LABEL_COL].to_numpy()[pos]
        train_sel = _stratified_sample(pos, lab, C.SAMPLE_FRACTION, rng)
        part = np.full(len(meta), -1, dtype=np.int8)
        part[train_sel] = 0
        log.info("Чтение %s", C.TRAIN_CSV)
        (train_df,) = _read_rows(C.TRAIN_CSV, part, 1)

        tmeta = _read_meta(C.TEST_CSV)
        tlab_all = tmeta[C.LABEL_COL].to_numpy()
        tpos = np.flatnonzero(tlab_all != -1)
        test_sel = _stratified_sample(tpos, tlab_all[tpos], C.SAMPLE_FRACTION, rng)
        tpart = np.full(len(tmeta), -1, dtype=np.int8)
        tpart[test_sel] = 0
        log.info("Чтение %s", C.TEST_CSV)
        (test_df,) = _read_rows(C.TEST_CSV, tpart, 1)
    else:
        lab_all = meta[C.LABEL_COL].to_numpy()
        if C.APPEARED_COL in meta.columns:
            appeared = meta[C.APPEARED_COL].fillna("").astype(str).str[:7].to_numpy()  # "ГГГГ-ММ"
            months = pd.Series(appeared[labeled]).value_counts().sort_index()
            log.info("Размеченные объекты по месяцам появления:\n%s", months.to_string())
            cutoff = C.TEMPORAL_TEST_FROM or _auto_cutoff(months)
            is_test = appeared >= cutoff
            info["labeled_by_month"] = months.to_dict()
            info["test_source"] = (f"временно́е разбиение {C.TRAIN_CSV}: "
                                   f"{C.APPEARED_COL} >= {cutoff} -> test "
                                   f"({(is_test & labeled).sum() / labeled.sum():.1%} размеченных)")
            log.info("Граница test-части: %s", cutoff)
        else:
            log.warning("Нет %s и столбца '%s': test-часть выделяется случайно (не по времени)!",
                        C.TEST_CSV, C.APPEARED_COL)
            is_test = np.zeros(len(meta), dtype=bool)
            pos = np.flatnonzero(labeled)
            _, test_pos = train_test_split(pos, test_size=C.FALLBACK_TEST_FRACTION,
                                           stratify=lab_all[pos], random_state=C.DATA_SEED)
            is_test[test_pos] = True
            info["test_source"] = "случайное стратифицированное разбиение (нет столбца даты)"
        part = np.full(len(meta), -1, dtype=np.int8)
        for k, mask in enumerate([labeled & ~is_test, labeled & is_test]):
            pos = np.flatnonzero(mask)
            if len(pos) == 0:
                raise ValueError("Одна из частей пуста — проверьте TEMPORAL_TEST_FROM в config.py")
            part[_stratified_sample(pos, lab_all[pos], C.SAMPLE_FRACTION, rng)] = k
        log.info("Чтение %s", C.TRAIN_CSV)
        train_df, test_df = _read_rows(C.TRAIN_CSV, part, 2)

    for name, df in [("train", train_df), ("test", test_df)]:
        y = df[C.LABEL_COL].to_numpy()
        info[f"{name}_part_size"] = len(df)
        info[f"{name}_part_malware_share"] = float(y.mean())
        log.info("%s-часть (20%%): %d объектов, доля ВПО %.3f", name, len(df), y.mean())
    return train_df, test_df, info


# ---------------------------------------------------------------- формирование выборок
def undersample(y: np.ndarray, rng) -> np.ndarray:
    """Индексы сбалансированной 50/50 выборки (undersampling класса большинства)."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(len(pos), len(neg))
    idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
    return np.sort(idx)


def with_malware_share(y: np.ndarray, share: float, rng) -> np.ndarray:
    """Все легитимные объекты + столько случайных ВПО, чтобы их доля была `share`."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_mal = int(round(len(neg) * share / (1 - share)))
    if n_mal > len(pos):
        log.warning("ВПО не хватает для доли %.2f: уменьшаю число легитимных", share)
        n_mal = len(pos)
        neg = rng.choice(neg, int(round(n_mal * (1 - share) / share)), replace=False)
    idx = np.concatenate([neg, rng.choice(pos, n_mal, replace=False)])
    return np.sort(idx)


def make_splits(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Обучающая (50/50), валидационная (5/95), тестовая A (50/50), тестовая B (5/95) ×10."""
    rng = np.random.default_rng(C.DATA_SEED + 1)
    y_tr = train_df[C.LABEL_COL].to_numpy()
    idx_fit, idx_valpool = train_test_split(
        np.arange(len(train_df)), test_size=C.VAL_FRACTION, stratify=y_tr, random_state=C.DATA_SEED)
    train_idx = idx_fit[undersample(y_tr[idx_fit], rng)]
    val_idx = idx_valpool[with_malware_share(y_tr[idx_valpool], C.VAL_MALWARE_SHARE, rng)]

    y_te = test_df[C.LABEL_COL].to_numpy()
    test_a = undersample(y_te, rng)
    test_b = []
    for v in range(C.TEST_B_VARIANTS):
        rng_v = np.random.default_rng(C.DATA_SEED + 1000 + v)
        test_b.append(with_malware_share(y_te, C.TEST_B_MALWARE_SHARE, rng_v))
    # в матрицу признаков теста идут только объекты, попавшие в A или хотя бы в один B
    test_pool = np.unique(np.concatenate([test_a, *test_b]))
    remap = {old: new for new, old in enumerate(test_pool)}
    return {
        "train": train_df.iloc[train_idx].reset_index(drop=True),
        "val": train_df.iloc[val_idx].reset_index(drop=True),
        "test": test_df.iloc[test_pool].reset_index(drop=True),
        "test_a_idx": np.array([remap[i] for i in test_a]),
        "test_b_idx": [np.array([remap[i] for i in b]) for b in test_b],
    }
