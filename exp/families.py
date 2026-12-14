"""Пропуски ВПО (FN) по семействам на challenge-выборке (раздел «Тестирование»).

Семейство берётся из метаданных EMBER 2024 (family); если
family_confidence < 0.5, семейство считается неуказанным. Для 15 самых
частых семейств (не менее 10 файлов) считается доля пропущенных файлов
(1 − recall) по всем ВПО challenge; усреднение по 3 seed.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C
from .prepared import Prepared
from .utils import load_json

log = logging.getLogger("exp")


def challenge_families(data: Prepared) -> np.ndarray:
    """Семейство для каждой строки challenge-выборки (с учётом confidence)."""
    fam = data.challenge_meta["family"].astype(str)
    conf = data.challenge_meta["family_confidence"].astype(float)
    ok = (conf >= C.FAMILY_CONFIDENCE_MIN) & (fam != "") & (fam != "None") & (fam != "nan")
    return np.where(ok, fam, C.FAMILY_UNSPECIFIED)


def selected_families(fam_mal: np.ndarray) -> list[str]:
    """15 самых частых семейств (>= FAMILY_MIN_COUNT) + «не указано»."""
    counts = pd.Series(fam_mal).value_counts()
    named = counts[(counts.index != C.FAMILY_UNSPECIFIED) & (counts >= C.FAMILY_MIN_COUNT)]
    top = list(named.head(C.FAMILY_TOP).index)
    if C.FAMILY_UNSPECIFIED in set(fam_mal):
        top.append(C.FAMILY_UNSPECIFIED)
    return top


def compute(data: Prepared, models: list[str]) -> pd.DataFrame:
    y = data.y["challenge"]
    mal = np.flatnonzero(y == 1)
    fam = challenge_families(data)[mal]
    fam = np.asarray(fam)
    top = selected_families(fam)

    rows = []
    for model in models:
        per_seed = []
        for s in C.MODEL_SEEDS:
            thr = load_json(C.OUT_DIR / "train" / f"{model}_seed{s}.json")["threshold"]
            prob = np.load(C.OUT_DIR / "eval" / f"prob_challenge_{model}_seed{s}.npy")
            per_seed.append((prob[mal] < thr).astype(np.float64))
        missed = np.vstack(per_seed)   # (seed, файл)
        for f in top:
            m = fam == f
            if not m.any():
                continue
            rates = missed[:, m].mean(axis=1)
            rows.append({
                "model": model, "family": f, "n_malware": int(m.sum()),
                "miss_rate_mean": float(rates.mean()),
                "miss_rate_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
                "recall_mean": float(1.0 - rates.mean()),
            })
    log.info("Семейства на challenge: всего ВПО %d; показано семейств %d (+ не указано)",
             len(mal), len(top) - (1 if C.FAMILY_UNSPECIFIED in top else 0))
    return pd.DataFrame(rows)
