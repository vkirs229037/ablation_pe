"""Bootstrap-доверительные интервалы для полноты и разностей полноты.

Для каждого объекта считается доля seed'ов, на которых он распознан
(обучение идёт с 3 seed'ами). Ресэмплируются объекты (только ВПО, т.к.
полнота считается по положительному классу), а не единичные предсказания.
Для B внутри каждого из 10 вариантов ресэмплируются его ВПО, затем
значения усредняются по вариантам. Генерация бутстреп-выборок через
мультиномиальное распределение по 2^S шаблонам «прав/неправ по seed'ам»
эквивалентна обычному бутстрепу и не требует хранения индексов.
"""
from __future__ import annotations

import logging

import numpy as np

from . import config as C
from .prepared import Prepared
from .utils import load_json, save_json

log = logging.getLogger("exp")


def _dist(correct: np.ndarray, rounds: int, rng) -> np.ndarray:
    """Бутстреп-распределение средней полноты по seed'ам для набора объектов."""
    n, s = correct.shape
    if n == 0:
        raise ValueError("Нет ВПО для bootstrap")
    patterns = np.zeros(n, dtype=np.int64)
    for j in range(s):
        patterns |= correct[:, j].astype(np.int64) << j
    counts = np.bincount(patterns, minlength=2 ** s)
    pvals = counts / n
    draws = rng.multinomial(n, pvals, size=rounds)          # (R, 2^s)
    bits = np.array([[(p >> j) & 1 for j in range(s)] for p in range(2 ** s)], dtype=np.float64)
    return (draws @ bits).mean(axis=1) / n                  # (R,)


def _ci(x: np.ndarray) -> list[float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def compute_recall_ci(data: Prepared, models: list[str]) -> dict:
    y_test, y_chal = data.y["test"], data.y["challenge"]
    pos_a = data.test_a_idx[y_test[data.test_a_idx] == 1]
    pos_b = [idx[y_test[idx] == 1] for idx in data.test_b_idx]
    pos_c = np.flatnonzero(y_chal == 1)

    result = {
        "rounds": C.BOOTSTRAP_ROUNDS,
        "method": (
            "bootstrap по ВПО; для B ресэмплирование внутри каждого из 10 вариантов "
            "с последующим усреднением; предсказание считается верным, если "
            "prob >= порог данной модели"
        ),
        "models": {},
    }
    for mi, model in enumerate(models):
        rng = np.random.default_rng(C.BOOTSTRAP_SEED + mi)
        corr_a, corr_b, corr_c = [], [], []
        for s in C.MODEL_SEEDS:
            thr = load_json(C.OUT_DIR / "train" / f"{model}_seed{s}.json")["threshold"]
            pt = np.load(C.OUT_DIR / "eval" / f"prob_test_{model}_seed{s}.npy")
            pc = np.load(C.OUT_DIR / "eval" / f"prob_challenge_{model}_seed{s}.npy")
            corr_a.append((pt[pos_a] >= thr).astype(np.int8))
            corr_b.append([(pt[p] >= thr).astype(np.int8) for p in pos_b])
            corr_c.append((pc[pos_c] >= thr).astype(np.int8))
        corr_a = np.column_stack(corr_a)
        corr_c = np.column_stack(corr_c)
        corr_b = [np.column_stack([corr_b[s][v] for s in range(len(C.MODEL_SEEDS))])
                  for v in range(len(pos_b))]

        point_a = float(corr_a.mean())
        point_c = float(corr_c.mean())
        point_b = float(np.mean([cb.mean() for cb in corr_b]))

        boot_a = _dist(corr_a, C.BOOTSTRAP_ROUNDS, rng)
        boot_c = _dist(corr_c, C.BOOTSTRAP_ROUNDS, rng)
        boot_b = np.mean([_dist(cb, C.BOOTSTRAP_ROUNDS, rng) for cb in corr_b], axis=0)
        diff_ab = boot_a - boot_b
        diff_bc = boot_b - boot_c
        result["models"][model] = {
            "A": {"n_positive": int(len(pos_a)), "recall": point_a, "ci95": _ci(boot_a)},
            "B": {"n_positive_mean": float(np.mean([len(p) for p in pos_b])),
                  "recall": point_b, "ci95": _ci(boot_b)},
            "challenge": {"n_positive": int(len(pos_c)), "recall": point_c, "ci95": _ci(boot_c)},
            "A_minus_B": {"diff": point_a - point_b, "ci95": _ci(diff_ab)},
            "B_minus_challenge": {"diff": point_b - point_c, "ci95": _ci(diff_bc)},
        }
    save_json(result, C.OUT_DIR / "eval" / "recall_ci.json")
    log.info("Bootstrap ДИ полноты и разностей: %s", C.OUT_DIR / "eval" / "recall_ci.json")
    return result
