"""SHAP DeepExplainer на challenge-выборке (раздел «Объяснение решения модели»).

Объясняются fusion и лучшая (по PR-AUC на challenge) из остальных конфигураций.
Для TP и FP (до 200 каждого) выводятся топ-10 признаков, для fusion —
доли групп по TP/FP/TN/FN и график beeswarm. Аддитивность SHAP включена.
"""
from __future__ import annotations

import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402

from . import config as C  # noqa: E402
from .evaluate import load_model  # noqa: E402
from .prepared import Prepared  # noqa: E402
from .utils import get_device, load_json, save_json  # noqa: E402

log = logging.getLogger("exp")
SHAP_DIR = C.OUT_DIR / "shap"
CATS = ["TP", "TN", "FP", "FN"]
NO_MATH = {"text.parse_math": False}
warnings.filterwarnings("ignore", message="Tight layout not applied")


def best_other_config() -> str:
    """Лучшая, кроме fusion, конфигурация по среднему PR-AUC на challenge."""
    scores = {}
    for cfg in C.CONFIGS:
        if cfg == "fusion":
            continue
        vals = []
        for s in C.MODEL_SEEDS:
            ev = load_json(C.OUT_DIR / "eval" / f"{cfg}_seed{s}.json")
            vals.append(ev["challenge"]["pr_auc"])
        scores[cfg] = float(np.mean(vals))
    best = max(scores, key=scores.get)
    log.info("SHAP: лучшая (кроме fusion) конфигурация по PR-AUC на challenge — %s %s",
             best, scores)
    return best


def _background_rows(y_train: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(C.DATA_SEED + 11)
    half = C.SHAP_BACKGROUND // 2
    pos, neg = np.flatnonzero(y_train == 1), np.flatnonzero(y_train == 0)
    k = min(half, len(pos), len(neg))
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False),
                                   rng.choice(neg, k, replace=False)]))


def _select_objects(y, pred, requested: list[str], rng) -> tuple[np.ndarray, np.ndarray]:
    masks = {
        "TP": (y == 1) & (pred == 1),
        "TN": (y == 0) & (pred == 0),
        "FP": (y == 0) & (pred == 1),
        "FN": (y == 1) & (pred == 0),
    }
    rows, cats = [], []
    for cat in requested:
        idx = np.flatnonzero(masks[cat])
        k = min(len(idx), C.SHAP_MAX_PER_CATEGORY)
        if k:
            rows.append(rng.choice(idx, k, replace=False))
            cats += [cat] * k
    if not rows:
        raise ValueError("Нет объектов для SHAP")
    return np.concatenate(rows), np.array(cats)


def _shap_values(model, bg: torch.Tensor, X: torch.Tensor) -> tuple[np.ndarray, float]:
    explainer = shap.DeepExplainer(model, bg)
    parts = []
    for i in range(0, len(X), C.SHAP_CHUNK):
        v = explainer.shap_values(X[i:i + C.SHAP_CHUNK], check_additivity=True)
        if isinstance(v, list):
            v = v[0]
        v = np.asarray(v)
        parts.append(v.reshape(v.shape[0], -1))
    return np.concatenate(parts).astype(np.float32), float(np.ravel(explainer.expected_value)[0])


def _top_table(values, names, cats, cfg) -> list[dict]:
    rows = []
    for cat in ("TP", "FP"):
        m = cats == cat
        if not m.any():
            continue
        mean_abs = np.abs(values[m]).mean(axis=0)
        mean = values[m].mean(axis=0)
        for rank, j in enumerate(np.argsort(-mean_abs)[: C.SHAP_TOP_N], 1):
            rows.append({"config": cfg, "category": cat, "n_objects": int(m.sum()),
                         "rank": rank, "feature": names[j],
                         "mean_abs_shap": float(mean_abs[j]), "mean_shap": float(mean[j])})
    return rows


def _group_shares(values, cats, layout) -> list[dict]:
    rows = []
    for cat in CATS:
        m = cats == cat
        if not m.any():
            continue
        group_abs = []
        for g in C.GROUP_ORDER:
            a, b = layout.group_slices[g]
            group_abs.append(np.abs(values[m, a:b].sum(axis=1)).mean())
        group_abs = np.asarray(group_abs)
        share = group_abs / group_abs.sum() if group_abs.sum() else group_abs
        for g, a, s in zip(C.GROUP_ORDER, group_abs, share):
            rows.append({"config": "fusion", "category": cat, "n_objects": int(m.sum()),
                         "group": g, "mean_abs_shap": float(a), "share": float(s)})
    return rows


def _plot_beeswarm(values, features, names, path) -> None:
    with plt.rc_context(NO_MATH):
        plt.figure()
        shap.summary_plot(values, features, feature_names=names,
                          max_display=C.SHAP_TOP_N, show=False)
        plt.title("fusion: SHAP (challenge)")
        plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")


def explain_all(data: Prepared) -> None:
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    (SHAP_DIR / "plots").mkdir(exist_ok=True)
    device = get_device()
    seed = C.SHAP_MODEL_SEED
    y_chal = data.y["challenge"]
    bg_rows = _background_rows(data.y["train"])
    best_other = best_other_config()

    top_rows, group_rows = [], []
    for cfg in ["fusion", best_other]:
        log.info("SHAP: %s (challenge, seed %d)", cfg, seed)
        start, end, _ = data.config_columns(cfg)
        model = load_model(data, cfg, seed)
        thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")["threshold"]
        prob = np.load(C.OUT_DIR / "eval" / f"prob_challenge_{cfg}_seed{seed}.npy")
        pred = (prob >= thr).astype(int)

        requested = CATS if cfg == "fusion" else ["TP", "FP"]
        rng = np.random.default_rng(C.DATA_SEED + 21)
        rows, cats = _select_objects(y_chal, pred, requested, rng)
        X_cfg = np.asarray(data.matrix("challenge", cfg)[rows], dtype=np.float32)
        bg = np.asarray(data.matrix("train", cfg)[bg_rows], dtype=np.float32)
        values, base = _shap_values(model, torch.from_numpy(bg).to(device),
                                    torch.from_numpy(X_cfg).to(device))
        log.info("  объяснено объектов: %s", {c: int((cats == c).sum()) for c in requested})

        names = list(data.layout.feature_names[start:end])
        np.savez_compressed(
            SHAP_DIR / f"values_{cfg}.npz",
            values=values, base=base, rows_in_challenge=rows,
            categories=cats, prob=prob[rows],
            columns=np.asarray(names, dtype=str),
        )
        top_rows += _top_table(values, names, cats, cfg)
        if cfg == "fusion":
            group_rows += _group_shares(values, cats, data.layout)
            try:
                _plot_beeswarm(values, X_cfg, names, SHAP_DIR / "plots" / "beeswarm_fusion.png")
            except Exception as e:  # noqa: BLE001
                log.warning("  beeswarm fusion не построен: %r", e)
                plt.close("all")

    pd.DataFrame(top_rows, columns=[
        "config", "category", "n_objects", "rank", "feature",
        "mean_abs_shap", "mean_shap",
    ]).to_csv(SHAP_DIR / "top_features.csv", index=False)
    pd.DataFrame(group_rows, columns=[
        "config", "category", "n_objects", "group", "mean_abs_shap", "share",
    ]).to_csv(SHAP_DIR / "group_contributions.csv", index=False)
    save_json({
        "fusion_config": "fusion", "best_other_config": best_other,
        "best_other_metric": "PR-AUC на challenge",
        "model_seed": seed, "test_set": "challenge",
        "background_size": int(len(bg_rows)), "max_per_category": C.SHAP_MAX_PER_CATEGORY,
        "top_n": C.SHAP_TOP_N, "check_additivity": True,
    }, SHAP_DIR / "summary.json")
    log.info("SHAP завершён: %s", SHAP_DIR)
