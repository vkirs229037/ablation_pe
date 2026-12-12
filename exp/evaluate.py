"""Финальная оценка на тестовых выборках A (50/50) и B (5/95 ×10) (раздел «Тестирование»)."""
import logging
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from . import config as C
from .model import FusionMLP, build_model
from .prepared import Prepared, model_path
from .train import predict_logits, sigmoid
from .utils import PeakMemory, load_json, save_json

log = logging.getLogger("exp")


def load_model(data: Prepared, cfg: str, seed: int) -> FusionMLP:
    _, _, dims = data.config_columns(cfg)
    model = build_model(cfg, dims)
    model.load_state_dict(torch.load(model_path(cfg, seed), weights_only=True))
    model.eval()
    return model


def compute_metrics(y, prob, thr) -> dict:
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "pr_auc_baseline": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, prob)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def cold_inference_memory(model, X) -> tuple[float, str]:
    """Пиковая ОП инференса: первый («холодный») прогон в свежем процессе, до прогрева.

    Замер делается один раз на (модель, seed): после первого прогона аллокатор держит
    выделенную память и повторные замеры дают ≈ 0. Память инференса зависит от размера
    батча и модели, а не от размера выборки, поэтому одного замера достаточно.
    """
    with PeakMemory() as mem:
        predict_logits(model, X)
    return mem.delta_mb, mem.method


def timed_inference(model, X) -> tuple[np.ndarray, dict]:
    """Прогревочные прогоны, затем замер времени на всей выборке."""
    warm = X[: C.BATCH_SIZE]
    for _ in range(C.WARMUP_RUNS):
        predict_logits(model, warm)
    t0 = time.perf_counter()
    logits = predict_logits(model, X)
    dt = time.perf_counter() - t0
    return sigmoid(logits), {
        "infer_time_total_s": dt,
        "infer_time_per_object_ms": dt / X.shape[0] * 1000,
        "n_objects": X.shape[0],
    }


def evaluate_one(data: Prepared, cfg: str, seed: int) -> dict:
    model = load_model(data, cfg, seed)
    thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")["threshold"]
    Xte, yte = data.matrix("test", cfg), data.y["test"]

    out = {"config": cfg, "seed": seed, "threshold": thr}
    # память — первым делом, пока код инференса в этом процессе ещё не выполнялся
    out["infer_peak_rss_delta_mb"], out["memory_method"] = cold_inference_memory(model, Xte[data.test_b_idx[0]])
    prob_a, cost_a = timed_inference(model, Xte[data.test_a_idx])
    out["A"] = {**compute_metrics(yte[data.test_a_idx], prob_a, thr), **cost_a}
    out["B"] = []
    for v, idx in enumerate(data.test_b_idx):
        prob_b, cost_b = timed_inference(model, Xte[idx])
        out["B"].append({"variant": v, **compute_metrics(yte[idx], prob_b, thr), **cost_b})

    # вероятности на всём тестовом пуле (A и B — подмножества) — для бутстрепа, ошибок и SHAP
    prob_pool = sigmoid(predict_logits(model, Xte))
    np.save(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{seed}.npy", prob_pool)
    save_json(out, C.OUT_DIR / "eval" / f"{cfg}_seed{seed}.json")
    b = out["B"]
    log.info("  [%s seed=%d] A: PR-AUC %.4f | B: PR-AUC %.4f, recall %.4f, FPR %.4f, precision %.4f",
             cfg, seed, out["A"]["pr_auc"], np.mean([r["pr_auc"] for r in b]),
             np.mean([r["recall"] for r in b]), np.mean([r["fpr"] for r in b]),
             np.mean([r["precision"] for r in b]))
    return out


def bootstrap(data: Prepared) -> dict:
    """Bootstrap-ДИ PR-AUC и парные ДИ разности с лучшей конфигурацией.

    Выборки: тестовая A и вариант 0 тестовой B. На каждом ресэмпле PR-AUC конфигурации
    усредняется по 3 seed; один и тот же ресэмпл используется для всех конфигураций,
    поэтому разности парные. Если ДИ разности содержит 0, превосходство не утверждается.
    """
    rng = np.random.default_rng(C.DATA_SEED + 7)
    yte = data.y["test"]
    probs = {cfg: [np.load(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{s}.npy") for s in C.MODEL_SEEDS]
             for cfg in C.CONFIGS}
    result = {}
    for name, idx in [("A", data.test_a_idx), ("B", data.test_b_idx[0])]:
        y = yte[idx]
        sel = {cfg: [p[idx] for p in ps] for cfg, ps in probs.items()}
        samples = {cfg: [] for cfg in C.CONFIGS}
        for _ in range(C.BOOTSTRAP_ROUNDS):
            r = rng.integers(0, len(idx), len(idx))
            if y[r].min() == y[r].max():
                continue
            for cfg in C.CONFIGS:
                samples[cfg].append(np.mean([average_precision_score(y[r], p[r]) for p in sel[cfg]]))
        samples = {k: np.array(v) for k, v in samples.items()}
        point = {cfg: float(np.mean([average_precision_score(y, p) for p in sel[cfg]])) for cfg in C.CONFIGS}
        best = max(point, key=point.get)
        res = {"best": best, "configs": {}}
        for cfg in C.CONFIGS:
            diff = samples[best] - samples[cfg]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            res["configs"][cfg] = {
                "pr_auc": point[cfg],
                "ci95": [float(np.percentile(samples[cfg], 2.5)), float(np.percentile(samples[cfg], 97.5))],
                "diff_from_best": float(point[best] - point[cfg]),
                "diff_ci95": [float(lo), float(hi)],
                "best_significantly_better": bool(cfg != best and lo > 0),
            }
        result[name] = res
        log.info("Bootstrap (%s): лучшая конфигурация — %s", name, best)
    save_json(result, C.OUT_DIR / "eval" / "bootstrap.json")
    return result
