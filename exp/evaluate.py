"""Финальная оценка на A (50/50), B (5/95, 10 вариантов) и challenge (5/95)."""
from __future__ import annotations

import logging
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from . import config as C
from .model import FusionMLP, build_model
from .prepared import Prepared, model_path
from .train import predict_logits, select_threshold, sigmoid
from .utils import (PeakMemory, PeakVRAM, get_device, load_json, save_json,
                    set_seed, synchronize)

log = logging.getLogger("exp")


def load_model(data: Prepared, cfg: str, seed: int) -> FusionMLP:
    device = get_device()
    _, _, dims = data.config_columns(cfg)
    model = build_model(cfg, dims).to(device)
    state = torch.load(model_path(cfg, seed), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def compute_metrics(y, prob, thr) -> dict:
    y = np.asarray(y, dtype=np.int8)
    prob = np.asarray(prob, dtype=np.float64)
    pred = prob >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    oracle = select_threshold(y, prob, C.FPR_MAX)
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "pr_auc_baseline": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, prob)),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "recall_at_fpr": oracle["recall"],
        "threshold_at_fpr": oracle["threshold"],
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def timed_predict(predict, X) -> tuple[np.ndarray, dict]:
    """Прогревочные прогоны, затем замер времени на всей выборке."""
    if X.shape[0] == 0:
        raise ValueError("Пустая выборка")
    warm = X[: min(C.BATCH_SIZE, X.shape[0])]
    for _ in range(C.WARMUP_RUNS):
        predict(warm)
    synchronize()
    t0 = time.perf_counter()
    prob = predict(X)
    synchronize()
    dt = time.perf_counter() - t0
    return prob, {
        "infer_time_total_s": dt,
        "infer_time_per_object_ms": dt / X.shape[0] * 1000.0,
        "n_objects": int(X.shape[0]),
    }


def _run_eval(data: Prepared, name: str, seed: int, threshold: float,
              get_X, load_predictor) -> dict:
    y_test = data.y["test"]
    y_chal = data.y["challenge"]

    with PeakMemory() as ram, PeakVRAM() as vram:
        predictor = load_predictor()
        X_test = get_X("test")
        X_chal = get_X("challenge")

        prob_test, cost_pool = timed_predict(predictor, X_test)

        idx_a = data.test_a_idx
        prob_a, cost_a = timed_predict(predictor, X_test[idx_a])
        out = {
            "config": name, "seed": seed, "threshold": float(threshold),
            "batch_size": C.BATCH_SIZE, "warmup_runs": C.WARMUP_RUNS,
            "A": {**compute_metrics(y_test[idx_a], prob_a, threshold), **cost_a},
            "B": [],
        }
        for v, idx in enumerate(data.test_b_idx):
            prob_b, cost_b = timed_predict(predictor, X_test[idx])
            out["B"].append({
                "variant": v,
                **compute_metrics(y_test[idx], prob_b, threshold),
                **cost_b,
            })

        prob_chal, cost_chal = timed_predict(predictor, X_chal)
        out["challenge"] = {**compute_metrics(y_chal, prob_chal, threshold), **cost_chal}
        out["test_pool"] = cost_pool
        out["infer_peak_ram_mb"] = ram.peak_mb
        out["infer_peak_ram_delta_mb"] = ram.delta_mb
        out["memory_method_ram"] = ram.method
        out["infer_peak_vram_mb"] = vram.peak_mb
        out["infer_peak_vram_delta_mb"] = vram.delta_mb

    C.OUT_DIR.joinpath("eval").mkdir(parents=True, exist_ok=True)
    np.save(C.OUT_DIR / "eval" / f"prob_test_{name}_seed{seed}.npy", prob_test.astype(np.float32))
    np.save(C.OUT_DIR / "eval" / f"prob_challenge_{name}_seed{seed}.npy", prob_chal.astype(np.float32))
    np.savez_compressed(
        C.OUT_DIR / "eval" / f"challenge_{name}_seed{seed}.npz",
        y=y_chal.astype(np.int8),
        prob=prob_chal.astype(np.float32),
        pred=(prob_chal >= threshold).astype(np.int8),
        threshold=np.float32(threshold),
    )
    save_json(out, C.OUT_DIR / "eval" / f"{name}_seed{seed}.json")

    b = out["B"]
    log.info("  [%s seed=%d] A: PR-AUC %.4f, recall %.4f, FPR %.4f | "
             "B: PR-AUC %.4f, recall %.4f, FPR %.4f | challenge: PR-AUC %.4f, "
             "recall %.4f, FPR %.4f",
             name, seed, out["A"]["pr_auc"], out["A"]["recall"], out["A"]["fpr"],
             np.mean([r["pr_auc"] for r in b]), np.mean([r["recall"] for r in b]),
             np.mean([r["fpr"] for r in b]), out["challenge"]["pr_auc"],
             out["challenge"]["recall"], out["challenge"]["fpr"])
    return out


def evaluate_one(data: Prepared, cfg: str, seed: int) -> dict:
    set_seed(seed)
    device = get_device()
    threshold = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")["threshold"]

    def load_predictor():
        model = load_model(data, cfg, seed)
        return lambda X: sigmoid(predict_logits(model, X, device=device))

    cache: dict[str, np.ndarray] = {}

    def get_X(split):
        if split not in cache:
            cache[split] = data.matrix_in_memory(split, cfg)
        return cache[split]

    # Данные в RAM до замера памяти инференса: замеряется модель и вычисления,
    # а не чтение матриц с диска.
    get_X("test")
    get_X("challenge")
    return _run_eval(data, cfg, seed, threshold, get_X, load_predictor)


def evaluate_baseline(data: Prepared, seed: int) -> dict:
    from .baseline import load_booster, raw_features

    set_seed(seed)
    meta = load_json(C.OUT_DIR / "train" / f"{C.BASELINE_NAME}_seed{seed}.json")
    threshold = meta["threshold"]
    best_iteration = meta["best_iteration"]

    def load_predictor():
        booster = load_booster(seed)
        return lambda X: booster.predict(X, num_iteration=best_iteration)

    cache: dict[str, np.ndarray] = {}

    def get_X(split):
        if split not in cache:
            cache[split] = raw_features(data, split)
        return cache[split]

    get_X("test")
    get_X("challenge")
    return _run_eval(data, C.BASELINE_NAME, seed, threshold, get_X, load_predictor)
