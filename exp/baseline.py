"""LightGBM baseline из EMBER 2024 на тех же выборках, что и нейросети."""
from __future__ import annotations

import logging
import time

import lightgbm as lgb
import numpy as np

from . import config as C
from .data import open_vector
from .prepared import Prepared
from .train import select_threshold
from .utils import PeakMemory, PeakVRAM, save_json, set_seed

log = logging.getLogger("exp")


def baseline_model_path(seed: int):
    return C.OUT_DIR / "models" / f"lightgbm_seed{seed}.txt"


def raw_features(data: Prepared, split: str) -> np.ndarray:
    """Исходные (не стандартизованные и без нашего OHE) признаки EMBER v3."""
    if split in ("train", "val_es", "val_cal"):
        src = open_vector("train")
        return np.asarray(src[data.source_rows[split]], dtype=np.float32)
    if split == "test":
        src = open_vector("test")
        return np.asarray(src[data.source_rows["test"]], dtype=np.float32)
    if split == "challenge":
        xc = np.asarray(open_vector("challenge")[data.source_rows["challenge"]], dtype=np.float32)
        xl = np.asarray(open_vector("test")[data.source_rows["challenge_legit"]], dtype=np.float32)
        return np.vstack([xc, xl])
    raise KeyError(split)


def load_booster(seed: int) -> lgb.Booster:
    return lgb.Booster(model_file=str(baseline_model_path(seed)))


def train_baseline(data: Prepared, seed: int) -> dict:
    set_seed(seed)
    Xtr, ytr = raw_features(data, "train"), data.y["train"]
    Xes, yes = raw_features(data, "val_es"), data.y["val_es"]
    Xcal, ycal = raw_features(data, "val_cal"), data.y["val_cal"]
    with PeakMemory() as ram, PeakVRAM() as vram:
        params = dict(C.LGBM_PARAMS)
        num_boost_round = int(params.pop("num_iterations", 500))
        params.update(seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
        dtrain = lgb.Dataset(Xtr, label=ytr, categorical_feature=C.LGBM_CATEGORICAL_FEATURES)
        dval = lgb.Dataset(Xes, label=yes, reference=dtrain,
                           categorical_feature=C.LGBM_CATEGORICAL_FEATURES)

        t0 = time.perf_counter()
        booster = lgb.train(
            params, dtrain, num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(C.LGBM_EARLY_STOPPING_ROUNDS,
                                          first_metric_only=True, verbose=False),
                       lgb.log_evaluation(period=50)],
        )
        train_time = time.perf_counter() - t0
        path = baseline_model_path(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(path), num_iteration=booster.best_iteration)

        prob_cal = booster.predict(Xcal, num_iteration=booster.best_iteration)
        thr = select_threshold(ycal, prob_cal)

    result = {
        "config": C.BASELINE_NAME, "seed": seed,
        "device": str(params.get("device_type", "cpu")),
        "num_trees": int(booster.num_trees()), "best_iteration": int(booster.best_iteration),
        "train_time_total_s": train_time,
        "train_peak_ram_mb": ram.peak_mb,
        "train_peak_ram_delta_mb": ram.delta_mb,
        "memory_method_ram": ram.method,
        "train_peak_vram_mb": vram.peak_mb,
        "model_size_bytes": path.stat().st_size,
        "threshold": thr["threshold"],
        "calibration_fpr": thr["fpr"],
        "calibration_recall": thr["recall"],
        "calibration_n": int(len(ycal)),
        "lightgbm_params": params,
    }
    save_json(result, C.OUT_DIR / "train" / f"{C.BASELINE_NAME}_seed{seed}.json")
    log.info("  [lightgbm seed=%d] деревьев %d, порог %.4f (калибровка: FPR %.4f, "
             "recall %.4f), время %.1f с, RAM peak %.0f МБ",
             seed, booster.num_trees(), thr["threshold"], thr["fpr"], thr["recall"],
             train_time, ram.peak_mb)
    return result
