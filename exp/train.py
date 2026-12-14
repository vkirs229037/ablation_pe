"""Обучение, ранняя остановка и подбор порога (разделы «Обучение» и «Порог»)."""
import copy
import logging
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_curve
from torch import nn

from . import config as C
from .model import build_model, count_parameters
from .prepared import Prepared, model_path
from .utils import (PeakMemory, PeakVRAM, get_device, save_json, set_seed,
                    synchronize)

log = logging.getLogger("exp")


def batches(X, y=None, batch_size=None, rng=None, device=None):
    """Батчи из матрицы признаков (memmap/ndarray); в тензор уходит только батч."""
    batch_size = C.BATCH_SIZE if batch_size is None else batch_size
    device = get_device() if device is None else device
    n = X.shape[0]
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        xb = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)).to(device)
        yb = None
        if y is not None:
            yb = torch.from_numpy(np.asarray(y[idx], dtype=np.float32)).unsqueeze(1).to(device)
        yield xb, yb


@torch.no_grad()
def predict_logits(model, X, batch_size=None, device=None) -> np.ndarray:
    device = get_device() if device is None else device
    model.eval()
    out = []
    for xb, _ in batches(X, batch_size=batch_size, device=device):
        out.append(model(xb).squeeze(1).detach().cpu().numpy())
    return np.concatenate(out)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def select_threshold(y, prob, fpr_max=C.FPR_MAX) -> dict:
    """Порог с максимальной полнотой при FPR <= fpr_max (на калибровочном окне)."""
    y = np.asarray(y, dtype=np.int8)
    prob = np.asarray(prob, dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise ValueError("Для подбора порога в выборке должны быть оба класса")
    fpr, tpr, thr = roc_curve(y, prob, drop_intermediate=False)
    ok = np.flatnonzero(fpr <= fpr_max + 1e-12)
    # максимум полноты; при равенстве — меньше FPR и больше порог
    best = max(ok, key=lambda i: (tpr[i], -fpr[i], thr[i]))
    threshold = float(thr[best])
    if not np.isfinite(threshold):
        threshold = 2.0  # больше любой вероятности: всех в класс 0
    pred = prob >= threshold
    tn = int(np.sum((y == 0) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    tp = int(np.sum((y == 1) & pred))
    return {
        "threshold": threshold,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
    }


def train_one(data: Prepared, cfg: str, seed: int) -> dict:
    set_seed(seed)
    device = get_device()
    rng = np.random.default_rng(seed)
    # Матрицы загружаются в RAM до замера времени и памяти: так в время обучения
    # не попадает файловый ввод-вывод, а память считается от уже загруженных данных.
    Xtr, ytr = data.matrix_in_memory("train", cfg), data.y["train"]
    Xes, yes = data.matrix_in_memory("val_es", cfg), data.y["val_es"]
    Xcal, ycal = data.matrix_in_memory("val_cal", cfg), data.y["val_cal"]
    _, _, dims = data.config_columns(cfg)

    loss_fn = nn.BCEWithLogitsLoss()   # без pos_weight: обучение 50/50
    history = {"train_loss": [], "val_loss": [], "val_pr_auc": [],
               "epoch_train_time_s": [], "epoch_time_s": []}

    with PeakMemory() as ram, PeakVRAM() as vram:
        model = build_model(cfg, dims).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=C.LR)
        best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
        synchronize()
        t_total = time.perf_counter()

        for epoch in range(1, C.MAX_EPOCHS + 1):
            model.train()
            synchronize()
            t0 = time.perf_counter()
            loss_sum, n_seen = 0.0, 0
            for xb, yb in batches(Xtr, ytr, rng=rng, device=device):
                if len(xb) < 2:  # BatchNorm в train не работает на батче из 1 объекта
                    continue
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(xb)
                n_seen += len(xb)
            synchronize()
            t_train = time.perf_counter() - t0

            logits = predict_logits(model, Xes, device=device)
            val_loss = float(loss_fn(torch.from_numpy(logits),
                                     torch.from_numpy(yes.astype(np.float32))))
            val_auc = float(average_precision_score(yes, sigmoid(logits)))
            synchronize()
            epoch_time = time.perf_counter() - t0

            history["train_loss"].append(loss_sum / n_seen)
            history["val_loss"].append(val_loss)
            history["val_pr_auc"].append(val_auc)
            history["epoch_train_time_s"].append(t_train)
            history["epoch_time_s"].append(epoch_time)
            log.info("  [%s seed=%d] эпоха %3d: train loss %.4f, val loss %.4f, "
                     "val PR-AUC %.4f", cfg, seed, epoch, history["train_loss"][-1],
                     val_loss, val_auc)

            if val_auc > best_auc:
                best_auc, best_state, best_epoch, bad = val_auc, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= C.PATIENCE:
                    log.info("  ранняя остановка: PR-AUC на 41-46 не растёт %d эпох", C.PATIENCE)
                    break

        synchronize()
        train_time = time.perf_counter() - t_total

    model.load_state_dict(best_state)
    path = model_path(cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

    prob_cal = sigmoid(predict_logits(model, Xcal, device=device))
    thr = select_threshold(ycal, prob_cal)
    result = {
        "config": cfg, "seed": seed, "device": str(device),
        "epochs_run": len(history["train_loss"]), "best_epoch": best_epoch,
        "best_val_pr_auc": best_auc,
        "train_time_total_s": train_time,
        "epoch_time_mean_s": float(np.mean(history["epoch_time_s"])),
        "epoch_train_time_mean_s": float(np.mean(history["epoch_train_time_s"])),
        "train_peak_ram_mb": ram.peak_mb,
        "train_peak_ram_delta_mb": ram.delta_mb,
        "memory_method_ram": ram.method,
        "train_peak_vram_mb": vram.peak_mb,
        "train_peak_vram_delta_mb": vram.delta_mb,
        "model_size_bytes": path.stat().st_size,
        "params": count_parameters(model),
        "threshold": thr["threshold"],
        "calibration_fpr": thr["fpr"],
        "calibration_recall": thr["recall"],
        "calibration_n": int(len(ycal)),
        "history": history,
    }
    save_json(result, C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")
    log.info("  [%s seed=%d] лучшая эпоха %d, порог %.4f (калибровка: FPR %.4f, "
             "recall %.4f), время %.1f с, RAM peak %.0f МБ, VRAM peak %.0f МБ",
             cfg, seed, best_epoch, thr["threshold"], thr["fpr"], thr["recall"],
             train_time, ram.peak_mb, vram.peak_mb)
    return result
