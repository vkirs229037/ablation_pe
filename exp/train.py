"""Обучение с ранней остановкой и подбор порога (разделы «Обучение» и «Подбор порога»)."""
import copy
import logging
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_curve
from torch import nn

from . import config as C
from .model import build_model, count_parameters, emb_dim_for, memory_estimate_mb
from .prepared import Prepared, model_path
from .utils import PeakMemory, save_json, set_seed

log = logging.getLogger("exp")


def batches(X, y=None, batch_size=C.BATCH_SIZE, rng=None):
    """Батчи из разреженной матрицы: в плотный тензор превращается только текущий батч."""
    n = X.shape[0]
    order = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        xb = torch.from_numpy(X[idx].toarray())
        yb = None if y is None else torch.from_numpy(y[idx].astype(np.float32)).unsqueeze(1)
        yield xb, yb


@torch.no_grad()
def predict_logits(model, X, batch_size=C.BATCH_SIZE) -> np.ndarray:
    model.eval()
    return np.concatenate([model(xb).squeeze(1).numpy() for xb, _ in batches(X, batch_size=batch_size)])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def select_threshold(y, prob, fpr_max=C.FPR_MAX) -> dict:
    """Порог с максимальным recall среди порогов, при которых FPR < fpr_max."""
    fpr, tpr, thr = roc_curve(y, prob)
    ok = np.flatnonzero(fpr < fpr_max)
    best = ok[np.argmax(tpr[ok])]
    return {"threshold": float(thr[best]), "val_fpr": float(fpr[best]), "val_recall": float(tpr[best])}


def train_one(data: Prepared, cfg: str, seed: int) -> dict:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr, ytr = data.matrix("train", cfg), data.y["train"]
    Xva, yva = data.matrix("val", cfg), data.y["val"]
    _, _, dims = data.config_columns(cfg)

    loss_fn = nn.BCEWithLogitsLoss()  # без pos_weight: обучающая выборка 50/50
    history = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "epoch_train_time_s": []}

    with PeakMemory() as mem:
        model = build_model(cfg, dims)
        opt = torch.optim.Adam(model.parameters(), lr=C.LR)
        best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
        t_total = time.perf_counter()
        for epoch in range(1, C.MAX_EPOCHS + 1):
            model.train()
            t0 = time.perf_counter()
            loss_sum, n_seen = 0.0, 0
            for xb, yb in batches(Xtr, ytr, rng=rng):
                if len(xb) < 2:  # BatchNorm в режиме обучения не работает на батче из 1 объекта
                    continue
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(xb)
                n_seen += len(xb)
            history["epoch_train_time_s"].append(time.perf_counter() - t0)
            history["train_loss"].append(loss_sum / n_seen)

            logits = predict_logits(model, Xva)
            val_loss = float(loss_fn(torch.from_numpy(logits), torch.from_numpy(yva.astype(np.float32))))
            val_auc = float(average_precision_score(yva, sigmoid(logits)))
            history["val_loss"].append(val_loss)
            history["val_pr_auc"].append(val_auc)
            log.info("  [%s seed=%d] эпоха %2d: train loss %.4f, val loss %.4f, val PR-AUC %.4f",
                     cfg, seed, epoch, history["train_loss"][-1], val_loss, val_auc)
            if val_auc > best_auc:
                best_auc, best_state, best_epoch, bad = val_auc, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= C.PATIENCE:
                    log.info("  ранняя остановка: PR-AUC не растёт %d эпох", C.PATIENCE)
                    break
        train_time = time.perf_counter() - t_total

    model.load_state_dict(best_state)
    path = model_path(cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

    val_prob = sigmoid(predict_logits(model, Xva))
    thr = select_threshold(yva, val_prob)
    result = {
        "config": cfg, "seed": seed,
        "epochs_run": len(history["train_loss"]), "best_epoch": best_epoch,
        "best_val_pr_auc": best_auc,
        "train_time_total_s": train_time,
        "epoch_train_time_mean_s": float(np.mean(history["epoch_train_time_s"])),
        "train_peak_rss_delta_mb": mem.delta_mb,
        "memory_method": mem.method,
        **memory_estimate_mb(count_parameters(model)["total"], sum(dims.values()), len(dims) * emb_dim_for(cfg)),
        "model_size_bytes": path.stat().st_size,
        "params": count_parameters(model),
        **thr,
        "history": history,
    }
    save_json(result, C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")
    log.info("  [%s seed=%d] лучшая эпоха %d, порог %.4f (val FPR %.4f, recall %.4f), время %.1f с, ОП +%.0f МБ",
             cfg, seed, best_epoch, thr["threshold"], thr["val_fpr"], thr["val_recall"], train_time, mem.delta_mb)
    return result
