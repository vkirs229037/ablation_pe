"""Hybrid fusion MLP (раздел «Формат модели»).

Модель принимает один вектор признаков и внутри разрезает его по диапазонам групп.
Так одна и та же модель используется при обучении, инференсе и в SHAP DeepExplainer
(отдельная обёртка не нужна).
"""
import torch
from torch import nn

from . import config as C


class FusionMLP(nn.Module):
    def __init__(self, group_dims: dict[str, int], emb_dim: int = C.EMB_DIM):
        super().__init__()
        self.groups = list(group_dims)
        self.slices = []
        start = 0
        for g in self.groups:
            self.slices.append((start, start + group_dims[g]))
            start += group_dims[g]
        # подсеть: один блок Linear -> BatchNorm1d -> ReLU -> Dropout, выход = эмбеддинг emb_dim
        # (64; у concat — одна подсеть на все признаки с выходом 256, см. CONCAT_CONFIGS)
        self.subnets = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(group_dims[g], emb_dim), nn.BatchNorm1d(emb_dim),
                             nn.ReLU(), nn.Dropout(C.DROPOUT))
            for g in self.groups})
        # классификатор: Linear -> BatchNorm1d -> ReLU -> Dropout -> Linear(1), выход — логит
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * len(self.groups), C.CLS_HIDDEN), nn.BatchNorm1d(C.CLS_HIDDEN),
            nn.ReLU(), nn.Dropout(C.DROPOUT), nn.Linear(C.CLS_HIDDEN, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embs = [self.subnets[g](x[:, s:e]) for g, (s, e) in zip(self.groups, self.slices)]
        z = embs[0] if len(embs) == 1 else torch.cat(embs, dim=1)
        return self.classifier(z)


def emb_dim_for(cfg: str) -> int:
    """Ширина выхода подсети: 64 на группу; у concat одна подсеть шириной 64 × число групп."""
    return C.EMB_DIM * len(C.CONFIGS[cfg]) if cfg in C.CONCAT_CONFIGS else C.EMB_DIM


def build_model(cfg: str, dims: dict[str, int]) -> "FusionMLP":
    return FusionMLP(dims, emb_dim_for(cfg))


def memory_estimate_mb(n_params: int, n_features: int, emb_total: int, batch: int = C.BATCH_SIZE) -> dict:
    """Аналитическая оценка памяти под тензоры (float32), без накладных расходов библиотек и аллокатора.

    Обучение: веса + градиенты + два буфера Adam (= 16 байт на параметр), плотный входной батч
    (B × D) и активации, сохраняемые для обратного прохода (≈ 5 тензоров B × ширина слоя на блок).
    Инференс: веса, входной батч и временные активации (≈ 2 тензора на блок).
    """
    width = emb_total + C.CLS_HIDDEN  # суммарная ширина эмбеддингов + скрытый слой классификатора
    mb = 2 ** 20
    return {
        "mem_estimate_train_mb": (16 * n_params + 4 * batch * n_features + 4 * 5 * batch * width) / mb,
        "mem_estimate_infer_mb": (4 * n_params + 4 * batch * n_features + 4 * 2 * batch * width) / mb,
    }


def count_parameters(model: FusionMLP) -> dict:
    n = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    out = {"total": n(model), "classifier": n(model.classifier)}
    for g in model.groups:
        out[f"subnet_{g}"] = n(model.subnets[g])
    return out
