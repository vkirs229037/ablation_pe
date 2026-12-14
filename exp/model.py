"""Hybrid fusion MLP (раздел «Формат модели» плана).

Модель принимает один вектор признаков и внутри разрезает его по диапазонам
групп. Так одна и та же модель используется при обучении, инференсе и в SHAP
DeepExplainer: отдельная обёртка не нужна.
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
        # Подсеть: Linear -> BatchNorm1d -> ReLU -> Dropout(0.2),
        # выход — эмбеддинг emb_dim (64; для concat одна подсеть шириной 256).
        self.subnets = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(group_dims[g], emb_dim), nn.BatchNorm1d(emb_dim),
                             nn.ReLU(), nn.Dropout(C.DROPOUT))
            for g in self.groups})
        # Классификатор: Linear -> BatchNorm1d -> ReLU -> Dropout(0.2) -> Linear(1).
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * len(self.groups), C.CLS_HIDDEN), nn.BatchNorm1d(C.CLS_HIDDEN),
            nn.ReLU(), nn.Dropout(C.DROPOUT), nn.Linear(C.CLS_HIDDEN, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embs = [self.subnets[g](x[:, s:e]) for g, (s, e) in zip(self.groups, self.slices)]
        z = embs[0] if len(embs) == 1 else torch.cat(embs, dim=1)
        return self.classifier(z)


def emb_dim_for(cfg: str) -> int:
    """Ширина выхода подсети: 64 на группу; у concat одна подсеть шириной 64 × 4."""
    return C.EMB_DIM * len(C.CONFIGS[cfg]) if cfg in C.CONCAT_CONFIGS else C.EMB_DIM


def build_model(cfg: str, dims: dict[str, int]) -> FusionMLP:
    return FusionMLP(dims, emb_dim_for(cfg))


def count_parameters(model: FusionMLP) -> dict:
    n = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    out = {"total": n(model), "classifier": n(model.classifier)}
    for g in model.groups:
        out[f"subnet_{g}"] = n(model.subnets[g])
    return out
