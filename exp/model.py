"""Hybrid fusion MLP (раздел «Формат модели»).

Модель принимает один вектор признаков и внутри разрезает его по диапазонам групп.
Так одна и та же модель используется при обучении, инференсе и в SHAP DeepExplainer
(отдельная обёртка не нужна).
"""
import torch
from torch import nn

from . import config as C


class FusionMLP(nn.Module):
    def __init__(self, group_dims: dict[str, int]):
        super().__init__()
        self.groups = list(group_dims)
        self.slices = []
        start = 0
        for g in self.groups:
            self.slices.append((start, start + group_dims[g]))
            start += group_dims[g]
        # подсеть: один блок Linear -> BatchNorm1d -> ReLU -> Dropout, выход = эмбеддинг 64
        self.subnets = nn.ModuleDict({
            g: nn.Sequential(nn.Linear(group_dims[g], C.EMB_DIM), nn.BatchNorm1d(C.EMB_DIM),
                             nn.ReLU(), nn.Dropout(C.DROPOUT))
            for g in self.groups})
        # классификатор: Linear -> BatchNorm1d -> ReLU -> Dropout -> Linear(1), выход — логит
        self.classifier = nn.Sequential(
            nn.Linear(C.EMB_DIM * len(self.groups), C.CLS_HIDDEN), nn.BatchNorm1d(C.CLS_HIDDEN),
            nn.ReLU(), nn.Dropout(C.DROPOUT), nn.Linear(C.CLS_HIDDEN, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embs = [self.subnets[g](x[:, s:e]) for g, (s, e) in zip(self.groups, self.slices)]
        z = embs[0] if len(embs) == 1 else torch.cat(embs, dim=1)
        return self.classifier(z)


def count_parameters(model: FusionMLP) -> dict:
    n = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)  # noqa: E731
    out = {"total": n(model), "classifier": n(model.classifier)}
    for g in model.groups:
        out[f"subnet_{g}"] = n(model.subnets[g])
    return out
