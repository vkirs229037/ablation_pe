"""Сохранение и загрузка подготовленных матриц признаков между этапами."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp

from . import config as C

PREP_DIR = C.OUT_DIR / "prepared"


@dataclass
class Prepared:
    X: dict          # "train" / "val" / "test" -> csr_matrix (масштабированные признаки)
    y: dict          # -> np.ndarray меток
    test_a_idx: np.ndarray
    test_b_idx: list
    builder: object  # обученный FeatureBuilder

    def config_columns(self, cfg: str) -> tuple[int, int, dict]:
        """Диапазон столбцов конфигурации и размерности её групп.

        Группы в матрице идут подряд в порядке GROUP_ORDER, поэтому любая конфигурация
        (одна группа или все четыре) — непрерывный диапазон столбцов.
        """
        groups = C.CONFIGS[cfg]
        sl = self.builder.group_slices
        start, end = sl[groups[0]][0], sl[groups[-1]][1]
        dims = {g: sl[g][1] - sl[g][0] for g in groups}
        empty = [g for g, d in dims.items() if d == 0]
        if empty:
            raise ValueError(f"Группы без признаков: {empty} — перезапустите этап prepare")
        assert sum(dims.values()) == end - start
        if cfg in C.CONCAT_CONFIGS:  # одна подсеть на все признаки конфигурации
            dims = {"all": end - start}
        return start, end, dims

    def matrix(self, split: str, cfg: str):
        start, end, _ = self.config_columns(cfg)
        return self.X[split][:, start:end].tocsr()


def save(X: dict, y: dict, test_a_idx, test_b_idx, builder) -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    for k in X:
        sp.save_npz(PREP_DIR / f"X_{k}.npz", X[k])
        np.save(PREP_DIR / f"y_{k}.npy", y[k])
    np.save(PREP_DIR / "test_a_idx.npy", test_a_idx)
    np.savez(PREP_DIR / "test_b_idx.npz", *test_b_idx)
    joblib.dump(builder, PREP_DIR / "builder.joblib")


def load() -> Prepared:
    if not (PREP_DIR / "builder.joblib").exists():
        raise FileNotFoundError("Нет подготовленных данных: сначала запустите этап prepare")
    X = {k: sp.load_npz(PREP_DIR / f"X_{k}.npz").tocsr() for k in ("train", "val", "test")}
    y = {k: np.load(PREP_DIR / f"y_{k}.npy") for k in ("train", "val", "test")}
    b = np.load(PREP_DIR / "test_b_idx.npz")
    test_b = [b[f"arr_{i}"] for i in range(len(b.files))]
    return Prepared(X, y, np.load(PREP_DIR / "test_a_idx.npy"), test_b, joblib.load(PREP_DIR / "builder.joblib"))


def model_path(cfg: str, seed: int) -> Path:
    return C.OUT_DIR / "models" / f"{cfg}_seed{seed}.pt"
