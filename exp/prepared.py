"""Сохранение и загрузка подготовленных выборок между этапами."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import config as C
from .features import FeatureLayout

PREP_DIR = C.OUT_DIR / "prepared"
PREPROCESSOR_FILE = PREP_DIR / "preprocessor.joblib"


@dataclass
class Prepared:
    X: dict            # split -> np.memmap (n, 2616), массив float32
    y: dict            # split -> np.ndarray int8
    test_a_idx: np.ndarray
    test_b_idx: list
    source_rows: dict  # split -> исходные номера строк в X_<subset>.dat
    challenge_meta: dict
    layout: FeatureLayout
    preprocessor: object
    info: dict

    def config_columns(self, cfg: str) -> tuple[int, int, dict]:
        """Непрерывный диапазон столбцов конфигурации и размерности групп."""
        groups = C.CONFIGS[cfg]
        slices = self.layout.group_slices
        start, end = slices[groups[0]][0], slices[groups[-1]][1]
        dims = {g: slices[g][1] - slices[g][0] for g in groups}
        if cfg in C.CONCAT_CONFIGS:
            dims = {"all": end - start}
        assert sum(dims.values()) == end - start
        return start, end, dims

    def matrix(self, split: str, cfg: str):
        start, end, _ = self.config_columns(cfg)
        return self.X[split][:, start:end]

    def matrix_in_memory(self, split: str, cfg: str) -> np.ndarray:
        """Матрица конфигурации целиком в RAM (без I/O во время обучения/инференса).

        Для fusion/concat читается весь .npy (нужны все 2616 столбцов), чтобы не
        держать одновременно memmap и его копию. Для одногрупповых конфигураций
        копируется только нужный срез.
        """
        start, end, _ = self.config_columns(cfg)
        if len(C.CONFIGS[cfg]) == len(C.GROUP_ORDER):
            x = np.load(PREP_DIR / f"X_{split}.npy")
            return x[:, start:end]
        return np.array(self.X[split][:, start:end], dtype=np.float32, copy=True)


def save_y_and_indices(y: dict, test_a_idx, test_b_idx, source_rows: dict,
                       challenge_meta: dict, info: dict) -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in y.items():
        np.save(PREP_DIR / f"y_{k}.npy", v.astype(np.int8))
    np.save(PREP_DIR / "test_a_idx.npy", np.asarray(test_a_idx, dtype=np.int64))
    np.savez(PREP_DIR / "test_b_idx.npz", *[np.asarray(b, dtype=np.int64) for b in test_b_idx])
    np.savez_compressed(PREP_DIR / "source_rows.npz", **source_rows)
    np.savez_compressed(PREP_DIR / "challenge_meta.npz", **challenge_meta)
    (PREP_DIR / "split_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def load() -> Prepared:
    if not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError("Нет подготовленных данных: сначала запустите этап prepare")
    pack = joblib.load(PREPROCESSOR_FILE)
    layout: FeatureLayout = pack["layout"]
    preprocessor = pack["preprocessor"]

    names = ("train", "val_es", "val_cal", "test", "challenge")
    X = {k: np.load(PREP_DIR / f"X_{k}.npy", mmap_mode="r") for k in names}
    y = {k: np.load(PREP_DIR / f"y_{k}.npy") for k in names}
    b = np.load(PREP_DIR / "test_b_idx.npz")
    test_b = [b[f"arr_{i}"] for i in range(len(b.files))]
    src = np.load(PREP_DIR / "source_rows.npz")
    source_rows = {k: src[k] for k in src.files}
    cm = np.load(PREP_DIR / "challenge_meta.npz", allow_pickle=False)
    challenge_meta = {k: cm[k] for k in cm.files}
    info = json.loads((PREP_DIR / "split_info.json").read_text(encoding="utf-8"))
    return Prepared(
        X=X, y=y,
        test_a_idx=np.load(PREP_DIR / "test_a_idx.npy"),
        test_b_idx=test_b,
        source_rows=source_rows,
        challenge_meta=challenge_meta,
        layout=layout,
        preprocessor=preprocessor,
        info=info,
    )


def model_path(cfg: str, seed: int) -> Path:
    return C.OUT_DIR / "models" / f"{cfg}_seed{seed}.pt"
