"""Общие функции: seed, разбор строковых значений, замер памяти, сведения о среде."""
import ast
import importlib
import json
import logging
import os
import platform
import random
import threading
from pathlib import Path

import numpy as np
import psutil
import torch

log = logging.getLogger("exp")


def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "experiment.log", encoding="utf-8")],
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_torch(threads: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------- разбор значений CSV
def parse_value(v):
    """Список/словарь, сохранённый в CSV строкой (JSON или Python-репрезентация)."""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if not isinstance(v, str):
        return v
    s = v.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        pass
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return s


def to_numeric(series) -> np.ndarray:
    """Числовой столбец; True/False -> 1/0, нечисловое -> 0."""
    import pandas as pd

    if series.dtype == bool:
        return series.astype(np.float64).to_numpy()
    if series.dtype == object:
        series = series.replace({"True": 1, "False": 0, "true": 1, "false": 0, True: 1, False: 0})
    return pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------- память
def _status_bytes(key: str) -> int | None:
    """Значение поля /proc/self/status (VmRSS, VmHWM) в байтах; None, если недоступно."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _reset_peak_rss() -> bool:
    """Сбросить пиковый RSS процесса (VmHWM) средствами ядра Linux: запись «5» в clear_refs."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    hwm, rss = _status_bytes("VmHWM"), _status_bytes("VmRSS")
    return hwm is not None and rss is not None and hwm - rss < 2 ** 20  # сброс сработал


class PeakMemory:
    """Пиковый RSS процесса внутри блока with, за вычетом RSS на входе.

    tracemalloc не используется: он не видит тензоры PyTorch, выделенные в C++.
    Основной способ (Linux): перед блоком пик RSS (VmHWM) сбрасывается через
    /proc/self/clear_refs, после блока VmHWM читается из /proc/self/status — пик
    отслеживает само ядро, без опроса и пропусков коротких всплесков. Если это
    недоступно, RSS опрашивается фоновым потоком с интервалом `interval` секунд.

    Важно: аллокаторы (glibc, PyTorch) не возвращают освобождённую память системе и
    переиспользуют её, поэтому корректный замер — только в «свежем» процессе, где
    измеряемый код выполняется впервые (см. exp/workers.py).
    """

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())

    def __enter__(self):
        import gc

        gc.collect()
        self.kernel = _reset_peak_rss()
        self.method = "VmHWM" if self.kernel else "polling"
        self.base = self.proc.memory_info().rss
        self.peak = self.base
        if not self.kernel:
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            self._stop.wait(self.interval)

    def __exit__(self, *exc):
        if self.kernel:
            self.peak = max(self.base, _status_bytes("VmHWM") or 0)
        else:
            self._stop.set()
            self._thread.join()
            self.peak = max(self.peak, self.proc.memory_info().rss)
        return False

    @property
    def delta_mb(self) -> float:
        return (self.peak - self.base) / 2 ** 20

    @property
    def peak_mb(self) -> float:
        return self.peak / 2 ** 20


# ---------------------------------------------------------------- среда
def environment_info(threads: int) -> dict:
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    versions = {}
    for name in ["torch", "numpy", "pandas", "sklearn", "scipy", "shap", "matplotlib", "psutil"]:
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception:  # noqa: BLE001
            versions[name] = "n/a"
    return {
        "cpu": cpu_model,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 2 ** 30, 2),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch_threads": threads,
        "versions": versions,
    }


# ---------------------------------------------------------------- json
def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
