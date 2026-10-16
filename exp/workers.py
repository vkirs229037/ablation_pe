"""Запуск обучения и тестирования каждой модели в отдельном «свежем» процессе.

Зачем: аллокаторы памяти (glibc, PyTorch) не возвращают освобождённую память системе
и переиспользуют её. Если все модели обучаются в одном процессе, каждая следующая
получает уже выделенную память, и прирост RSS оказывается почти нулевым или зависит
от порядка запуска. В отдельном процессе (метод запуска spawn — чистый интерпретатор,
без памяти родителя) измеряемый код выполняется впервые, и замер воспроизводим.
"""
import multiprocessing as mp

from . import config as C


def _init():
    from .utils import setup_logging, setup_torch

    setup_logging(C.OUT_DIR)
    setup_torch(C.TORCH_THREADS)


def train_worker(cfg: str, seed: int) -> None:
    _init()
    from . import prepared
    from .train import train_one

    train_one(prepared.load(), cfg, seed)


def eval_worker(cfg: str, seed: int) -> None:
    _init()
    from . import prepared
    from .evaluate import evaluate_one

    evaluate_one(prepared.load(), cfg, seed)


def run(fn, *args) -> None:
    """Выполнить fn(*args) в отдельном процессе (или в текущем, если ISOLATE_RUNS = False)."""
    if not C.ISOLATE_RUNS:
        fn(*args)
        return
    p = mp.get_context("spawn").Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"{fn.__name__}{args} завершился с кодом {p.exitcode} — см. лог выше")
