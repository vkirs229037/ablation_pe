"""Запуск обучения и тестирования каждой модели в отдельном «свежем» процессе.

Нужен для воспроизводимых замеров памяти: аллокаторы памяти не возвращают
освобождённую память системе и переиспользуют её. В отдельном процессе
(метод spawn) измеряемый код выполняется впервые.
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

    data = prepared.load()
    if cfg == C.BASELINE_NAME:
        from .baseline import train_baseline

        train_baseline(data, seed)
    else:
        from .train import train_one

        train_one(data, cfg, seed)


def eval_worker(cfg: str, seed: int) -> None:
    _init()
    from . import prepared

    data = prepared.load()
    if cfg == C.BASELINE_NAME:
        from .evaluate import evaluate_baseline

        evaluate_baseline(data, seed)
    else:
        from .evaluate import evaluate_one

        evaluate_one(data, cfg, seed)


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
