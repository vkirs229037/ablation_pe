"""Запуск эксперимента: детекция ВПО при дисбалансе классов (EMBER 2024, MLP).

Данные: каталог EMBER2024_DIR (по умолчанию data/ember2024) с официальными
сырыми *.jsonl и векторизованными thrember файлами X_train.dat / X_test.dat /
X_challenge.dat. Путь можно переопределить переменной окружения EMBER2024_DIR.

Этапы (можно запускать по отдельности, результаты сохраняются в results/):
    vectorize — при отсутствии X_*.dat векторизовать EMBER 2024 пакетом thrember
    prepare   — метаданные, дедупликация, недельные выборки, OHE/log1p/StandardScaler
    train     — 6 конфигураций + LightGBM baseline × 3 seed
    evaluate  — A, B (10 вариантов), challenge; bootstrap ДИ полноты
    shap      — SHAP DeepExplainer на challenge
    report    — сводные таблицы, PR-кривые, графики, семейства, SHAP
    all       — всё по порядку (по умолчанию)

Примеры:
    python experiment.py
    python experiment.py --stage train --configs headers api
"""
import argparse
import logging
import time

from exp import config as C
from exp.utils import environment_info, save_json, setup_logging, setup_torch

log = logging.getLogger("exp")
STAGES = ["vectorize", "prepare", "train", "evaluate", "shap", "report"]


def stage_vectorize():
    missing = [p for p in C.VECTOR_FILE.values() if not p.exists()]
    if not missing:
        log.info("Векторизованные файлы уже есть — этап vectorize пропущен")
        return
    try:
        import thrember
    except ImportError as e:
        raise ImportError(
            "Для векторизации нужен пакет thrember (EMBER feature version 3). "
            "Установите его: pip install git+https://github.com/FutureComputing4AI/EMBER2024.git"
        ) from e
    log.info("Векторизация EMBER 2024 через thrember в %s", C.DATA_DIR)
    thrember.create_vectorized_features(C.DATA_DIR)
    missing = [p for p in C.VECTOR_FILE.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"thrember не создал файлы: {missing}")


def stage_prepare():
    import joblib
    import numpy as np

    from exp import prepared
    from exp.data import make_splits, open_vector, read_subset
    from exp.features import Preprocessor, build_layout

    train_meta = read_subset("train")
    test_meta = read_subset("test")
    chal_meta = read_subset("challenge")
    splits = make_splits(train_meta, test_meta, chal_meta)

    layout = build_layout()
    prep = Preprocessor(layout)
    Xtr, Xte, Xch = open_vector("train"), open_vector("test"), open_vector("challenge")

    def rows(meta, idx):
        return meta["rows"][idx]

    specs = {
        "train": [(Xtr, rows(train_meta, splits["train"]))],
        "val_es": [(Xtr, rows(train_meta, splits["val_es"]))],
        "val_cal": [(Xtr, rows(train_meta, splits["val_cal"]))],
        "test": [(Xte, test_meta["rows"])],
        "challenge": [
            (Xch, splits["challenge"]["rows_challenge"]),
            (Xte, splits["challenge"]["rows_legit"]),
        ],
    }
    log.info("Обучение OHE и StandardScaler только на train (%d объектов)", len(specs["train"][0][1]))
    prep.fit(Xtr, specs["train"][0][1])

    prepared.PREP_DIR.mkdir(parents=True, exist_ok=True)
    for name, sp in specs.items():
        n = prep.transform_to_memmap(sp, prepared.PREP_DIR / f"X_{name}.npy")
        log.info("Записано X_%s: %d × %d", name, n, layout.dim)

    y = {
        "train": train_meta["label"][splits["train"]],
        "val_es": train_meta["label"][splits["val_es"]],
        "val_cal": train_meta["label"][splits["val_cal"]],
        "test": test_meta["label"],
        "challenge": splits["challenge"]["label"],
    }
    source_rows = {
        "train": rows(train_meta, splits["train"]),
        "val_es": rows(train_meta, splits["val_es"]),
        "val_cal": rows(train_meta, splits["val_cal"]),
        "test": test_meta["rows"],
        "challenge": splits["challenge"]["rows_challenge"],
        "challenge_legit": splits["challenge"]["rows_legit"],
    }
    challenge_meta = {
        "label": splits["challenge"]["label"].astype(np.int8),
        "family": splits["challenge"]["family"],
        "family_confidence": splits["challenge"]["family_confidence"].astype(np.float32),
        "sha256": splits["challenge"]["sha256"],
    }

    joblib.dump({"layout": layout, "preprocessor": prep}, prepared.PREPROCESSOR_FILE)

    tr = test_meta["label"]
    info = {
        "dataset": "EMBER 2024 (PE: Win32, Win64, Dot_Net), feature version 3",
        "dim": layout.dim,
        "group_dims": {g: b - a for g, (a, b) in layout.group_slices.items()},
        "train_size": len(y["train"]),
        "train_malware_share": float(y["train"].mean()),
        "val_es_size": len(y["val_es"]),
        "val_es_malware_share": float(y["val_es"].mean()),
        "val_cal_size": len(y["val_cal"]),
        "val_cal_malware_share": float(y["val_cal"].mean()),
        "test_pool_size": len(y["test"]),
        "test_a_size": int(len(splits["test_a"])),
        "test_a_malware_share": float(tr[splits["test_a"]].mean()),
        "test_b_size": int(len(splits["test_b"][0])),
        "test_b_malware_share": float(np.mean([tr[b].mean() for b in splits["test_b"]])),
        "test_b_variants": len(splits["test_b"]),
        "challenge_size": int(len(y["challenge"])),
        "challenge_malware_share": float(y["challenge"].mean()),
        "challenge_files": int(len(splits["challenge"]["rows_challenge"])),
        "challenge_legit": int(len(splits["challenge"]["rows_legit"])),
        "train_weeks": C.EXPECTED_TRAIN_WEEKS,
        "test_weeks": C.EXPECTED_TEST_WEEKS,
    }
    for name, meta in (("train", train_meta), ("test", test_meta), ("challenge", chal_meta)):
        for k, v in meta["stats"].items():
            info[f"{name}_{k}"] = v
    prepared.save_y_and_indices(y, splits["test_a"], splits["test_b"], source_rows,
                                challenge_meta, info)
    log.info("Подготовлено: %s", prepared.PREP_DIR)


def stage_train(configs):
    from exp import workers

    for cfg in configs:
        for seed in C.MODEL_SEEDS:
            log.info("Обучение: %s, seed %d (отдельный процесс)", cfg, seed)
            workers.run(workers.train_worker, cfg, seed)


def stage_evaluate(configs):
    from exp import workers
    from exp.prepared import load
    from exp.stats import compute_recall_ci

    for cfg in configs:
        for seed in C.MODEL_SEEDS:
            log.info("Тестирование: %s, seed %d (отдельный процесс)", cfg, seed)
            workers.run(workers.eval_worker, cfg, seed)
    ok = all((C.OUT_DIR / "eval" / f"prob_test_{c}_seed{s}.npy").exists()
             and (C.OUT_DIR / "eval" / f"prob_challenge_{c}_seed{s}.npy").exists()
             for c in configs for s in C.MODEL_SEEDS)
    if ok:
        compute_recall_ci(load(), configs)


def stage_shap():
    from exp.explain import explain_all
    from exp.prepared import load

    explain_all(load())


def stage_report():
    from exp.report import make_report

    make_report()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES + ["all"], default="all")
    p.add_argument("--configs", nargs="+", choices=list(C.ALL_MODELS), default=list(C.ALL_MODELS),
                   help="модели для этапов train/evaluate")
    args = p.parse_args()

    setup_logging(C.OUT_DIR)
    setup_torch(C.TORCH_THREADS)
    env = environment_info(C.TORCH_THREADS)
    save_json(env, C.OUT_DIR / "environment.json")
    log.info("Среда: %s", env)

    stages = STAGES if args.stage == "all" else [args.stage]
    for st in stages:
        t0 = time.perf_counter()
        log.info("===== Этап: %s =====", st)
        if st == "vectorize":
            stage_vectorize()
        elif st == "prepare":
            stage_prepare()
        elif st == "train":
            stage_train(args.configs)
        elif st == "evaluate":
            stage_evaluate(args.configs)
        elif st == "shap":
            stage_shap()
        else:
            stage_report()
        log.info("Этап %s завершён за %.1f с", st, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
