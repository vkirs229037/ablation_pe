"""Запуск эксперимента: детекция ВПО при дисбалансе классов (EMBER 2018, fusion MLP).

Этапы (можно запускать по отдельности, результаты каждого сохраняются в results/):
    prepare  — чтение CSV, выборки, кодирование и масштабирование признаков
    train    — обучение 5 конфигураций × 3 seed, подбор порога на валидации
    evaluate — тестовые выборки A и B, bootstrap-ДИ
    shap     — SHAP DeepExplainer на тестовой B
    shap_plots — только графики по категориям (усреднённый waterfall, decision plot)
               по уже посчитанным SHAP-значениям; в «all» не входит
    report   — сводные таблицы и графики
    all      — всё по порядку (по умолчанию)

Примеры:
    python run_experiment.py
    python run_experiment.py --stage train --configs headers api
"""
import argparse
import logging
import time

import numpy as np

from exp import config as C
from exp.utils import environment_info, save_json, setup_logging, setup_torch

log = logging.getLogger("exp")
STAGES = ["prepare", "train", "evaluate", "shap", "report"]


def stage_prepare():
    from exp import prepared
    from exp.data import load_parts, make_splits
    from exp.features import FeatureBuilder

    train_part, test_part, info = load_parts()
    s = make_splits(train_part, test_part)
    del train_part, test_part
    for k in ("train", "val"):
        y = s[k][C.LABEL_COL].to_numpy()
        info[f"{k}_size"], info[f"{k}_malware_share"] = len(y), float(y.mean())
    yt = s["test"][C.LABEL_COL].to_numpy()
    info["test_a_size"], info["test_a_malware_share"] = len(s["test_a_idx"]), float(yt[s["test_a_idx"]].mean())
    info["test_b_size"] = len(s["test_b_idx"][0])
    info["test_b_malware_share"] = float(np.mean([yt[b].mean() for b in s["test_b_idx"]]))
    info["test_b_variants"] = len(s["test_b_idx"])
    for k in ("train", "val", "test_a", "test_b"):
        log.info("Выборка %-6s: %6d объектов, доля ВПО %.3f", k, info[f"{k}_size"], info[f"{k}_malware_share"])

    log.info("Обучение препроцессоров на обучающей выборке")
    builder = FeatureBuilder(s["train"].columns).fit(s["train"])
    X, y = {}, {}
    for k in ("train", "val", "test"):
        log.info("Преобразование: %s", k)
        X[k] = builder.transform(s[k])
        y[k] = s[k][C.LABEL_COL].to_numpy().astype(np.int8)
    info["n_features"] = X["train"].shape[1]
    info["features_per_group"] = {g: e - st for g, (st, e) in builder.group_slices.items()}
    prepared.save(X, y, s["test_a_idx"], s["test_b_idx"], builder)
    # номера строк исходного CSV в каждой выборке — для воспроизводимости
    np.savez_compressed(prepared.PREP_DIR / "source_rows.npz",
                        **{k: s[k]["_row"].to_numpy() for k in ("train", "val", "test")})
    save_json(info, prepared.PREP_DIR / "split_info.json")


def stage_train(configs):
    from exp import workers

    for cfg in configs:
        for seed in C.MODEL_SEEDS:
            log.info("Обучение: %s, seed %d (отдельный процесс)", cfg, seed)
            workers.run(workers.train_worker, cfg, seed)


def stage_evaluate(configs):
    from exp import prepared, workers
    from exp.evaluate import bootstrap

    (C.OUT_DIR / "eval").mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        for seed in C.MODEL_SEEDS:
            log.info("Тестирование: %s, seed %d (отдельный процесс)", cfg, seed)
            workers.run(workers.eval_worker, cfg, seed)
    if all((C.OUT_DIR / "eval" / f"prob_{c}_seed{s}.npy").exists() for c in C.CONFIGS for s in C.MODEL_SEEDS):
        log.info("Bootstrap-ДИ PR-AUC (%d ресэмплов)", C.BOOTSTRAP_ROUNDS)
        bootstrap(prepared.load())


def stage_shap_plots():
    from exp import prepared
    from exp.explain import category_plots_from_saved

    category_plots_from_saved(prepared.load())


def stage_shap():
    from exp import prepared
    from exp.explain import explain_all

    explain_all(prepared.load())


def stage_report():
    from exp.report import make_report

    make_report()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=STAGES + ["shap_plots", "all"], default="all")
    p.add_argument("--configs", nargs="+", choices=list(C.CONFIGS), default=list(C.CONFIGS),
                   help="конфигурации для этапов train/evaluate")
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
        if st == "prepare":
            stage_prepare()
        elif st == "train":
            stage_train(args.configs)
        elif st == "evaluate":
            stage_evaluate(args.configs)
        elif st == "shap":
            stage_shap()
        elif st == "shap_plots":
            stage_shap_plots()
        else:
            stage_report()
        log.info("Этап %s завершён за %.1f с", st, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
