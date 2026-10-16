"""Bootstrap 95% ДИ для таблицы 12: доля пропусков (1 − recall) по группам семейств
(по числу файлов семейства в обучающей выборке) и разница с fusion.

Кластерный bootstrap по семействам: ресэмплируются семейства целиком (с возвращением),
а не отдельные файлы, т.к. файлы одного семейства похожи и не независимы.
Пропуск файла усредняется по 3 seed; ресэмплы общие для всех конфигураций (парное сравнение).
Файлы без семейства в bootstrap не участвуют (их нельзя сгруппировать).

Запуск из корня проекта (там же, где run_experiment.py), после этапов prepare/train/evaluate:
    python -m exp.family_ci
Результат: results/report/fn_by_train_count_ci.csv
"""
import numpy as np
import pandas as pd

from . import config as C
from .families import NO_FAMILY, _families
from .prepared import PREP_DIR
from .utils import load_json

BINS = [(0, 0, "0 (не было в обучении)"), (1, 9, "1–9"), (10, 99, "10–99"), (100, np.inf, "≥ 100")]
REF = "fusion"


def main() -> None:
    fam_test, fam_train = _families("test"), _families("train")
    y_test, y_train = np.load(PREP_DIR / "y_test.npy"), np.load(PREP_DIR / "y_train.npy")
    mal = np.flatnonzero(y_test == 1)
    fam = fam_test[mal]
    train_counts = pd.Series(fam_train[y_train == 1]).value_counts()
    seen = np.array([train_counts.get(f, 0) for f in fam])

    # пропуск каждого тестового ВПО, усреднённый по seed: {cfg: массив длины len(mal)}
    miss = {}
    for cfg in C.CONFIGS:
        per_seed = []
        for s in C.MODEL_SEEDS:
            thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{s}.json")["threshold"]
            per_seed.append(np.load(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{s}.npy")[mal] < thr)
        miss[cfg] = np.mean(per_seed, axis=0)

    rng = np.random.default_rng(C.DATA_SEED)
    rows = []
    for lo, hi, label in BINS:
        m = (fam != NO_FAMILY) & (seen >= lo) & (seen <= hi)
        fams, inv = np.unique(fam[m], return_inverse=True)
        n_f = len(fams)
        if n_f == 0:
            continue
        # по семействам: число файлов и сумма пропусков
        n_files = np.bincount(inv, minlength=n_f)
        s_miss = {cfg: np.bincount(inv, weights=miss[cfg][m], minlength=n_f) for cfg in C.CONFIGS}
        # веса ресэмплов: сколько раз каждое семейство попало в ресэмпл
        w = np.stack([np.bincount(rng.integers(0, n_f, n_f), minlength=n_f)
                      for _ in range(C.BOOTSTRAP_ROUNDS)])          # R × n_f
        denom = w @ n_files
        boot = {cfg: (w @ s_miss[cfg]) / denom for cfg in C.CONFIGS}
        for cfg in C.CONFIGS:
            point = s_miss[cfg].sum() / n_files.sum()
            lo_ci, hi_ci = np.percentile(boot[cfg], [2.5, 97.5])
            d = boot[cfg] - boot[REF]
            d_point = point - s_miss[REF].sum() / n_files.sum()
            d_lo, d_hi = np.percentile(d, [2.5, 97.5])
            rows.append({"group": label, "n_files": int(n_files.sum()), "n_families": n_f, "config": cfg,
                         "miss_rate": point, "ci_low": lo_ci, "ci_high": hi_ci,
                         "diff_vs_fusion": d_point, "diff_ci_low": d_lo, "diff_ci_high": d_hi,
                         "significant": cfg != REF and (d_lo > 0 or d_hi < 0)})
    out = pd.DataFrame(rows)
    path = C.OUT_DIR / "report" / "fn_by_train_count_ci.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(4).to_string(index=False))
    print(f"\nСохранено: {path}")


if __name__ == "__main__":
    main()
