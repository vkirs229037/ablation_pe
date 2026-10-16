"""Разбивка пропущенного ВПО (FN) по семействам AVClass.

Считается по всем вредоносным файлам тестового пула (объединение выборок A и B), а не
только по выборке B: доля пропусков (1 − recall) не зависит от баланса классов, а
порог фиксирован (из валидации), поэтому объединение просто даёт больше объектов на
семейство. Для каждой конфигурации и каждого из 3 seed файл считается пропущенным,
если p(ВПО) < порога этой модели; затем доли усредняются по seed.

Для проверки гипотезы «модель пропускает семейства, которых не видела» для каждого
семейства считается число его файлов в обучающей выборке (той, на которой реально
обучались модели), а тестовое ВПО дополнительно группируется по этому числу:
0 (семейства не было в обучении), 1–9, 10–99, ≥ 100.
"""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .prepared import PREP_DIR  # noqa: E402
from .utils import load_json  # noqa: E402

log = logging.getLogger("exp")
NO_FAMILY = "<семейство не указано>"
OTHER = "прочие семейства"
ALL = "все ВПО"


def _families(split: str) -> np.ndarray | None:
    """avclass для каждого объекта выборки split ('train' или 'test') по номерам строк исходного CSV."""
    path = C.TEST_CSV if (split == "test" and C.TEST_CSV.exists()) else C.TRAIN_CSV
    if C.AVCLASS_COL not in pd.read_csv(path, nrows=0).columns:
        log.warning("В %s нет столбца '%s' — разбивка FN по семействам пропущена", path, C.AVCLASS_COL)
        return None
    col = pd.read_csv(path, usecols=[C.AVCLASS_COL], dtype=str, keep_default_na=False)[C.AVCLASS_COL]
    fam = col.str.strip().replace({"": NO_FAMILY, "nan": NO_FAMILY, "None": NO_FAMILY}).to_numpy()
    return fam[np.load(PREP_DIR / "source_rows.npz")[split]]


def _miss_rows(group: np.ndarray, mal: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Доля пропусков в каждой группе тестового ВПО: по конфигурациям, среднее и std по seed."""
    rows = []
    for cfg in C.CONFIGS:
        for s in C.MODEL_SEEDS:
            thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{s}.json")["threshold"]
            missed = np.load(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{s}.npy")[mal] < thr
            total_fn = int(missed.sum())
            for g in labels:
                m = np.ones(len(mal), bool) if g == ALL else group == g
                if not m.any():
                    continue
                fn = int(missed[m].sum())
                rows.append({"config": cfg, "seed": s, "family": g, "n_malware": int(m.sum()), "fn": fn,
                             "miss_rate": fn / m.sum(), "share_of_fn": fn / total_fn if total_fn else 0.0})
    return (pd.DataFrame(rows)
            .groupby(["config", "family", "n_malware"], sort=False)
            .agg(fn_mean=("fn", "mean"), fn_std=("fn", "std"),
                 miss_rate_mean=("miss_rate", "mean"), miss_rate_std=("miss_rate", "std"),
                 share_of_fn_mean=("share_of_fn", "mean"))
            .reset_index())


def fn_by_family() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(таблица по семействам, таблица по числу файлов семейства в обучающей выборке)."""
    fam_test, fam_train = _families("test"), _families("train")
    if fam_test is None or fam_train is None:
        return None
    y_test, y_train = np.load(PREP_DIR / "y_test.npy"), np.load(PREP_DIR / "y_train.npy")
    mal = np.flatnonzero(y_test == 1)
    fam = fam_test[mal]
    train_counts = pd.Series(fam_train[y_train == 1]).value_counts()

    # --- по семействам
    counts = pd.Series(fam).value_counts()
    named = counts[(counts.index != NO_FAMILY) & (counts >= C.FAMILY_MIN_COUNT)].head(C.FAMILY_TOP).index
    group = np.where(np.isin(fam, named) | (fam == NO_FAMILY), fam, OTHER)
    by_family = _miss_rows(group, mal, [ALL, *np.unique(group)])

    n_train_named = {f: int(train_counts.get(f, 0)) for f in named}
    n_train = {ALL: int(train_counts.sum()), NO_FAMILY: int(train_counts.get(NO_FAMILY, 0)),
               OTHER: int(train_counts.drop([*named, NO_FAMILY], errors="ignore").sum()), **n_train_named}
    by_family["n_train"] = by_family.family.map(n_train)
    log.info("ВПО в тестовом пуле: %d; семейств: %d; отдельно показано: %d",
             len(mal), counts.drop(NO_FAMILY, errors="ignore").size, len(named))

    # --- по тому, сколько файлов семейства было в обучающей выборке
    seen = np.array([train_counts.get(f, 0) for f in fam]) if len(fam) else np.zeros(0)
    bins = [(0, 0, "0 (не было в обучении)"), (1, 9, "1–9"), (10, 99, "10–99"), (100, np.inf, "≥ 100")]
    novelty = np.full(len(fam), NO_FAMILY, dtype=object)
    for lo, hi, label in bins:
        novelty[(fam != NO_FAMILY) & (seen >= lo) & (seen <= hi)] = label
    labels = [ALL, *[b[2] for b in bins], NO_FAMILY]
    by_seen = _miss_rows(novelty, mal, labels)
    n_fams = {b[2]: int(pd.Series(fam[novelty == b[2]]).nunique()) for b in bins}
    by_seen["n_families"] = by_seen.family.map(n_fams)
    for lo, hi, label in bins:
        log.info("Семейств с %s файлами в обучении: %d (ВПО в тесте: %d)",
                 label, n_fams[label], int((novelty == label).sum()))
    return by_family, by_seen


# ---------------------------------------------------------------- вывод
def _family_order(agg: pd.DataFrame) -> list[str]:
    """Сверху «все ВПО», затем семейства по убыванию средней (по конфигурациям) доли пропусков,
    внизу «прочие» и «не указано»."""
    fams = agg[~agg.family.isin([ALL, OTHER, NO_FAMILY])]
    order = fams.groupby("family").miss_rate_mean.mean().sort_values(ascending=False).index.tolist()
    return [ALL, *order, *[f for f in (OTHER, NO_FAMILY) if f in set(agg.family)]]


def _seen_order(agg: pd.DataFrame) -> list[str]:
    order = [ALL, "0 (не было в обучении)", "1–9", "10–99", "≥ 100", NO_FAMILY]
    return [f for f in order if f in set(agg.family)]


def _label_family(agg: pd.DataFrame):
    info = agg.drop_duplicates("family").set_index("family")
    return lambda f: f"{f}  (тест {info.n_malware[f]}, обуч. {info.n_train[f]})"


def _label_seen(agg: pd.DataFrame):
    info = agg.drop_duplicates("family").set_index("family")

    def lab(f):
        nf = info.n_families.get(f)
        return f"{f}  (тест {info.n_malware[f]}" + (f", семейств {int(nf)})" if pd.notna(nf) else ")")
    return lab


def _heatmap(agg: pd.DataFrame, order: list[str], label, title: str, xlabel: str, path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    from .report import INK, INK_MUTED

    cfgs = list(C.CONFIGS)
    piv = agg.pivot(index="family", columns="config", values="miss_rate_mean").loc[order, cfgs]
    fn = agg.pivot(index="family", columns="config", values="fn_mean").loc[order, cfgs]
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#2a78d6", "#0d3a73"])
    fig, ax = plt.subplots(figsize=(1.5 * len(cfgs) + 5.5, 0.42 * len(order) + 1.8))
    ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(order)):
        for j in range(len(cfgs)):
            v, k = piv.iat[i, j], fn.iat[i, j]
            ax.text(j, i, f"{v:.0%}\n({k:.1f})", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(cfgs)), cfgs, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [label(f) for f in order], fontsize=8, color=INK)
    ax.axhline(0.5, color="white", lw=3)  # отделить строку «все ВПО»
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title(title, color=INK, fontsize=10, pad=28)
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fn_by_family(agg: pd.DataFrame, path) -> None:
    _heatmap(agg, _family_order(agg), _label_family(agg),
             "Доля пропущенного ВПО (FN) по семействам AVClass; в скобках — среднее число FN\n"
             "все ВПО тестового пула, порог из валидации, среднее по 3 seed",
             "тест — число ВПО семейства в тестовом пуле; обуч. — в обучающей выборке", path)


def plot_fn_by_seen(agg: pd.DataFrame, path) -> None:
    _heatmap(agg, _seen_order(agg), _label_seen(agg),
             "Доля пропущенного ВПО (FN) в зависимости от того, сколько файлов его семейства\n"
             "было в обучающей выборке; в скобках — среднее число FN, среднее по 3 seed",
             "тест — число ВПО в тестовом пуле; семейств — сколько разных семейств в группе", path)


def _md(agg: pd.DataFrame, order: list[str], extra: tuple[str, str]) -> str:
    cfgs = list(C.CONFIGS)
    col, title = extra
    lines = [f"| Группа | n (тест) | {title} | " + " | ".join(cfgs) + " |",
             "|---|---|---" + "|---" * len(cfgs) + "|"]
    for f in order:
        sub = agg[agg.family == f].set_index("config")
        x = sub[col].iloc[0]
        cells = [f"{sub.at[c, 'miss_rate_mean']:.1%} ({sub.at[c, 'fn_mean']:.1f})" for c in cfgs]
        lines.append(f"| {f} | {int(sub.n_malware.iloc[0])} | {'' if pd.isna(x) else int(x)} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown_family(agg: pd.DataFrame) -> str:
    return _md(agg, _family_order(agg), ("n_train", "n (обуч.)"))


def markdown_seen(agg: pd.DataFrame) -> str:
    return _md(agg, _seen_order(agg), ("n_families", "семейств"))
