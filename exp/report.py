"""Сводная таблица, графики потерь, компромисс «время — качество», итоговый отчёт."""
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from .utils import load_json  # noqa: E402

log = logging.getLogger("exp")
REP_DIR = C.OUT_DIR / "report"

# Фиксированное соответствие «конфигурация — цвет» во всех графиках (категориальная палитра,
# порядок не меняется); идентичность дублируется маркером и подписью, а не только цветом.
COLORS = {"headers": "#2a78d6", "strings": "#eb6834", "bytes": "#1baf7a", "api": "#eda100", "fusion": "#4a3aa7",
          "concat": "#7a7974"}
MARKERS = {"headers": "o", "strings": "s", "bytes": "^", "api": "D", "fusion": "*", "concat": "P"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

QUALITY = ["pr_auc", "roc_auc", "precision", "recall", "f1", "fpr"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _ms(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


_TEST_IDX = None


def _test_indices():
    """Метки тестового пула и индексы выборок A и B (без загрузки матриц признаков)."""
    global _TEST_IDX
    if _TEST_IDX is None:
        prep = C.OUT_DIR / "prepared"
        b = np.load(prep / "test_b_idx.npz")
        _TEST_IDX = (np.load(prep / "y_test.npy"), np.load(prep / "test_a_idx.npy"),
                     [b[f"arr_{i}"] for i in range(len(b.files))])
    return _TEST_IDX


def _recall_at_fpr(y, prob, fpr_max) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y, prob)
    return float(tpr[fpr < fpr_max].max())


def collect() -> pd.DataFrame:
    """Одна строка на конфигурацию; для каждой метрики — среднее и std.

    A: по 3 seed. B: по всем парам (seed × вариант выборки B), т.е. по 30 значениям.
    """
    rows = []
    for cfg in C.CONFIGS:
        tr = [load_json(C.OUT_DIR / "train" / f"{cfg}_seed{s}.json") for s in C.MODEL_SEEDS]
        ev = [load_json(C.OUT_DIR / "eval" / f"{cfg}_seed{s}.json") for s in C.MODEL_SEEDS]
        row = {"config": cfg}

        def put(name, vals):
            row[f"{name}_mean"], row[f"{name}_std"] = _ms(vals)

        for m in QUALITY:
            put(f"A_{m}", [e["A"][m] for e in ev])
            put(f"B_{m}", [b[m] for e in ev for b in e["B"]])
        # деградация при переходе 50/50 -> 5/95 (по seed: A минус среднее по вариантам B)
        for m in ("pr_auc", "precision"):
            put(f"drop_{m}", [e["A"][m] - np.mean([b[m] for b in e["B"]]) for e in ev])
        put("train_time_total_s", [t["train_time_total_s"] for t in tr])
        put("epoch_train_time_s", [t["epoch_train_time_mean_s"] for t in tr])
        put("epochs_run", [t["epochs_run"] for t in tr])
        put("train_peak_rss_delta_mb", [t["train_peak_rss_delta_mb"] for t in tr])
        put("params", [t["params"]["total"] for t in tr])
        put("model_size_kb", [t["model_size_bytes"] / 1024 for t in tr])
        put("A_infer_ms_per_object", [e["A"]["infer_time_per_object_ms"] for e in ev])
        put("B_infer_ms_per_object", [b["infer_time_per_object_ms"] for e in ev for b in e["B"]])
        # ОП инференса: один «холодный» замер на (модель, seed) в отдельном процессе
        put("infer_peak_rss_delta_mb", [e.get("infer_peak_rss_delta_mb", np.nan) for e in ev])
        put("mem_estimate_train_mb", [t.get("mem_estimate_train_mb", np.nan) for t in tr])
        put("mem_estimate_infer_mb", [t.get("mem_estimate_infer_mb", np.nan) for t in tr])
        row["memory_method"] = ",".join(sorted({x.get("memory_method", "?") for x in tr + ev}))
        put("threshold", [t["threshold"] for t in tr])
        # перенос порога: FPR и recall на валидации (где порог подбирался) против теста
        put("val_fpr", [t["val_fpr"] for t in tr])
        put("val_recall", [t["val_recall"] for t in tr])
        # «оракульный» recall при FPR < 1%, порог подобран прямо по тесту: сравнение моделей
        # при действительно одинаковом FPR (на тесте фактический FPR у моделей разный)
        y, a_idx, b_idx = _test_indices()
        probs = [np.load(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{s}.npy") for s in C.MODEL_SEEDS]
        put("A_oracle_recall", [_recall_at_fpr(y[a_idx], p[a_idx], C.FPR_MAX) for p in probs])
        put("B_oracle_recall", [_recall_at_fpr(y[b], p[b], C.FPR_MAX) for p in probs for b in b_idx])
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(df: pd.DataFrame, cols: list[tuple[str, str, int]]) -> str:
    """Markdown-таблица «среднее ± std»."""
    head = "| Конфигурация | " + " | ".join(t for _, t, _ in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = [f"{r[c + '_mean']:.{d}f} ± {r[c + '_std']:.{d}f}" for c, _, d in cols]
        lines.append(f"| {r['config']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_losses() -> None:
    fig, axes = plt.subplots(1, len(C.CONFIGS), figsize=(4 * len(C.CONFIGS), 3.4), sharey=True)
    for ax, cfg in zip(axes, C.CONFIGS):
        for s in C.MODEL_SEEDS:
            h = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{s}.json")["history"]
            ep = np.arange(1, len(h["train_loss"]) + 1)
            ax.plot(ep, h["train_loss"], color=COLORS[cfg], lw=2, alpha=0.9,
                    label="train" if s == C.MODEL_SEEDS[0] else None)
            ax.plot(ep, h["val_loss"], color=COLORS[cfg], lw=2, ls="--", alpha=0.9,
                    label="val" if s == C.MODEL_SEEDS[0] else None)
        ax.set_title(cfg, color=INK, fontsize=11)
        ax.set_xlabel("эпоха", color=INK_MUTED)
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("BCE loss", color=INK_MUTED)
    fig.suptitle(f"Потери на обучении и валидации ({len(C.MODEL_SEEDS)} seed)", color=INK)
    fig.tight_layout()
    fig.savefig(REP_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)


def plot_tradeoff(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in df.iterrows():
        cfg = r["config"]
        ax.errorbar(r["B_infer_ms_per_object_mean"], r["B_pr_auc_mean"],
                    xerr=r["B_infer_ms_per_object_std"], yerr=r["B_pr_auc_std"],
                    fmt=MARKERS[cfg], color=COLORS[cfg], ms=9, elinewidth=1.2, capsize=3,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(cfg, (r["B_infer_ms_per_object_mean"], r["B_pr_auc_mean"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=9, color=INK)
    ax.set_xscale("log")
    # Подписи засечек — обычные десятичные числа (1, 2, 5 × 10^k), без mathtext:
    # стандартный формат логарифмической оси пишет их как LaTeX ("$\mathdefault{2\times10^{-3}}$")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("время инференса на объект, мс (лог. шкала)", color=INK_MUTED)
    ax.set_ylabel("PR-AUC на выборке B (5/95)", color=INK_MUTED)
    ax.set_title("Компромисс «качество — стоимость»", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(REP_DIR / "tradeoff_time_vs_prauc.png", dpi=150)
    plt.close(fig)


CM_KEYS = ["tn", "fp", "fn", "tp"]


def _fpr_noise_note(split_info: dict) -> str:
    """Стандартная ошибка оценки FPR ≈ ограничения: чтобы отличить сдвиг от случайного разброса."""
    p = C.FPR_MAX
    n_val = round(split_info["val_size"] * (1 - split_info["val_malware_share"]))
    n_b = round(split_info["test_b_size"] * (1 - split_info["test_b_malware_share"]))
    se = lambda n: 100 * np.sqrt(p * (1 - p) / n)  # noqa: E731
    return (f"Легитимных файлов: на валидации {n_val}, в тесте B {n_b}. Стандартная ошибка оценки FPR "
            f"на уровне {100 * p:g}%: ±{se(n_val):.2f} п.п. на валидации и ±{se(n_b):.2f} п.п. на тесте B — "
            "расхождение больше нескольких таких ошибок не объясняется случайным разбросом.")


def plot_fpr_shift(df: pd.DataFrame) -> None:
    """FPR на валидации (где выбран порог) и на тесте: сдвиг при переносе порога на более поздние файлы."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cfgs = list(df["config"])
    for i, r in df.reset_index(drop=True).iterrows():
        c = COLORS[r["config"]]
        v, t = 100 * r["val_fpr_mean"], 100 * r["B_fpr_mean"]
        ax.plot([i, i], [v, t], color=c, lw=2, zorder=1)
        ax.errorbar(i, v, yerr=100 * r["val_fpr_std"], fmt="o", ms=8, mfc="white", mec=c, mew=2,
                    color=c, capsize=3, zorder=2, label="валидация (подбор порога)" if i == 0 else None)
        ax.errorbar(i, t, yerr=100 * r["B_fpr_std"], fmt="o", ms=8, color=c, mec="white", mew=1.5,
                    capsize=3, zorder=3, label="тест B" if i == 0 else None)
        ax.annotate(f"{t:.2f}%", (i, t), textcoords="offset points", xytext=(10, 0), va="center",
                    fontsize=8, color=INK)
    ax.axhline(100 * C.FPR_MAX, color=INK_MUTED, lw=1, ls="--")
    ax.text(-0.45, 100 * C.FPR_MAX, f"ограничение {100 * C.FPR_MAX:g}%", va="bottom", ha="left",
            fontsize=8, color=INK_MUTED)
    ax.set_xticks(range(len(cfgs)), cfgs)
    ax.set_xlim(-0.5, len(cfgs) - 0.3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("FPR, %", color=INK_MUTED)
    ax.set_title("FPR при пороге из валидации: валидация против теста", color=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D  # маркеры легенды — нейтральным цветом, цвет несёт конфигурация
    handles = [Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=INK_MUTED, mew=2,
                      label="валидация (подбор порога)"),
               Line2D([], [], ls="", marker="o", ms=8, color=INK_MUTED, label="тест B")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(REP_DIR / "fpr_val_vs_test.png", dpi=150)
    plt.close(fig)


def collect_confusion() -> pd.DataFrame:
    """Матрицы ошибок при пороге из валидации: среднее и std числа объектов в каждой ячейке.

    A — по 3 seed; B — по 3 seed × 10 вариантов выборки B.
    """
    rows = []
    for cfg in C.CONFIGS:
        ev = [load_json(C.OUT_DIR / "eval" / f"{cfg}_seed{s}.json") for s in C.MODEL_SEEDS]
        for test_set, recs in [("A", [e["A"] for e in ev]), ("B", [b for e in ev for b in e["B"]])]:
            row = {"set": test_set, "config": cfg}
            for k in CM_KEYS:
                row[f"{k}_mean"], row[f"{k}_std"] = _ms([r["confusion"][k] for r in recs])
            rows.append(row)
    return pd.DataFrame(rows)


def plot_confusion(cm: pd.DataFrame) -> None:
    """Сетка 2 × 5: строки — тестовые выборки A и B, столбцы — конфигурации.

    В ячейке — среднее число объектов и доля от истинного класса (доля по строке),
    цвет — та же доля: при дисбалансе 5/95 сырые числа по классам несопоставимы,
    а доли по строкам — это recall (нижняя строка) и FPR / 1 − FPR (верхняя).
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#2a78d6", "#0d3a73"])
    sets = [s for s in ("A", "B") if s in set(cm["set"])]
    cfgs = list(C.CONFIGS)
    fig, axes = plt.subplots(len(sets), len(cfgs), figsize=(2.6 * len(cfgs), 2.7 * len(sets) + 0.6),
                             squeeze=False)
    titles = {"A": "тестовая A (50/50)", "B": "тестовая B (5/95)"}
    for i, s in enumerate(sets):
        for j, cfg in enumerate(cfgs):
            ax = axes[i, j]
            r = cm[(cm["set"] == s) & (cm["config"] == cfg)].iloc[0]
            counts = np.array([[r["tn_mean"], r["fp_mean"]], [r["fn_mean"], r["tp_mean"]]])
            share = counts / counts.sum(axis=1, keepdims=True).clip(min=1e-12)
            ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    n = counts[a, b]
                    txt = f"{n:.0f}" if n >= 100 else f"{n:.1f}"
                    ax.text(b, a, f"{txt}\n{share[a, b]:.1%}", ha="center", va="center", fontsize=9,
                            color="white" if share[a, b] > 0.55 else INK)
            ax.set_xticks([0, 1], ["легит.", "ВПО"], fontsize=8, color=INK_MUTED)
            ax.set_yticks([0, 1], ["легит.", "ВПО"], fontsize=8, color=INK_MUTED)
            ax.tick_params(length=0)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if i == 0:
                ax.set_title(cfg, color=INK, fontsize=11)
            if i == len(sets) - 1:
                ax.set_xlabel("предсказано", color=INK_MUTED, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{titles[s]}\nистинный класс", color=INK_MUTED, fontsize=9)
    fig.suptitle("Матрицы ошибок при пороге из валидации (среднее число объектов; доля от истинного класса)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(REP_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def _cm_table(cm: pd.DataFrame, test_set: str) -> str:
    lines = ["| Конфигурация | TN | FP | FN | TP |", "|---|---|---|---|---|"]
    for _, r in cm[cm["set"] == test_set].iterrows():
        cells = [f"{r[k + '_mean']:.1f} ± {r[k + '_std']:.1f}" for k in CM_KEYS]
        lines.append(f"| {r['config']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_report() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(REP_DIR / "summary.csv", index=False)
    cm = collect_confusion()
    cm.to_csv(REP_DIR / "confusion.csv", index=False)
    plot_losses()
    plot_tradeoff(df)
    plot_confusion(cm)
    plot_fpr_shift(df)

    from .families import (fn_by_family, markdown_family, markdown_seen, plot_fn_by_family,
                           plot_fn_by_seen)
    fam_res = fn_by_family()
    if fam_res is not None:
        fam, seen = fam_res
        fam.to_csv(REP_DIR / "fn_by_avclass.csv", index=False)
        seen.to_csv(REP_DIR / "fn_by_train_count.csv", index=False)
        plot_fn_by_family(fam, REP_DIR / "fn_by_avclass.png")
        plot_fn_by_seen(seen, REP_DIR / "fn_by_train_count.png")

    env = load_json(C.OUT_DIR / "environment.json")
    data = load_json(C.OUT_DIR / "prepared" / "split_info.json")
    md = ["# Результаты эксперимента", ""]
    md += ["## Среда", "", f"- CPU: {env['cpu']} ({env['cpu_physical_cores']} физ. / "
           f"{env['cpu_logical_cores']} лог. ядер), ОП {env['ram_total_gb']} ГБ",
           f"- ОС: {env['os']}; Python {env['python']}; потоков PyTorch: {env['torch_threads']}",
           "- Версии: " + ", ".join(f"{k} {v}" for k, v in env["versions"].items()), ""]
    md += ["## Данные", ""] + [f"- {k}: {v}" for k, v in data.items()] + [""]

    def table(title, prefix):
        cols = [(f"{prefix}_pr_auc", "PR-AUC", 4), (f"{prefix}_roc_auc", "ROC-AUC", 4),
                (f"{prefix}_precision", "Precision", 4), (f"{prefix}_recall", "Recall", 4),
                (f"{prefix}_f1", "F1", 4), (f"{prefix}_fpr", "FPR", 4)]
        return [f"## {title}", "", _fmt(df, cols), ""]

    md += table("Качество, тестовая A (50/50), по 3 seed", "A")
    md += table("Качество, тестовая B (5/95), по 3 seed × 10 вариантов", "B")
    md += ["## Перенос порога с валидации на тест", "",
           f"Порог подбирался на валидации (максимальный recall при FPR < {100 * C.FPR_MAX:g}%) и без изменений "
           "применялся к тесту. Ограничение на FPR выполняется на валидации по построению; на тесте фактический "
           "FPR может отличаться — тестовые файлы появились позже обучающих и валидационных. "
           f"Recall@FPR<{100 * C.FPR_MAX:g}% (оракул) — recall при пороге, подобранном прямо по тесту: "
           "сравнение моделей при действительно одинаковом FPR (на практике такой порог недоступен).", "",
           _fmt(df, [("threshold", "Порог", 4), ("val_fpr", "FPR вал.", 4), ("A_fpr", "FPR тест A", 4),
                     ("B_fpr", "FPR тест B", 4), ("val_recall", "Recall вал.", 4), ("B_recall", "Recall тест B", 4),
                     ("B_oracle_recall", f"Recall@FPR<{100 * C.FPR_MAX:g}% тест B (оракул)", 4)]), "",
           _fpr_noise_note(data), "", "![](fpr_val_vs_test.png)", ""]
    md += ["## Матрицы ошибок (порог из валидации, FPR < 1%)", "",
           "Среднее ± std числа объектов: TN — легитимный распознан верно, FP — ложная тревога, "
           "FN — пропущенное ВПО, TP — обнаруженное ВПО.", "",
           "### Тестовая A (50/50), по 3 seed", "", _cm_table(cm, "A"), "",
           "### Тестовая B (5/95), по 3 seed × 10 вариантов", "", _cm_table(cm, "B"), "",
           "![](confusion_matrices.png)", ""]
    if fam_res is not None:
        md += ["## Пропуски (FN) по семействам AVClass", "",
               "Доля пропущенных файлов семейства (1 − recall), в скобках — среднее число FN. Считается по всем ВПО "
               "тестового пула (A ∪ B): доля пропусков не зависит от баланса классов, а порог фиксирован. "
               "Среднее по 3 seed. n (обуч.) — число файлов семейства в обучающей выборке. "
               "Таблица: fn_by_avclass.csv.", "",
               markdown_family(fam), "", "![](fn_by_avclass.png)", "",
               "### Пропуски в зависимости от того, сколько файлов семейства было в обучающей выборке", "",
               "Проверка гипотезы «модель пропускает семейства, которых не видела при обучении». "
               "Таблица: fn_by_train_count.csv.", "",
               markdown_seen(seen), "", "![](fn_by_train_count.png)", ""]
    md += ["## Деградация при переходе 50/50 → 5/95 (A − B)", "",
           _fmt(df, [("drop_pr_auc", "ΔPR-AUC", 4), ("drop_precision", "ΔPrecision", 4)]), ""]
    methods = sorted(set(",".join(df["memory_method"]).split(",")))
    md += ["## Вычислительная стоимость", "",
           "### Время и размер", "",
           _fmt(df, [("params", "Параметров", 0), ("model_size_kb", "Размер, КБ", 1),
                     ("epochs_run", "Эпох", 1), ("train_time_total_s", "Обучение, с", 1),
                     ("epoch_train_time_s", "Эпоха, с", 2),
                     ("A_infer_ms_per_object", "Инференс A, мс/объект", 4),
                     ("B_infer_ms_per_object", "Инференс B, мс/объект", 4)]), "",
           "### Оперативная память", "",
           "Замер — прирост пикового RSS процесса над уровнем после загрузки данных; каждое обучение и "
           "тестирование выполнялось в отдельном процессе, ОП инференса — первый («холодный») прогон "
           f"до прогрева. Способ замера: {', '.join(methods)} (VmHWM — пик RSS, отслеживаемый ядром Linux; "
           "polling — опрос RSS каждые 5 мс). Оценка — аналитический объём тензоров (float32): веса, "
           "градиенты и буферы Adam (16 байт на параметр), плотный входной батч и активации; без накладных "
           "расходов PyTorch и аллокатора.", "",
           _fmt(df, [("train_peak_rss_delta_mb", "ОП обуч. (замер), МБ", 1),
                     ("mem_estimate_train_mb", "ОП обуч. (оценка), МБ", 1),
                     ("infer_peak_rss_delta_mb", "ОП инференса (замер), МБ", 1),
                     ("mem_estimate_infer_mb", "ОП инференса (оценка), МБ", 1)]), ""]

    boot = C.OUT_DIR / "eval" / "bootstrap.json"
    if boot.exists():
        b = load_json(boot)
        md += ["## Bootstrap 95% ДИ для PR-AUC", "",
               "Ресэмплы общие для всех конфигураций; PR-AUC на ресэмпле усреднена по seed. "
               "Тестовая B — вариант 0.", ""]
        for s, res in b.items():
            md += [f"### Выборка {s} (лучшая: {res['best']})", "",
                   "| Конфигурация | PR-AUC | 95% ДИ | Отставание от лучшей | 95% ДИ отставания | Значимо хуже |",
                   "|---|---|---|---|---|---|"]
            for cfg, r in res["configs"].items():
                md.append(f"| {cfg} | {r['pr_auc']:.4f} | [{r['ci95'][0]:.4f}; {r['ci95'][1]:.4f}] | "
                          f"{r['diff_from_best']:.4f} | [{r['diff_ci95'][0]:.4f}; {r['diff_ci95'][1]:.4f}] | "
                          f"{'да' if r['best_significantly_better'] else 'нет'} |")
            md.append("")

    shap_sum = C.OUT_DIR / "shap" / "summary.json"
    if shap_sum.exists():
        s = load_json(shap_sum)
        singles = df[(df.config != "fusion") & ~df.config.isin(C.CONCAT_CONFIGS)]
        best_single = singles.loc[singles["B_pr_auc_mean"].idxmax(), "config"]
        md += ["## SHAP", "",
               f"- Лучшая одногрупповая конфигурация по PR-AUC на B: **{best_single}**",
               f"- Группа с наибольшим средним |SHAP| в fusion-модели: **{s['fusion_main_group']}**",
               f"- Совпадают: **{'да' if best_single == s['fusion_main_group'] else 'нет'}**",
               "- Таблицы: shap/top_features.csv, shap/group_contributions.csv; графики: shap/plots/", ""]

    md += ["## Графики", "", "![](loss_curves.png)", "", "![](tradeoff_time_vs_prauc.png)", ""]
    (REP_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Отчёт: %s", REP_DIR / "report.md")
