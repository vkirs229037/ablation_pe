"""Сводные таблицы и графики по плану эксперимента."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from . import config as C  # noqa: E402
from . import families  # noqa: E402
from .prepared import Prepared, load  # noqa: E402
from .utils import load_json  # noqa: E402

log = logging.getLogger("exp")
REP_DIR = C.OUT_DIR / "report"

COLORS = {
    "headers": "#2a78d6", "strings": "#eb6834", "bytes": "#1baf7a",
    "api": "#eda100", "fusion": "#4a3aa7", "concat": "#7a7974",
    C.BASELINE_NAME: "#111111",
}
MARKERS = {"headers": "o", "strings": "s", "bytes": "^", "api": "D",
           "fusion": "*", "concat": "P", C.BASELINE_NAME: "X"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
QUALITY = ["roc_auc", "pr_auc", "recall", "fpr", "precision", "recall_at_fpr"]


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
    if len(a) == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def available_models() -> list[str]:
    out = []
    for model in C.ALL_MODELS:
        ok = True
        for s in C.MODEL_SEEDS:
            tp = C.OUT_DIR / "train" / f"{model}_seed{s}.json"
            ep = C.OUT_DIR / "eval" / f"{model}_seed{s}.json"
            if not tp.exists() or not ep.exists():
                ok = False
                break
            tr, ev = load_json(tp), load_json(ep)
            # Отсекаем старые результаты EMBER 2018: у них другой набор полей.
            if "calibration_fpr" not in tr or "challenge" not in ev:
                ok = False
                break
        if ok:
            out.append(model)
        else:
            log.warning("Нет актуальных результатов для %s — модель исключена из отчёта", model)
    return out


def collect(data: Prepared, models: list[str]) -> pd.DataFrame:
    rows = []
    for model in models:
        tr = [load_json(C.OUT_DIR / "train" / f"{model}_seed{s}.json") for s in C.MODEL_SEEDS]
        ev = [load_json(C.OUT_DIR / "eval" / f"{model}_seed{s}.json") for s in C.MODEL_SEEDS]
        row = {"model": model}

        def put(name, vals):
            row[f"{name}_mean"], row[f"{name}_std"] = _ms(vals)

        for set_name, prefix in (("A", "A"), ("B", "B"), ("challenge", "C")):
            for m in QUALITY + ["pr_auc_baseline"]:
                if set_name == "A":
                    vals = [e["A"][m] for e in ev]
                elif set_name == "challenge":
                    vals = [e["challenge"][m] for e in ev]
                else:
                    vals = [b[m] for e in ev for b in e["B"]]
                put(f"{prefix}_{m}", vals)

        put("B_infer_ms_per_object", [b["infer_time_per_object_ms"] for e in ev for b in e["B"]])
        put("A_infer_ms_per_object", [e["A"]["infer_time_per_object_ms"] for e in ev])
        put("C_infer_ms_per_object", [e["challenge"]["infer_time_per_object_ms"] for e in ev])
        put("A_infer_time_total_s", [e["A"]["infer_time_total_s"] for e in ev])
        put("C_infer_time_total_s", [e["challenge"]["infer_time_total_s"] for e in ev])
        put("B_infer_time_total_s", [b["infer_time_total_s"] for e in ev for b in e["B"]])
        put("infer_peak_ram_mb", [e["infer_peak_ram_mb"] for e in ev])
        put("infer_peak_vram_mb", [e["infer_peak_vram_mb"] for e in ev])
        put("train_time_total_s", [t["train_time_total_s"] for t in tr])
        put("epoch_time_mean_s", [t.get("epoch_time_mean_s", np.nan) for t in tr])
        put("train_peak_ram_mb", [t["train_peak_ram_mb"] for t in tr])
        put("train_peak_vram_mb", [t["train_peak_vram_mb"] for t in tr])
        put("model_size_kb", [t["model_size_bytes"] / 1024 for t in tr])
        put("params", [t.get("params", {}).get("total", np.nan) for t in tr])
        put("threshold", [t["threshold"] for t in tr])
        put("calibration_fpr", [t["calibration_fpr"] for t in tr])
        put("calibration_recall", [t["calibration_recall"] for t in tr])
        for m in ("pr_auc", "recall", "fpr", "precision"):
            put(f"A_minus_B_{m}", [e["A"][m] - np.mean([b[m] for b in e["B"]]) for e in ev])
        row["device"] = ",".join(sorted({t.get("device", "?") for t in tr}))
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(df: pd.DataFrame, cols: list[tuple[str, str, int]]) -> str:
    head = "| Модель | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for col in cols:
            c, _, d = col[:3]
            scale = col[3] if len(col) > 3 else 1.0
            m, s = r.get(c + "_mean"), r.get(c + "_std")
            if pd.isna(m) or pd.isna(s):
                cells.append("—")
            else:
                cells.append(f"{m * scale:.{d}f} ± {s * scale:.{d}f}")
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _quality_table(df: pd.DataFrame, prefix: str) -> str:
    cols = [(f"{prefix}_roc_auc", "ROC-AUC", 4), (f"{prefix}_pr_auc", "PR-AUC", 4),
            (f"{prefix}_recall", "Recall", 4), (f"{prefix}_fpr", "FPR, %", 2, 100.0),
            (f"{prefix}_precision", "Precision", 4),
            (f"{prefix}_recall_at_fpr", "Recall@FPR≤1%", 4)]
    return _fmt(df, cols)


def plot_losses(models: list[str]) -> None:
    for cfg in C.CONFIGS:
        if cfg not in models:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        palette = ["#2a78d6", "#eb6834", "#1baf7a"]
        for i, s in enumerate(C.MODEL_SEEDS):
            h = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{s}.json")["history"]
            ep = np.arange(1, len(h["train_loss"]) + 1)
            col = palette[i % len(palette)]
            ax.plot(ep, h["train_loss"], color=col, lw=1.8, label=f"seed {s} train")
            ax.plot(ep, h["val_loss"], color=col, lw=1.8, ls="--", label=f"seed {s} val")
        ax.set_title(cfg, color=INK)
        ax.set_xlabel("эпоха", color=INK_MUTED)
        ax.set_ylabel("BCE loss", color=INK_MUTED)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(REP_DIR / f"loss_{cfg}.png", dpi=150)
        plt.close(fig)


def _mean_prob(model: str, seed: int, path: str) -> np.ndarray:
    return np.load(C.OUT_DIR / "eval" / f"{path}_{model}_seed{seed}.npy")


def plot_pr_curves(data: Prepared, models: list[str]) -> None:
    sets = [
        ("A (50/50)", data.test_a_idx, "prob_test", data.y["test"]),
        ("B (5/95, вариант 0)", data.test_b_idx[0], "prob_test", data.y["test"]),
        ("challenge (5/95)", np.arange(len(data.y["challenge"])), "prob_challenge", data.y["challenge"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), squeeze=False)
    for ax, (title, idx, path, y_all) in zip(axes.ravel(), sets):
        y = y_all[idx]
        for model in models:
            probs = [_mean_prob(model, s, path) for s in C.MODEL_SEEDS]
            p = np.mean([pr[idx] for pr in probs], axis=0)
            precision, recall, _ = precision_recall_curve(y, p)
            ax.plot(recall, precision, color=COLORS[model], lw=1.6, label=model)
        ax.axhline(y.mean(), color=INK_MUTED, lw=1, ls="--", label=f"baseline {y.mean():.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("полнота (recall)", color=INK_MUTED)
        ax.set_ylabel("precision", color=INK_MUTED)
        ax.set_title(title, color=INK)
        _style(ax)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("PR-кривые (среднее по 3 seed; для B — вариант 0)", color=INK)
    fig.tight_layout()
    fig.savefig(REP_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)


def plot_tradeoff(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for _, r in df.iterrows():
        model = r["model"]
        ax.errorbar(r["B_infer_ms_per_object_mean"], r["B_recall_mean"],
                    xerr=r["B_infer_ms_per_object_std"], yerr=r["B_recall_std"],
                    fmt=MARKERS[model], color=COLORS[model], ms=9, elinewidth=1.1,
                    capsize=3, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(model, (r["B_infer_ms_per_object_mean"], r["B_recall_mean"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("время инференса на объект, мс (лог. шкала)", color=INK_MUTED)
    ax.set_ylabel("полнота (recall) на B", color=INK_MUTED)
    ax.set_title("Компромисс «время инференса — полнота»", color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(REP_DIR / "tradeoff_time_vs_recall.png", dpi=150)
    plt.close(fig)


def _family_table(fam: pd.DataFrame, models: list[str]) -> str:
    n = fam.drop_duplicates("family").set_index("family")["n_malware"]
    piv = fam.pivot(index="family", columns="model", values="miss_rate_mean")
    cols = [m for m in models if m in piv.columns]
    lines = ["| Семейство | n | " + " | ".join(cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for f in piv.index:
        vals = []
        for m in cols:
            v = piv.at[f, m]
            vals.append("—" if pd.isna(v) else f"{v:.1%}")
        lines.append(f"| {f} | {int(n[f])} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _shap_section() -> list[str]:
    top = C.OUT_DIR / "shap" / "top_features.csv"
    groups = C.OUT_DIR / "shap" / "group_contributions.csv"
    summary = C.OUT_DIR / "shap" / "summary.json"
    if not top.exists() or not groups.exists() or not summary.exists():
        return []
    s = load_json(summary)
    if "best_other_config" not in s or "check_additivity" not in s:
        log.warning("SHAP-файлы старого формата — раздел SHAP пропущен")
        return []
    md = ["## SHAP", "",
          f"- Лучшая (кроме fusion) конфигурация: **{s['best_other_config']}** "
          f"({s['best_other_metric']}).",
          f"- Объяснение на challenge, seed {s['model_seed']}, фон {s['background_size']} "
          f"объектов; аддитивность SHAP проверялась: **{'да' if s['check_additivity'] else 'нет'}**.",
          f"- До {s['max_per_category']} объектов каждой категории; топ-{s['top_n']} признаков.",
          ""]
    t = pd.read_csv(top)
    for cfg in ["fusion", s["best_other_config"]]:
        for cat in ("TP", "FP"):
            d = t[(t.config == cfg) & (t.category == cat)].sort_values("rank")
            if d.empty:
                continue
            md += [f"### {cfg}, {cat} (n = {int(d.n_objects.iloc[0])})", "",
                   "| Ранг | Признак | mean abs SHAP | mean SHAP |", "|---|---|---|---|"]
            for _, r in d.iterrows():
                md.append(f"| {int(r['rank'])} | {r['feature']} | {r['mean_abs_shap']:.4f} | "
                          f"{r['mean_shap']:+.4f} |")
            md.append("")
    g = pd.read_csv(groups)
    piv = g.pivot(index="category", columns="group", values="share")
    md += ["### fusion: доли групп по категориям", "",
           "| Категория | " + " | ".join(C.GROUP_ORDER) + " |",
           "|---|" + "---|" * len(C.GROUP_ORDER)]
    for cat in ["TP", "TN", "FP", "FN"]:
        if cat in piv.index:
            md.append(f"| {cat} | " + " | ".join(f"{piv.at[cat, c]:.3f}" for c in C.GROUP_ORDER) + " |")
    md += ["", "![](../shap/plots/beeswarm_fusion.png)", ""]
    return md


def make_report() -> None:
    REP_DIR.mkdir(parents=True, exist_ok=True)
    data = load()
    models = available_models()
    if not models:
        raise RuntimeError("Нет результатов обучения/оценки — сначала выполните train и evaluate")
    df = collect(data, models)
    df.to_csv(REP_DIR / "summary.csv", index=False)

    plot_losses(models)
    plot_pr_curves(data, models)
    plot_tradeoff(df)

    fam = families.compute(data, models)
    fam.to_csv(REP_DIR / "families.csv", index=False)

    env_path = C.OUT_DIR / "environment.json"
    env = load_json(env_path) if env_path.exists() else {}
    md = ["# Результаты эксперимента", ""]
    if env:
        md += ["## Среда", "",
               f"- CPU: {env.get('cpu')} ({env.get('cpu_physical_cores')} физ. / "
               f"{env.get('cpu_logical_cores')} лог. ядер), ОП {env.get('ram_total_gb')} ГБ",
               f"- ОС: {env.get('os')}; Python {env.get('python')}; потоков PyTorch: "
               f"{env.get('torch_threads')}; CUDA: {env.get('cuda_available')}",
               f"- GPU: {env.get('gpu', 'нет')} ({env.get('gpu_memory_gb', '—')} ГБ)",
               "- Версии: " + ", ".join(f"{k} {v}" for k, v in env.get("versions", {}).items()), ""]
    md += ["## Данные", ""]
    for k, v in data.info.items():
        if isinstance(v, (str, int, float)):
            md.append(f"- {k}: {v}")
    md += ["", f"- Размерность итогового вектора: {data.layout.dim}; "
           f"по группам: { {g: b - a for g, (a, b) in data.layout.group_slices.items()} }", ""]

    for title, prefix in (("A (50/50)", "A"), ("B (5/95, 10 вариантов)", "B"),
                          ("challenge (5/95)", "C")):
        md += [f"## Качество: {title}", "", _quality_table(df, prefix), "",
               f"PR-AUC baseline (доля ВПО): {df[f'{prefix}_pr_auc_baseline_mean'].iloc[0]:.4f}.", ""]
    md += ["Recall@FPR≤1% — полнота при пороге, подобранном по самому тестовому набору "
           "при FPR≤1% (диагностическая характеристика для сравнения моделей при одинаковом FPR).", ""]

    md += ["## Порог", "",
           "Порог выбран на неделях 47-52 (50/50): максимальная полнота при FPR ≤ 1%.", "",
           _fmt(df, [("threshold", "Порог", 4),
                     ("calibration_fpr", "FPR калибровки, %", 2, 100.0),
                     ("calibration_recall", "Recall калибровки", 4)]), ""]

    md += ["## Изменение при переходе A → B", "",
           "Δ = A − B (отрицательное значение — ухудшение на B); "
           "для B использованы все 10 вариантов.", "",
           _fmt(df, [("A_pr_auc", "PR-AUC A", 4), ("B_pr_auc", "PR-AUC B", 4),
                     ("A_minus_B_pr_auc", "Δ PR-AUC", 4),
                     ("A_recall", "Recall A", 4), ("B_recall", "Recall B", 4),
                     ("A_minus_B_recall", "Δ Recall", 4),
                     ("A_fpr", "FPR A, %", 2, 100.0),
                     ("B_fpr", "FPR B, %", 2, 100.0),
                     ("A_minus_B_fpr", "Δ FPR, п.п.", 2, 100.0)]), ""]
    ci_path = C.OUT_DIR / "eval" / "recall_ci.json"
    if ci_path.exists():
        ci_doc = load_json(ci_path)
        ci = ci_doc["models"]
        ci_models = [m for m in models if m in ci]
        md += ["### Полнота с bootstrap 95% ДИ", "",
               "| Модель | A | 95% ДИ | B | 95% ДИ | challenge | 95% ДИ |",
               "|---|---|---|---|---|---|---|"]
        for model in ci_models:
            r = ci[model]
            md.append(
                f"| {model} | {r['A']['recall']:.4f} | "
                f"[{r['A']['ci95'][0]:.4f}; {r['A']['ci95'][1]:.4f}] | "
                f"{r['B']['recall']:.4f} | "
                f"[{r['B']['ci95'][0]:.4f}; {r['B']['ci95'][1]:.4f}] | "
                f"{r['challenge']['recall']:.4f} | "
                f"[{r['challenge']['ci95'][0]:.4f}; {r['challenge']['ci95'][1]:.4f}] |")
        md += ["", "### Разности полноты с bootstrap 95% ДИ", "",
               "| Модель | A − B | 95% ДИ | B − challenge | 95% ДИ |",
               "|---|---|---|---|---|"]
        for model in ci_models:
            r = ci[model]
            md.append(
                f"| {model} | {r['A_minus_B']['diff']:+.4f} | "
                f"[{r['A_minus_B']['ci95'][0]:+.4f}; {r['A_minus_B']['ci95'][1]:+.4f}] | "
                f"{r['B_minus_challenge']['diff']:+.4f} | "
                f"[{r['B_minus_challenge']['ci95'][0]:+.4f}; {r['B_minus_challenge']['ci95'][1]:+.4f}] |")
        md += ["", f"Bootstrap: {ci_doc['rounds']} ресэмплов; {ci_doc['method']}.", ""]

    md += ["## Вычислительная стоимость", "",
           "Пиковая RAM — пиковый RSS процесса (VmHWM), VRAM — пиковая память CUDA, "
           "выделенная PyTorch. LightGBM baseline использует официальные параметры "
           "EMBER 2024 (по умолчанию device_type=cpu; см. LGBM_DEVICE).", "",
           "### Время и размер", "",
           _fmt(df, [("params", "Параметров", 0), ("model_size_kb", "Размер, КБ", 1),
                     ("train_time_total_s", "Обучение, с", 1),
                     ("epoch_time_mean_s", "Эпоха, с", 2)]), "",
           "### Время инференса", "",
           "| Модель | A, с | A, мс/об. | B, с | B, мс/об. | challenge, с | challenge, мс/об. |",
           "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(
            f"| {r['model']} | {r['A_infer_time_total_s_mean']:.2f} | "
            f"{r['A_infer_ms_per_object_mean']:.4f} | {r['B_infer_time_total_s_mean']:.2f} | "
            f"{r['B_infer_ms_per_object_mean']:.4f} | {r['C_infer_time_total_s_mean']:.2f} | "
            f"{r['C_infer_ms_per_object_mean']:.4f} |")
    md += ["", "### Пиковая память", "",
           _fmt(df, [("train_peak_ram_mb", "RAM обуч., МБ", 1),
                     ("train_peak_vram_mb", "VRAM обуч., МБ", 1),
                     ("infer_peak_ram_mb", "RAM инференса, МБ", 1),
                     ("infer_peak_vram_mb", "VRAM инференса, МБ", 1)]), "",
           "### Устройство", "",
           "| Модель | Устройство |", "|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r['model']} | {r.get('device', '?')} |")
    md.append("")

    if "fusion" in models:
        md += ["## Параметры fusion по подсетям", ""]
        tr0 = load_json(C.OUT_DIR / "train" / "fusion_seed0.json")
        sub = {k: v for k, v in tr0["params"].items() if k.startswith("subnet_")}
        md += ["| Подсеть | Параметров |", "|---|---|"]
        for k, v in sub.items():
            md.append(f"| {k} | {v} |")
        md += [f"| классификатор | {tr0['params']['classifier']} |",
               f"| всего | {tr0['params']['total']} |", ""]

    md += ["## Графики", "", "![](tradeoff_time_vs_recall.png)", "",
           "![](pr_curves.png)", ""]
    for cfg in C.CONFIGS:
        if cfg in models:
            md.append(f"![](loss_{cfg}.png)")
    md.append("")

    md += ["## Пропуски по семействам (challenge)", "",
           "Семейство с family_confidence < 0.5 отнесено к «семейству не указано». "
           "Доля пропущенных файлов (1 − recall) по всем ВПО challenge, среднее по 3 seed.", "",
           _family_table(fam, models), ""]

    md += _shap_section()
    md += ["## Ограничения", "",
           "- Хеширование imports/exports и секций даёт коллизии; интерпретация SHAP "
           "на уровне отдельных API-функций и секций приближённая.",
           "- Доля ВПО 5% — условная модель реальности; в реальности она обычно ниже 1%. "
           "Порог выбран по FPR, поэтому recall и FPR переносятся на другой баланс, "
           "но precision в реальности будет ниже.",
           "- Значение FPR ≤ 1% выбрано по практике антивирусной индустрии и является "
           "параметром эксперимента.",
           "- Все замеры вычислительной стоимости сделаны на одном стенде и сравнимы "
           "только между собой.", ""]
    (REP_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    log.info("Отчёт: %s", REP_DIR / "report.md")
