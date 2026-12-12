"""SHAP DeepExplainer на тестовой выборке B (раздел «Объяснение решения модели»)."""
import logging
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Имена признаков (особенно экспортов вроде "??_C@_0...$..." или "$LN12") содержат "$",
# и matplotlib пытается разобрать их как LaTeX-формулы -> ParseException. Поэтому графики
# SHAP рисуются с отключённым mathtext. Отключение локальное (rc_context), а не глобальное:
# глобальное ломает подписи логарифмических осей на других графиках.
NO_MATH = {"text.parse_math": False}
# shap.summary_plot сам вызывает tight_layout и предупреждает о длинных подписях;
# на результат это не влияет — картинка сохраняется с bbox_inches="tight"
warnings.filterwarnings("ignore", message="Tight layout not applied")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402

from . import config as C  # noqa: E402
from .evaluate import load_model  # noqa: E402
from .prepared import Prepared  # noqa: E402
from .utils import load_json, save_json  # noqa: E402

log = logging.getLogger("exp")
CATS = ["TP", "TN", "FP", "FN"]
SHAP_DIR = C.OUT_DIR / "shap"


def _background_rows(y_train: np.ndarray) -> np.ndarray:
    """Фон: SHAP_BACKGROUND объектов обучающей выборки, поровну из каждого класса; общий для всех конфигураций."""
    rng = np.random.default_rng(C.DATA_SEED + 11)
    half = C.SHAP_BACKGROUND // 2
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y_train == c), half, replace=False) for c in (0, 1)]))


def _select_objects(y, pred, rng) -> tuple[np.ndarray, np.ndarray]:
    """TP и TN — случайные SHAP_TP_TN; FP и FN — все, но не более SHAP_FP_FN_MAX."""
    masks = {"TP": (y == 1) & (pred == 1), "TN": (y == 0) & (pred == 0),
             "FP": (y == 0) & (pred == 1), "FN": (y == 1) & (pred == 0)}
    rows, cats = [], []
    for cat in CATS:
        idx = np.flatnonzero(masks[cat])
        k = min(len(idx), C.SHAP_TP_TN if cat in ("TP", "TN") else C.SHAP_FP_FN_MAX)
        if k:
            rows.append(rng.choice(idx, k, replace=False))
            cats += [cat] * k
    return np.concatenate(rows), np.array(cats)


def _shap_values(model, bg: torch.Tensor, X: torch.Tensor) -> tuple[np.ndarray, float]:
    explainer = shap.DeepExplainer(model, bg)
    parts = []
    for i in range(0, len(X), C.SHAP_CHUNK):
        v = explainer.shap_values(X[i:i + C.SHAP_CHUNK], check_additivity=False)
        v = np.asarray(v[0] if isinstance(v, list) else v)
        parts.append(v.reshape(v.shape[0], -1))
    base = float(np.ravel(explainer.expected_value)[0])
    return np.concatenate(parts).astype(np.float32), base


def _aggregate(values: np.ndarray, keys: list[str]) -> tuple[np.ndarray, list[str]]:
    """Сумма SHAP-значений по столбцам с одинаковым ключом (исходный признак или группа)."""
    uniq = list(dict.fromkeys(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    M = sp.csr_matrix((np.ones(len(keys)), (np.arange(len(keys)), [pos[k] for k in keys])),
                      shape=(len(keys), len(uniq)))
    return np.asarray(values @ M), uniq


def _top_table(values, names, cats, cfg, level) -> list[dict]:
    rows = []
    for cat in CATS + ["ALL"]:
        m = cats == cat if cat != "ALL" else np.ones(len(cats), bool)
        if not m.any():
            continue
        mean_abs = np.abs(values[m]).mean(0)
        mean = values[m].mean(0)
        for rank, j in enumerate(np.argsort(-mean_abs)[: C.TOP_N], 1):
            rows.append({"config": cfg, "level": level, "category": cat, "n_objects": int(m.sum()),
                         "rank": rank, "feature": names[j],
                         "mean_abs_shap": float(mean_abs[j]), "mean_shap": float(mean[j])})
    return rows


def _group_shares(group_vals, groups, cats, cfg) -> list[dict]:
    rows = []
    subsets = {c: cats == c for c in CATS}
    subsets["верные (TP+TN)"] = np.isin(cats, ["TP", "TN"])
    subsets["ошибочные (FP+FN)"] = np.isin(cats, ["FP", "FN"])
    for name, m in subsets.items():
        if not m.any():
            continue
        mean_abs = np.abs(group_vals[m]).mean(0)
        share = mean_abs / mean_abs.sum() if mean_abs.sum() else mean_abs
        for g, a, s in zip(groups, mean_abs, share):
            rows.append({"config": cfg, "subset": name, "n_objects": int(m.sum()),
                         "group": g, "mean_abs_shap": float(a), "share": float(s)})
    return rows


def explain_all(data: Prepared) -> None:
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    (SHAP_DIR / "plots").mkdir(exist_ok=True)
    b = data.builder
    bg_rows = _background_rows(data.y["train"])
    idx_b = data.test_b_idx[C.SHAP_TEST_B_VARIANT]
    y_b = data.y["test"][idx_b]
    seed = C.SHAP_MODEL_SEED
    top_rows, group_rows, mean_rows = [], [], []

    for cfg in C.CONFIGS:
        if cfg in C.CONCAT_CONFIGS:  # базовая модель для сравнения, SHAP для неё не нужен
            continue
        log.info("SHAP: %s", cfg)
        start, end, _ = data.config_columns(cfg)
        model = load_model(data, cfg, seed)
        thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{seed}.json")["threshold"]
        prob = np.load(C.OUT_DIR / "eval" / f"prob_{cfg}_seed{seed}.npy")[idx_b]
        pred = (prob >= thr).astype(int)

        rng = np.random.default_rng(C.DATA_SEED + 21)
        rows, cats = _select_objects(y_b, pred, rng)
        X_cfg = data.matrix("test", cfg)[idx_b[rows]].toarray()
        bg = torch.from_numpy(data.matrix("train", cfg)[bg_rows].toarray())
        values, base = _shap_values(model, bg, torch.from_numpy(X_cfg))
        log.info("  объяснено объектов: %s", {c: int((cats == c).sum()) for c in CATS})

        col_names = [b.column_label(j) for j in range(start, end)]
        origins = b.origins[start:end]
        col_groups = [g for g in C.GROUP_ORDER for _ in range(*b.group_slices[g]) if g in C.CONFIGS[cfg]]
        np.savez_compressed(SHAP_DIR / f"values_{cfg}.npz", values=values, base=base, rows_in_test_b=rows,
                            categories=cats, prob=prob[rows], columns=np.array(col_names, dtype=object))

        orig_vals, orig_names = _aggregate(values, origins)
        group_vals, group_names = _aggregate(values, col_groups)
        top_rows += _top_table(orig_vals, orig_names, cats, cfg, "исходный признак")
        top_rows += _top_table(values, col_names, cats, cfg, "столбец")
        group_rows += _group_shares(group_vals, group_names, cats, cfg)

        # summary plot по столбцам (цвет — значение признака)
        try:
            with plt.rc_context(NO_MATH):
                plt.figure()
                shap.summary_plot(values, X_cfg, feature_names=col_names, max_display=C.TOP_N, show=False)
                plt.title(f"SHAP summary: {cfg}")
                plt.savefig(SHAP_DIR / "plots" / f"summary_{cfg}.png", dpi=150, bbox_inches="tight")
        except Exception as e:  # noqa: BLE001 — сбой графика не должен терять уже посчитанные таблицы
            log.warning("  summary plot для %s не построен: %r", cfg, e)
        finally:
            plt.close("all")

        # waterfall для характерных ошибок: самые уверенные FP и FN
        p_rows = prob[rows]
        for cat, order in [("FP", -1), ("FN", 1)]:
            idx = np.flatnonzero(cats == cat)
            idx = idx[np.argsort(order * p_rows[idx])][: C.WATERFALL_PER_TYPE]
            for k, i in enumerate(idx):
                try:
                    with plt.rc_context(NO_MATH):
                        _plot_waterfall(values[i], base, col_names,
                                        f"{cfg}: {cat}, p(ВПО) = {p_rows[i]:.3f}",
                                        SHAP_DIR / "plots" / f"waterfall_{cfg}_{cat}_{k + 1}.png")
                except Exception as e:  # noqa: BLE001
                    log.warning("  waterfall %s %s #%d не построен: %r", cfg, cat, k + 1, e)
                finally:
                    plt.close("all")

        # усреднённые waterfall и decision plot по категориям TP/TN/FP/FN
        mean_rows += category_plots(cfg, values, base, cats, col_names, origins, col_groups, thr)

    pd.DataFrame(mean_rows).to_csv(SHAP_DIR / "mean_contributions.csv", index=False)
    top_df = pd.DataFrame(top_rows)
    groups_df = pd.DataFrame(group_rows)
    top_df.to_csv(SHAP_DIR / "top_features.csv", index=False)
    groups_df.to_csv(SHAP_DIR / "group_contributions.csv", index=False)
    _plot_groups(groups_df)

    fusion_top = (groups_df[(groups_df.config == "fusion") & (groups_df.subset.isin(CATS))]
                  .groupby("group").mean_abs_shap.mean().idxmax())
    save_json({"fusion_main_group": fusion_top, "model_seed": seed, "test_b_variant": C.SHAP_TEST_B_VARIANT,
               "background_size": len(bg_rows)}, SHAP_DIR / "summary.json")


POS_C, NEG_C = "#e34948", "#2a78d6"  # вклад к ВПО / к легитимному
THR_C = "#eb6834"                     # линия порога


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return float(np.log(p / (1 - p)))


def _draw_waterfall(ax, vals, base: float, names: list[str], title: str, max_display: int = 15,
                    thr_logit: float | None = None, out_label: str = "выход модели",
                    unit: str = "признаков") -> None:
    """Waterfall на заданных осях: путь от базового значения логита к выходу модели.

    Рисуется вручную (а не через shap.plots.waterfall), чтобы не зависеть от
    внутренностей shap.Explanation, которые меняются от версии к версии.
    """
    from .report import INK, INK_MUTED, _style

    vals = np.asarray(vals, dtype=np.float64).ravel()
    order = np.argsort(-np.abs(vals))
    top = order[: max_display - 1]
    rest = order[max_display - 1:]
    items = [(_short(names[j]), vals[j]) for j in top]
    if len(rest):
        items.append((f"остальные {len(rest)} {unit}", float(vals[rest].sum())))
    items = items[::-1]  # самый крупный вклад — сверху

    # накопление снизу вверх: нижний столбец начинается от базового значения
    cum = base + np.concatenate([[0.0], np.cumsum([v for _, v in items])])
    marks = list(cum) + ([thr_logit] if thr_logit is not None else [])
    lo, hi = min(marks), max(marks)
    span = (hi - lo) or 1.0
    pad = 0.01 * span
    ax.set_xlim(lo - 0.05 * span, hi + 0.14 * span)  # место справа под подписи значений
    running = base
    for y, (name, v) in enumerate(items):
        ax.barh(y, v, left=running, color=POS_C if v > 0 else NEG_C, height=0.7, edgecolor="white", linewidth=1)
        ax.text(max(running, running + v) + pad, y, f"{v:+.3f}", va="center", fontsize=8, color=INK_MUTED)
        running += v
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, _ in items], fontsize=8, color=INK)
    out = base + vals.sum()
    ax.axvline(base, color=INK_MUTED, lw=1, ls="--")
    ax.axvline(out, color=INK, lw=1)
    xlabel = f"логит: базовое значение {base:.3f} (пунктир) → {out_label} {out:.3f} (сплошная)"
    if thr_logit is not None:
        ax.axvline(thr_logit, color=THR_C, lw=1.2, ls=":")
        xlabel += f"\nпорог {thr_logit:.3f} (точки)"
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10)
    _style(ax)
    ax.grid(axis="y", visible=False)


def _plot_waterfall(vals: np.ndarray, base: float, names: list[str], title: str, path, max_display: int = 15) -> None:
    """Waterfall одного объекта, сохраняется в отдельный файл."""
    n_items = min(len(np.ravel(vals)), max_display)
    fig, ax = plt.subplots(figsize=(9, 0.42 * n_items + 1.6))
    _draw_waterfall(ax, vals, base, names, f"{title}\nкрасный — к ВПО, синий — к легитимному", max_display)
    fig.savefig(path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------- графики по категориям TP/TN/FP/FN
def _plot_mean_waterfalls(cfg, values, base, cats, names, thr_logit, level, path, max_display=13) -> list[dict]:
    """Усреднённый waterfall для каждой категории (2 × 2 панели).

    SHAP-значения аддитивны: выход_i = base + Σ_j φ_ij, поэтому средний логит категории
    = base + Σ_j mean_i(φ_ij). Waterfall средних вкладов — точное разложение среднего
    выхода категории. Средний вклад со знаком может быть ≈ 0 у признака, который у части
    объектов тянет вверх, а у части вниз, — поэтому читать вместе со средним |SHAP|.
    Возвращает строки таблицы средних вкладов.
    """
    present = [c for c in CATS if (cats == c).any()]
    n_items = min(values.shape[1], max_display)
    fig, axes = plt.subplots(2, 2, figsize=(15, 2 * (0.38 * n_items + 1.9)), squeeze=False)
    rows = []
    for ax, cat in zip(axes.ravel(), CATS):
        m = cats == cat
        if not m.any():
            ax.set_axis_off()
            ax.set_title(f"{cat}: нет объектов", fontsize=10)
            continue
        mean_vals = values[m].mean(axis=0)
        mean_abs = np.abs(values[m]).mean(axis=0)
        _draw_waterfall(ax, mean_vals, base, names, f"{cat} (n = {int(m.sum())})", max_display,
                        thr_logit=thr_logit, out_label="средний выход", unit=_unit(level))
        for j, name in enumerate(names):
            rows.append({"config": cfg, "level": level, "category": cat, "n_objects": int(m.sum()),
                         "feature": name, "mean_shap": float(mean_vals[j]), "mean_abs_shap": float(mean_abs[j])})
    # общая шкала логита во всех панелях — чтобы категории можно было сравнивать на глаз
    used = [ax for ax in axes.ravel() if ax.axison]
    if used:
        lo = min(ax.get_xlim()[0] for ax in used)
        hi = max(ax.get_xlim()[1] for ax in used)
        for ax in used:
            ax.set_xlim(lo, hi)
    fig.suptitle(f"{cfg}: усреднённый waterfall по категориям ({level}); "
                 f"красный — к ВПО, синий — к легитимному", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if len(present) < len(CATS):
        log.info("  %s: категорий без объектов: %s", cfg, [c for c in CATS if c not in present])
    return rows


def _plot_decision(cfg, values, base, cats, names, thr_logit, level, path, top_k=15) -> None:
    """Decision plot для каждой категории (2 × 2 панели, общие оси).

    Каждый объект — линия: снизу базовое значение логита, затем вклад «остальных»
    признаков и top_k важнейших (по среднему |SHAP| на всех объясняемых объектах,
    порядок одинаков во всех панелях — пути категорий сравнимы), сверху — выход модели.
    Цвет линии — итоговая вероятность ВПО; шкала центрирована на пороге: синий — решение
    «легитимный», красный — «ВПО», серый — у порога.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from .report import INK, INK_MUTED, _style

    k = min(top_k, values.shape[1])
    order = np.argsort(-np.abs(values).mean(axis=0))
    top = order[:k][::-1]                     # снизу вверх: от менее важного к самому важному
    rest = order[k:]
    labels = ([f"остальные {len(rest)} {_unit(level)}"] if len(rest) else []) + [_short(names[j]) for j in top]
    steps = np.column_stack(([values[:, rest].sum(axis=1)] if len(rest) else []) + [values[:, j] for j in top])
    paths = base + np.concatenate([np.zeros((len(values), 1)), np.cumsum(steps, axis=1)], axis=1)
    ys = np.arange(paths.shape[1]) - 0.5      # точка после i-го шага — на границе строк

    cmap = LinearSegmentedColormap.from_list("prob", [NEG_C, "#c9c7c0", POS_C])
    thr_p = float(np.clip(1 / (1 + np.exp(-thr_logit)), 0.01, 0.99))
    norm = TwoSlopeNorm(vmin=0.0, vcenter=thr_p, vmax=1.0)
    out_prob = 1 / (1 + np.exp(-paths[:, -1]))
    lo, hi = min(paths.min(), thr_logit), max(paths.max(), thr_logit)
    span = (hi - lo) or 1.0

    fig, axes = plt.subplots(2, 2, figsize=(15, 2 * (0.36 * len(labels) + 1.4)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, cat in zip(axes.ravel(), CATS):
        m = np.flatnonzero(cats == cat)
        ax.set_title(f"{cat} (n = {len(m)})", color=INK, fontsize=10)
        for i in m[np.argsort(np.abs(paths[m, -1] - base))]:  # самые «уверенные» рисуются поверх
            ax.plot(paths[i], ys, color=cmap(norm(out_prob[i])), lw=0.8, alpha=0.45)
        ax.axvline(base, color=INK_MUTED, lw=1, ls="--")
        ax.axvline(thr_logit, color=THR_C, lw=1.2, ls=":")
        ax.set_xlim(lo - 0.04 * span, hi + 0.04 * span)
        ax.set_ylim(-0.5, len(labels) - 0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8, color=INK)
        _style(ax)
        if not len(m):
            ax.text(0.5, 0.5, "нет объектов", transform=ax.transAxes, ha="center", color=INK_MUTED)
    fig.supxlabel("логит (накопленный вклад признаков снизу вверх); пунктир — базовое значение, "
                  f"точки — порог {thr_logit:.3f}", color=INK_MUTED, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.5, pad=0.01)
    cb.set_label(f"итоговая p(ВПО); серый — у порога ({thr_p:.3f})", color=INK_MUTED)
    fig.suptitle(f"{cfg}: decision plot по категориям (уровень: {level}; top-{k} по среднему |SHAP|)",
                 fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _unit(level: str) -> str:
    return {"столбец": "столбцов", "группа": "групп"}.get(level, "признаков")


def _short(name: str, n: int = 60) -> str:
    """Длинные подписи (хеш-столбцы с коллизиями) обрезаются, чтобы не съедать ширину графика."""
    return name if len(name) <= n else name[: n - 1] + "…"


def category_plots(cfg, values, base, cats, col_names, origins, col_groups, thr) -> list[dict]:
    """Усреднённые waterfall и decision plot по категориям TP/TN/FP/FN на трёх уровнях.

    Уровни: исходный признак (хеш-столбцы imports сведены в один «imports» и т.п.),
    столбец (как в summary plot: отдельные флаги, свойства секций, хеш-корзины)
    и группа (только для fusion; decision plot по 4 группам не строится — он неинформативен).
    """
    thr_logit = _logit(thr)
    orig_vals, orig_names = _aggregate(values, origins)
    group_vals, group_names = _aggregate(values, col_groups)
    levels = [("исходный признак", "features", orig_vals, orig_names),
              ("столбец", "columns", values, list(col_names))]
    if len(group_names) > 1:
        levels.append(("группа", "groups", group_vals, group_names))
    rows = []
    for level, suffix, vals, names in levels:
        try:
            with plt.rc_context(NO_MATH):
                rows += _plot_mean_waterfalls(cfg, vals, base, cats, names, thr_logit, level,
                                              SHAP_DIR / "plots" / f"mean_waterfall_{cfg}_{suffix}.png")
        except Exception as e:  # noqa: BLE001
            log.warning("  усреднённый waterfall %s (%s) не построен: %r", cfg, level, e)
        finally:
            plt.close("all")
        if suffix == "groups":
            continue
        try:
            with plt.rc_context(NO_MATH):
                _plot_decision(cfg, vals, base, cats, names, thr_logit, level,
                               SHAP_DIR / "plots" / f"decision_{cfg}_{suffix}.png")
        except Exception as e:  # noqa: BLE001
            log.warning("  decision plot %s (%s) не построен: %r", cfg, level, e)
        finally:
            plt.close("all")
    return rows


def category_plots_from_saved(data: Prepared) -> None:
    """Те же графики по уже посчитанным SHAP-значениям (values_<конфигурация>.npz), без пересчёта."""
    (SHAP_DIR / "plots").mkdir(parents=True, exist_ok=True)
    b = data.builder
    rows = []
    for cfg in C.CONFIGS:
        if cfg in C.CONCAT_CONFIGS:
            continue
        path = SHAP_DIR / f"values_{cfg}.npz"
        if not path.exists():
            log.warning("Нет %s — сначала запустите этап shap", path)
            continue
        z = np.load(path, allow_pickle=True)
        start, end, _ = data.config_columns(cfg)
        col_groups = [g for g in C.GROUP_ORDER for _ in range(*b.group_slices[g]) if g in C.CONFIGS[cfg]]
        thr = load_json(C.OUT_DIR / "train" / f"{cfg}_seed{C.SHAP_MODEL_SEED}.json")["threshold"]
        log.info("Графики по категориям: %s", cfg)
        rows += category_plots(cfg, z["values"], float(z["base"]), z["categories"],
                               list(z["columns"]), b.origins[start:end], col_groups, thr)
    if rows:
        pd.DataFrame(rows).to_csv(SHAP_DIR / "mean_contributions.csv", index=False)


def _plot_groups(df: pd.DataFrame) -> None:
    """Доля вклада групп в fusion-модели: по категориям и верные/ошибочные."""
    d = df[df.config == "fusion"].pivot(index="subset", columns="group", values="share")
    order = [s for s in CATS + ["верные (TP+TN)", "ошибочные (FP+FN)"] if s in d.index]
    d = d.loc[order, [g for g in C.GROUP_ORDER if g in d.columns]]
    from .report import COLORS, INK, INK_MUTED, _style  # те же цвета групп, что у одногрупповых моделей

    d.index = [s.replace(" (", "\n(") for s in d.index]
    ax = d.plot(kind="bar", figsize=(9, 4.5), width=0.8, color=[COLORS[g] for g in d.columns],
                edgecolor="white", linewidth=1)
    ax.set_ylabel("доля среднего |SHAP| группы", color=INK_MUTED)
    ax.set_xlabel("")
    ax.set_title("Fusion: вклад групп признаков", color=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(title="группа", frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "plots" / "fusion_group_shares.png", dpi=150)
    plt.close("all")
