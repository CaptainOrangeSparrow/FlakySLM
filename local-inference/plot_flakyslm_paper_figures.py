#!/usr/bin/env python3
"""Generate PNG (300 DPI) and SVG figures for FlakySLM experiments.

Supports 4 experimental stages per SLM:
  1. zs_base   : Zero-Shot Baseline at Function Level (L0)
  2. ft_base   : Fine-Tuned at Function Level (L0)
  3. ft_level2 : Fine-Tuned with In-File Dependencies (L2)
  4. ft_level4 : Fine-Tuned with Full Test File (L4)

Discovers all `scorecard_summary.json` files inside `--input_dir` (ignoring WSL
`*:Zone.Identifier` artifacts), keeps the latest run per (model, condition),
and writes PNGs, SVGs, CSV, LaTeX table, and run_manifest.json into a unique
timestamped subfolder inside `--output_dir`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Display Labels & Colorblind-Safe Academic Palette (Okabe-Ito inspired)
# ---------------------------------------------------------------------------
MODEL_ORDER = ["llama3.1-8b", "mistral-7b", "qwen2.5-7b", "qwen3.5-9b"]
MODEL_LABELS = {
    "llama3.1-8b": "Llama 3.1 8B",
    "mistral-7b": "Mistral 7B",
    "qwen2.5-7b": "Qwen 2.5 7B",
    "qwen3.5-9b": "Qwen 3.5 9B",
}
MODEL_COLORS = {
    "llama3.1-8b": "#0072B2",  # Blue
    "mistral-7b": "#D55E00",   # Vermilion
    "qwen2.5-7b": "#009E73",   # Bluish green
    "qwen3.5-9b": "#CC79A7",   # Reddish purple
}
MODEL_MARKERS = {
    "llama3.1-8b": "o",
    "mistral-7b": "s",
    "qwen2.5-7b": "^",
    "qwen3.5-9b": "D",
}

CONDITION_ORDER = ["zs_base", "ft_base", "ft_level2", "ft_level4"]
CONDITION_LABELS = {
    "zs_base": "ZS-L0: Zero-Shot",
    "ft_base": "FT-L0: Function",
    "ft_level2": "FT-L2: In-File Deps",
    "ft_level4": "FT-L4: Full File",
}
CONDITION_SHORT = {
    "zs_base": "ZS\n(L0)",
    "ft_base": "FT-L0\n(Func)",
    "ft_level2": "FT-L2\n(Deps)",
    "ft_level4": "FT-L4\n(File)",
}
CONDITION_INLINE = {
    "zs_base": "ZS-L0",
    "ft_base": "FT-L0",
    "ft_level2": "FT-L2",
    "ft_level4": "FT-L4",
}

SUBCAT_ORDER = [
    "General Flakiness",
    "Order-Dependent (OD)",
    "Infrastructure / Environment",
    "None (Deterministic)",
]
SUBCAT_SHORT = {
    "General Flakiness": "General\nFlaky (TPR)",
    "Order-Dependent (OD)": "Order-Dep.\n(TPR)",
    "Infrastructure / Environment": "Infra / Env\n(TPR)",
    "None (Deterministic)": "Deterministic\n(TNR)",
}


def configure_paper_style() -> None:
    """Configure clean IEEE/ACM-ready matplotlib typography and layout defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",  # Keep text editable in Illustrator/Inkscape
        }
    )


def create_unique_run_dir(base_output_dir: Path, prefix: str = "flakyslm_figs") -> Path:
    """Create a unique timestamped output directory that never overwrites prior runs."""
    base_output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base_output_dir / f"{prefix}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base_output_dir / f"{prefix}_{stamp}_{suffix:02d}"
        suffix += 1
    (candidate / "png").mkdir(parents=True, exist_ok=True)
    (candidate / "svg").mkdir(parents=True, exist_ok=True)
    return candidate


def save_figure(fig: plt.Figure, out_dir: Path, name: str) -> None:
    """Save figure to both 300-DPI PNG and vector SVG."""
    fig.savefig(out_dir / "png" / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "svg" / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def safe_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0


def infer_from_metadata(data: dict[str, Any], folder_name: str) -> tuple[str, str, str]:
    """Resolve (base_model, regime, context_level) from scorecard JSON and folder name."""
    lower_folder = folder_name.lower()
    run_tag = str(data.get("run_tag", "")).lower()
    model_key = str(data.get("model_key", "")).lower()

    # 1. Base model
    base_model = str(data.get("base_model_key") or "").strip().lower()
    if not base_model:
        base_model = next((m for m in MODEL_ORDER if m in lower_folder), model_key or "unknown")

    # 2. Training regime: zero_shot vs finetuned
    if (
        "zero_shot" in run_tag
        or "zeroshot" in run_tag
        or "zero_shot" in lower_folder
        or "zeroshot" in lower_folder
    ):
        regime = "zero_shot"
    elif "-ft" in model_key or "finetuned" in run_tag or "-ft_" in lower_folder:
        regime = "finetuned"
    else:
        regime = "zero_shot" if "baseline" in lower_folder else "finetuned"

    # 3. Context level: base | level2 | level4
    ctx = str(data.get("context_level") or "").lower().strip()
    if not ctx:
        if "level4" in lower_folder:
            ctx = "level4"
        elif "level2" in lower_folder:
            ctx = "level2"
        else:
            ctx = "base"
    if ctx in {"function", "func", "l0"}:
        ctx = "base"

    return base_model, regime, ctx


def make_condition_key(regime: str, ctx: str) -> str:
    prefix = "zs" if regime == "zero_shot" else "ft"
    return f"{prefix}_{ctx}"


def load_scorecards(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discover and parse all scorecard_summary.json files inside input_dir."""
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist:\n  {input_dir}\n"
            f"(Current working directory: {Path.cwd()})"
        )
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    json_files: list[Path] = []
    for root, _, files in os.walk(input_dir, followlinks=True):
        for fname in files:
            if fname == "scorecard_summary.json":
                json_files.append(Path(root) / fname)
    json_files.sort()

    if not json_files:
        preview = [p.name for p in sorted(input_dir.iterdir())[:10]]
        raise FileNotFoundError(
            f"No 'scorecard_summary.json' files found under: {input_dir}\n"
            f"Top-level entries found here: {preview}"
        )

    records: list[dict[str, Any]] = []
    subcat_records: list[dict[str, Any]] = []

    for path in json_files:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        base_model, regime, ctx = infer_from_metadata(data, path.parent.name)
        condition = make_condition_key(regime, ctx)

        ov = data.get("overall_classification_metrics", {})
        op = data.get("operational_metrics", {})
        tp = int(ov.get("tp", 0))
        fp = int(ov.get("fp", 0))
        fn = int(ov.get("fn", 0))
        tn = int(ov.get("tn", 0))
        evaluated = tp + fp + fn + tn

        precision = float(ov.get("precision", 0.0))
        recall = float(ov.get("recall", 0.0))
        f1 = float(ov.get("f1_score", 0.0))
        accuracy = float(ov.get("accuracy", 0.0))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_acc = 0.5 * (recall + specificity)
        mcc = safe_mcc(tp, tn, fp, fn)

        ts_raw = str(data.get("timestamp", ""))
        m_dir_ts = re.search(r"(\d{8}_\d{6})", path.parent.name)
        sort_key = ts_raw or (m_dir_ts.group(1) if m_dir_ts else path.parent.name)

        records.append(
            {
                "run_dir": path.parent.name,
                "source_file": str(path),
                "timestamp_sort": sort_key,
                "base_model": base_model,
                "model_label": MODEL_LABELS.get(base_model, base_model),
                "regime": regime,
                "context_level": ctx,
                "condition": condition,
                "condition_label": CONDITION_LABELS.get(condition, condition),
                "total_samples": int(data.get("total_test_samples", evaluated)),
                "evaluated_samples": evaluated if evaluated > 0 else int(data.get("total_test_samples", 0)),
                "parsing_errors": int(data.get("parsing_errors", 0)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": accuracy,
                "specificity": specificity,
                "balanced_accuracy": balanced_acc,
                "mcc": mcc,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "avg_latency_sec": float(op.get("avg_latency_per_sample_sec", np.nan)),
                "total_time_sec": float(op.get("total_inference_time_sec", np.nan)),
                "avg_tokens": float(op.get("avg_tokens_per_sample", np.nan)),
                "total_tokens": int(op.get("total_tokens_consumed", 0)),
            }
        )

        disagg = data.get("disaggregated_sub_category_metrics") or {}
        for sub_name, metrics in disagg.items():
            s_tp = int(metrics.get("tp", 0))
            s_fp = int(metrics.get("fp", 0))
            s_fn = int(metrics.get("fn", 0))
            s_tn = int(metrics.get("tn", 0))
            total_sub = s_tp + s_fp + s_fn + s_tn
            correct_rate = (s_tp + s_tn) / total_sub if total_sub > 0 else np.nan
            subcat_records.append(
                {
                    "run_dir": path.parent.name,
                    "timestamp_sort": sort_key,
                    "base_model": base_model,
                    "model_label": MODEL_LABELS.get(base_model, base_model),
                    "regime": regime,
                    "context_level": ctx,
                    "condition": condition,
                    "sub_category": sub_name,
                    "correct_rate": correct_rate,
                    "support": total_sub,
                }
            )

    df = pd.DataFrame(records)
    # Keep latest run per (base_model, condition) so zero-shot and fine-tuned never collide
    df = (
        df.sort_values("timestamp_sort")
        .drop_duplicates(subset=["base_model", "condition"], keep="last")
        .reset_index(drop=True)
    )
    kept_runs = set(df["run_dir"])

    sub_df = pd.DataFrame(subcat_records)
    if not sub_df.empty:
        sub_df = sub_df[sub_df["run_dir"].isin(kept_runs)].reset_index(drop=True)

    present_models = [m for m in MODEL_ORDER if m in set(df["base_model"])] + sorted(
        set(df["base_model"]) - set(MODEL_ORDER)
    )
    present_conditions = [c for c in CONDITION_ORDER if c in set(df["condition"])] + sorted(
        set(df["condition"]) - set(CONDITION_ORDER)
    )

    df["base_model"] = pd.Categorical(df["base_model"], categories=present_models, ordered=True)
    df["condition"] = pd.Categorical(df["condition"], categories=present_conditions, ordered=True)
    df = df.sort_values(["base_model", "condition"]).reset_index(drop=True)
    return df, sub_df


# ---------------------------------------------------------------------------
# Figure 1 (RQ1): Function-Level Effectiveness — Zero-Shot vs. Fine-Tuned
# ---------------------------------------------------------------------------
def plot_fig1_rq1_zs_vs_ft(df: pd.DataFrame, out_dir: Path) -> None:
    l0_df = df[df["context_level"] == "base"].copy()
    if l0_df.empty:
        return

    models = list(l0_df["base_model"].cat.remove_unused_categories().cat.categories)
    x = np.arange(len(models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # --- Panel A: Zero-Shot vs. Fine-Tuned (F1 and MCC) at Function Level ---
    w = 0.18
    series_a = [
        ("zs_base", "f1", "Zero-Shot F1", "#88CCEE", "//"),
        ("ft_base", "f1", "Fine-Tuned F1", "#0072B2", ""),
        ("zs_base", "mcc", "Zero-Shot MCC", "#DDCC77", "//"),
        ("ft_base", "mcc", "Fine-Tuned MCC", "#009E73", ""),
    ]

    for idx, (cond, col, label, color, hatch) in enumerate(series_a):
        sub = l0_df[l0_df["condition"] == cond].set_index("base_model").reindex(models)
        vals = sub[col].fillna(0.0).to_numpy()
        offset = (idx - 1.5) * w
        bars = ax1.bar(
            x + offset,
            vals,
            width=w,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="white" if not hatch else "#444444",
            linewidth=0.7,
        )
        for bar, val in zip(bars, vals):
            y_pos = max(val, 0.0) + 0.015
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                rotation=90,
            )

    ax1.axhline(0.6667, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
    ax1.text(len(models) - 0.52, 0.68, "Always-Flaky F1 (0.67)", fontsize=7.5, color="#555555", ha="right")
    ax1.axhline(0.0, color="#333333", linewidth=0.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS.get(m, m) for m in models], fontweight="bold")
    ax1.set_ylim(-0.10, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("(a) Impact of LoRA Fine-Tuning at L0 (ZS vs. FT)")
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.2)

    # --- Panel B: Fine-Tuned Function-Level Full Metric Profile ---
    ft_l0 = l0_df[l0_df["condition"] == "ft_base"].set_index("base_model").reindex(models)
    metrics_b = [
        ("f1", "F1", "#0072B2"),
        ("precision", "Prec.", "#56B4E9"),
        ("recall", "Recall (TPR)", "#009E73"),
        ("specificity", "Spec. (TNR)", "#E69F00"),
        ("accuracy", "Acc.", "#CC79A7"),
    ]
    wb = 0.15
    for idx, (col, label, color) in enumerate(metrics_b):
        vals = ft_l0[col].fillna(0.0).to_numpy()
        offset = (idx - 2.0) * wb
        bars = ax2.bar(x + offset, vals, width=wb, label=label, color=color, edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90 if val > 0.05 else 0,
            )

    ax2.axhline(0.50, color="#888888", linestyle="--", linewidth=1.0, zorder=1)
    ax2.text(len(models) - 0.52, 0.515, "Random / Always-Flaky Acc (0.50)", fontsize=7.5, color="#666666", ha="right")

    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS.get(m, m) for m in models], fontweight="bold")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Score")
    ax2.set_title("(b) Fine-Tuned Function-Level (FT-L0) Metric Profile")
    ax2.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.0)

    # fig.suptitle("RQ1: SLM Effectiveness Given Only Test Function Code (Zero-Shot vs. Fine-Tuned)", y=1.02)
    fig.suptitle("SLM Effectiveness Given Only Test Function Code (Zero-Shot vs. Fine-Tuned)", y=1.02)

    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    save_figure(fig, out_dir, "fig1_rq1_zs_vs_ft_function_level")


# ---------------------------------------------------------------------------
# Figure 2 (RQ1 + RQ3): 4-Stage Trajectories (ZS-L0 -> FT-L0 -> FT-L2 -> FT-L4)
# ---------------------------------------------------------------------------
def plot_fig2_progression_trajectories(df: pd.DataFrame, out_dir: Path) -> None:
    panels = [
        ("f1", "F1 Score", (0.0, 1.08), 0.6667),
        ("mcc", "Matthews Corr. Coef. (MCC)", (-0.15, 1.08), 0.0),
        ("precision", "Precision", (0.0, 1.08), 0.50),
        ("recall", "Recall (Flaky TPR)", (0.0, 1.08), None),
        ("specificity", "Specificity (Det. TNR)", (0.0, 1.08), None),
        ("accuracy", "Accuracy", (0.0, 1.08), 0.50),
    ]

    conditions = list(df["condition"].cat.remove_unused_categories().cat.categories)
    models = list(df["base_model"].cat.remove_unused_categories().cat.categories)
    x_pos = np.arange(len(conditions))

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0), sharex=True)
    axes_flat = axes.flatten()

    has_zs_split = "zs_base" in conditions and "ft_base" in conditions
    split_x = conditions.index("zs_base") + 0.5 if has_zs_split else None

    for ax, (col, title, ylim, ref_line) in zip(axes_flat, panels):
        if ref_line is not None:
            ax.axhline(ref_line, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
        if split_x is not None:
            ax.axvline(split_x, color="#BBBBBB", linestyle="-.", linewidth=1.0, zorder=1)

        for m in models:
            sub = df[df["base_model"] == m].set_index("condition").reindex(conditions)
            y = sub[col].values
            color = MODEL_COLORS.get(m, "#333333")
            marker = MODEL_MARKERS.get(m, "o")

            ax.plot(
                x_pos,
                y,
                marker=marker,
                color=color,
                linewidth=2.0,
                markersize=6.2,
                label=MODEL_LABELS.get(m, m),
            )
            # Highlight zero-shot point with white center so it stands out from FT points
            if "zs_base" in conditions:
                zs_idx = conditions.index("zs_base")
                if not np.isnan(y[zs_idx]):
                    ax.scatter(
                        [zs_idx],
                        [y[zs_idx]],
                        marker=marker,
                        s=55,
                        facecolor="white",
                        edgecolor=color,
                        linewidth=1.8,
                        zorder=4,
                    )

            for xi, yi in zip(x_pos, y):
                if not np.isnan(yi):
                    ax.annotate(
                        f"{yi:.2f}",
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=7.2,
                        color=color,
                    )

        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([CONDITION_SHORT.get(c, c) for c in conditions], fontsize=8.4)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.suptitle(
        "Progression Across Fine-Tuning (ZS → FT-L0) and Context Expansion (FT-L0 → FT-L2 → FT-L4)",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    save_figure(fig, out_dir, "fig2_progression_trajectories")


# ---------------------------------------------------------------------------
# Figure 3: Performance & Relative Gain Heatmap (ZS-L0, FT-L0, FT-L2, FT-L4)
# ---------------------------------------------------------------------------
def plot_fig3_delta_heatmaps(df: pd.DataFrame, out_dir: Path) -> None:
    models = list(df["base_model"].cat.remove_unused_categories().cat.categories)
    conditions = list(df["condition"].cat.remove_unused_categories().cat.categories)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    for ax, (metric, title) in zip(
        axes,
        [
            ("f1", "F1 Score (Δ vs. ZS-L0 for FT-L0; Δ vs. FT-L0 for L2/L4)"),
            ("mcc", "MCC (Δ vs. ZS-L0 for FT-L0; Δ vs. FT-L0 for L2/L4)"),
        ],
    ):
        piv = df.pivot(index="base_model", columns="condition", values=metric).reindex(
            index=models, columns=conditions
        )
        data = piv.to_numpy(dtype=float)

        im = ax.imshow(data, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(conditions)))
        ax.set_xticklabels([CONDITION_SHORT.get(c, c) for c in conditions])
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models])
        ax.set_title(title, fontsize=9.8)
        ax.grid(False)

        zs_col = piv["zs_base"] if "zs_base" in piv.columns else None
        ft_l0_col = piv["ft_base"] if "ft_base" in piv.columns else None

        for r in range(len(models)):
            for c_idx, cond in enumerate(conditions):
                val = data[r, c_idx]
                if np.isnan(val):
                    txt = "N/A"
                elif cond == "zs_base":
                    txt = f"{val:.3f}\n(base)"
                elif cond == "ft_base" and zs_col is not None and not np.isnan(zs_col.iloc[r]):
                    delta = val - float(zs_col.iloc[r])
                    txt = f"{val:.3f}\n({delta:+.3f})"
                elif cond in {"ft_level2", "ft_level4"} and ft_l0_col is not None and not np.isnan(ft_l0_col.iloc[r]):
                    delta = val - float(ft_l0_col.iloc[r])
                    txt = f"{val:.3f}\n({delta:+.3f})"
                else:
                    txt = f"{val:.3f}"

                text_color = "white" if (not np.isnan(val) and val > 0.62) else "#111111"
                ax.text(c_idx, r, txt, ha="center", va="center", fontsize=8.3, fontweight="bold", color=text_color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Model × Condition Matrix: Fine-Tuning Gain & Context Expansion Gain", y=1.02)
    fig.tight_layout()
    save_figure(fig, out_dir, "fig3_performance_and_delta_heatmap")


# ---------------------------------------------------------------------------
# Figure 4: Confusion Outcome Breakdown (TP / TN / FP / FN) Across 4 Stages
# ---------------------------------------------------------------------------
def plot_fig4_confusion_outcomes(df: pd.DataFrame, out_dir: Path) -> None:
    models = list(df["base_model"].cat.remove_unused_categories().cat.categories)
    conditions = list(df["condition"].cat.remove_unused_categories().cat.categories)

    fig, axes = plt.subplots(1, len(models), figsize=(13.2, 4.4), sharey=True)
    if len(models) == 1:
        axes = [axes]

    seg_specs = [
        ("tp", "True Positive (Flaky)", "#009E73"),
        ("tn", "True Negative (Det.)", "#56B4E9"),
        ("fp", "False Positive (False Alarm)", "#E69F00"),
        ("fn", "False Negative (Missed Flaky)", "#D55E00"),
    ]

    x = np.arange(len(conditions))
    for ax, m in zip(axes, models):
        sub = df[df["base_model"] == m].set_index("condition").reindex(conditions)
        totals = sub["evaluated_samples"].replace(0, np.nan)
        bottom = np.zeros(len(conditions))

        for col, label, color in seg_specs:
            pct = (sub[col] / totals * 100.0).fillna(0.0).to_numpy()
            ax.bar(x, pct, bottom=bottom, width=0.60, color=color, edgecolor="white", linewidth=0.7, label=label)
            for idx, (p, b) in enumerate(zip(pct, bottom)):
                if p >= 7.5:
                    ax.text(
                        x[idx],
                        b + p / 2.0,
                        f"{p:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7.3,
                        color="white" if col in {"tp", "fn"} else "#111111",
                        fontweight="bold",
                    )
            bottom += pct

        ax.set_title(MODEL_LABELS.get(m, m))
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_SHORT.get(c, c) for c in conditions], fontsize=8.0)
        ax.set_ylim(0, 102)

    axes[0].set_ylabel("Share of Evaluated Test Set (%)")
    handles = [Patch(facecolor=c, label=lbl) for _, lbl, c in seg_specs]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.suptitle("Error Profile Shift Across Zero-Shot, Fine-Tuned L0, L2, and L4", y=1.02)
    fig.tight_layout(rect=[0, 0.05, 1, 0.98])
    save_figure(fig, out_dir, "fig4_confusion_outcome_breakdown")


# ---------------------------------------------------------------------------
# Figure 5: Disaggregated Flakiness Sub-Category Heatmap Across 4 Stages
# ---------------------------------------------------------------------------
def plot_fig5_subcategory_breakdown(sub_df: pd.DataFrame, df: pd.DataFrame, out_dir: Path) -> None:
    if sub_df.empty:
        return

    models = list(df["base_model"].cat.remove_unused_categories().cat.categories)
    conditions = list(df["condition"].cat.remove_unused_categories().cat.categories)
    cats = [c for c in SUBCAT_ORDER if c in set(sub_df["sub_category"])] + sorted(
        set(sub_df["sub_category"]) - set(SUBCAT_ORDER)
    )

    fig, axes = plt.subplots(1, len(conditions), figsize=(14.2, 4.1), sharey=True)
    if len(conditions) == 1:
        axes = [axes]

    last_im = None
    for ax, cond in zip(axes, conditions):
        c_df = sub_df[sub_df["condition"] == cond]
        piv = c_df.pivot(index="base_model", columns="sub_category", values="correct_rate").reindex(
            index=models, columns=cats
        )
        data = piv.to_numpy(dtype=float)

        last_im = ax.imshow(data, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(CONDITION_LABELS.get(cond, cond), fontsize=9.8)
        ax.set_xticks(np.arange(len(cats)))
        ax.set_xticklabels([SUBCAT_SHORT.get(c, c) for c in cats], fontsize=7.8)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models])
        ax.grid(False)

        for r in range(len(models)):
            for c_idx in range(len(cats)):
                val = data[r, c_idx]
                txt = f"{val:.2f}" if not np.isnan(val) else "—"
                text_color = "white" if (not np.isnan(val) and (val < 0.25 or val > 0.80)) else "#111111"
                ax.text(c_idx, r, txt, ha="center", va="center", fontsize=8.3, fontweight="bold", color=text_color)

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, fraction=0.02, pad=0.02)
        cbar.set_label("Class Accuracy (TPR for Flaky / TNR for Det.)", fontsize=8.5)

    fig.suptitle("Disaggregated Accuracy by Flakiness Category Across All Experimental Stages", y=1.03)
    save_figure(fig, out_dir, "fig5_subcategory_accuracy_heatmap")


# ---------------------------------------------------------------------------
# Figure 6 (RQ2 / RQ3 Bridge): Quality vs. Latency & Token Cost Trajectory
# ---------------------------------------------------------------------------
def plot_fig6_efficiency_tradeoff(df: pd.DataFrame, out_dir: Path) -> None:
    models = list(df["base_model"].cat.remove_unused_categories().cat.categories)
    conditions = list(df["condition"].cat.remove_unused_categories().cat.categories)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    cond_sizes = {"zs_base": 70, "ft_base": 80, "ft_level2": 125, "ft_level4": 185}

    for ax, (x_col, x_label, y_col, y_label) in zip(
        [ax1, ax2],
        [
            ("avg_latency_sec", "Avg. Inference Latency per Sample (sec)", "f1", "F1 Score"),
            ("avg_tokens", "Avg. Tokens Consumed per Sample", "mcc", "Matthews Correlation Coefficient (MCC)"),
        ],
    ):
        for m in models:
            sub = df[df["base_model"] == m].set_index("condition").reindex(conditions).dropna(subset=[x_col, y_col])
            xs = sub[x_col].to_numpy()
            ys = sub[y_col].to_numpy()
            color = MODEL_COLORS.get(m, "#333333")
            marker = MODEL_MARKERS.get(m, "o")

            ax.plot(xs, ys, color=color, linewidth=1.6, alpha=0.75, zorder=2)
            for idx, (cond_name, xv, yv) in enumerate(zip(sub.index, xs, ys)):
                is_zs = cond_name == "zs_base"
                ax.scatter(
                    xv,
                    yv,
                    s=cond_sizes.get(cond_name, 90),
                    facecolor="white" if is_zs else color,
                    edgecolor=color if is_zs else "white",
                    marker=marker,
                    linewidth=1.8 if is_zs else 0.9,
                    zorder=3,
                )
                ax.annotate(
                    CONDITION_INLINE.get(cond_name, cond_name),
                    (xv, yv),
                    textcoords="offset points",
                    xytext=(5, 4 if idx % 2 == 0 else -10),
                    fontsize=7.3,
                    color=color,
                    fontweight="bold",
                )

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_ylim(-0.10 if y_col == "mcc" else 0.0, 1.05)

    ax1.set_title("Quality (F1) vs. Inference Latency")
    ax2.set_title("Discrimination (MCC) vs. Prompt Token Budget")

    model_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS.get(m, "#333333"),
            marker=MODEL_MARKERS.get(m, "o"),
            lw=1.8,
            markersize=7,
            label=MODEL_LABELS.get(m, m),
        )
        for m in models
    ]
    stage_handles = [
        Line2D(
            [0],
            [0],
            color="none",
            marker="o",
            markerfacecolor="white" if c == "zs_base" else "#666666",
            markeredgecolor="#666666",
            markeredgewidth=1.5 if c == "zs_base" else 0.5,
            markersize=math.sqrt(cond_sizes.get(c, 80)) * 0.72,
            label=CONDITION_LABELS.get(c, c),
        )
        for c in conditions
    ]
    fig.legend(
        handles=model_handles + stage_handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
        fontsize=8.2,
    )
    fig.suptitle("Quality–Efficiency Trade-off Across Zero-Shot & Context Levels (4-bit GGUF)", y=1.02)
    fig.tight_layout(rect=[0, 0.07, 1, 0.98])
    save_figure(fig, out_dir, "fig6_quality_efficiency_tradeoff")


# ---------------------------------------------------------------------------
# Export Paper-Ready Tables (CSV + LaTeX)
# ---------------------------------------------------------------------------
def export_tables(df: pd.DataFrame, out_dir: Path) -> None:
    df.to_csv(out_dir / "summary_metrics.csv", index=False)

    tex_cols = [
        "model_label",
        "condition_label",
        "precision",
        "recall",
        "specificity",
        "f1",
        "accuracy",
        "mcc",
        "parsing_errors",
        "avg_tokens",
        "avg_latency_sec",
    ]
    tex_df = df[tex_cols].copy()
    tex_df.columns = [
        "Model",
        "Setting",
        "Prec.",
        "Rec.",
        "Spec.",
        "F1",
        "Acc.",
        "MCC",
        "Err.",
        "Avg Tok.",
        "Lat. (s)",
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{FlakySLM Binary Classification Performance and Operational Cost Across Zero-Shot and Context-Expanded Fine-Tuned Settings.}",
        r"\label{tab:flakyslm_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        " & ".join(tex_df.columns) + r" \\",
        r"\midrule",
    ]
    prev_model = None
    for _, row in tex_df.iterrows():
        if prev_model is not None and row["Model"] != prev_model:
            lines.append(r"\midrule")
        prev_model = row["Model"]
        lines.append(
            f"{row['Model']} & {row['Setting']} & "
            f"{row['Prec.']:.3f} & {row['Rec.']:.3f} & {row['Spec.']:.3f} & "
            f"{row['F1']:.3f} & {row['Acc.']:.3f} & {row['MCC']:.3f} & "
            f"{int(row['Err.'])} & {row['Avg Tok.']:.1f} & {row['Lat. (s)']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (out_dir / "summary_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate academic PNG & SVG figures from FlakySLM scorecard_summary.json files."
    )
    parser.add_argument(
        "-i",
        "--input_dir",
        type=Path,
        required=True,
        help="Full path to folder containing run_* directories with scorecard_summary.json files.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        required=True,
        help="Base output folder; a unique timestamped subfolder is created on every run.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="flakyslm_figs",
        help="Prefix for the unique run output subfolder (default: flakyslm_figs).",
    )
    args = parser.parse_args()

    configure_paper_style()
    df, sub_df = load_scorecards(args.input_dir.expanduser().resolve())
    run_out = create_unique_run_dir(args.output_dir.expanduser().resolve(), prefix=args.prefix)

    export_tables(df, run_out)
    plot_fig1_rq1_zs_vs_ft(df, run_out)
    plot_fig2_progression_trajectories(df, run_out)
    plot_fig3_delta_heatmaps(df, run_out)
    plot_fig4_confusion_outcomes(df, run_out)
    plot_fig5_subcategory_breakdown(sub_df, df, run_out)
    plot_fig6_efficiency_tradeoff(df, run_out)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(run_out),
        "runs_loaded": df[["base_model", "regime", "context_level", "condition", "run_dir"]].to_dict(
            orient="records"
        ),
    }
    (run_out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[OK] Loaded {len(df)} runs across {df['condition'].nunique()} conditions from {args.input_dir}")
    print(f"[OK] Saved PNGs, SVGs, CSV, and LaTeX table to:\n     {run_out}")


if __name__ == "__main__":
    main()