import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = REPO_ROOT / "benchmark_pipeline" / "benchmarks_llamacpp"
COMMERCIAL_DIR = REPO_ROOT / "benchmark_pipeline" / "benchmarks"
OUT_DIR = REPO_ROOT / "report_figures"

LOCAL_ORDER = ["qwen3.5-9b", "qwen2.5-7b", "mistral-7b", "llama3.1-8b"]
COMMERCIAL_ORDER = ["claude-opus-5.5", "gpt-6-astra"]
DISPLAY = {
    "qwen3.5-9b": "qwen3.5-9b",
    "qwen2.5-7b": "qwen2.5-7b",
    "mistral-7b": "mistral-7b",
    "llama3.1-8b": "llama3.1-8b",
    "claude-opus-5.5": "Claude Opus 5.5",
    "gpt-6-astra": "GPT-6 Astra",
}
COLORS = {
    "qwen3.5-9b": "#4C72B0",
    "qwen2.5-7b": "#DD8452",
    "mistral-7b": "#55A868",
    "llama3.1-8b": "#C44E52",
    "claude-opus-5.5": "#8172B3",
    "gpt-6-astra": "#2A9D8F",
}
MARKERS = {
    "qwen3.5-9b": "o",
    "qwen2.5-7b": "X",
    "mistral-7b": "s",
    "llama3.1-8b": "P",
    "claude-opus-5.5": "D",
    "gpt-6-astra": "^",
}

PRICE_PER_MTOK = {
    "claude-opus-5.5": {"input": 4.00, "output": 20.00},
    "gpt-6-astra": {"input": 10.00, "output": 50.00},
}

UT_BURNT_ORANGE = "#BF5700"
UT_CHARCOAL = "#333F48"
UT_LIGHT_GRAY = "#D6D2C4"
UT_ORANGE_LIGHT = "#F8971F"

RADAR_AXES = [
    ("Deterministic F1", lambda c: c["disaggregated_sub_category_metrics"].get("None (Deterministic)", {}).get("f1_score", 0.0)),
    ("Order-Dependent F1", lambda c: c["disaggregated_sub_category_metrics"].get("Order-Dependent (OD)", {}).get("f1_score", 0.0)),
    ("Infrastructure F1", lambda c: c["disaggregated_sub_category_metrics"].get("Infrastructure / Environment", {}).get("f1_score", 0.0)),
    ("General F1", lambda c: c["disaggregated_sub_category_metrics"].get("General Flakiness", {}).get("f1_score", 0.0)),
    ("Precision", lambda c: c["overall_classification_metrics"]["precision"]),
    ("Recall", lambda c: c["overall_classification_metrics"]["recall"]),
]


def newest_full_run(folder, model_key):
    best = None
    for run in folder.glob(f"run_{model_key}_*"):
        card_path = run / "scorecard_summary.json"
        if not card_path.exists():
            continue
        cfg_path = run / "run_config.json"
        if cfg_path.exists() and json.loads(cfg_path.read_text()).get("limit"):
            continue
        card = json.loads(card_path.read_text())
        if card.get("total_test_samples") != 2304 or card.get("api_errors"):
            continue
        if best is None or card.get("timestamp", "") > best[1].get("timestamp", ""):
            best = (run, card)
    return best


def load_cards():
    cards = {}
    for key in LOCAL_ORDER:
        found = newest_full_run(LOCAL_DIR, key)
        if found:
            cards[key] = found[1]
    for key in COMMERCIAL_ORDER:
        found = newest_full_run(COMMERCIAL_DIR, key)
        if found:
            cards[key] = found[1]
    missing = [k for k in LOCAL_ORDER + COMMERCIAL_ORDER if k not in cards]
    if missing:
        raise SystemExit(f"[-] no full 2304-row run found for: {', '.join(missing)}")
    return cards


def base_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titleweight": "bold",
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 1.0,
        "legend.frameon": True,
        "legend.fontsize": 11,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_radar(cards, out):
    labels = [name for name, _ in RADAR_AXES]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for key in LOCAL_ORDER + COMMERCIAL_ORDER:
        values = [fn(cards[key]) for _, fn in RADAR_AXES]
        values += values[:1]
        ax.plot(angles, values, color=COLORS[key], linewidth=2.5, label=DISPLAY[key])
        ax.fill(angles, values, color=COLORS[key], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", pad=18)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9, color="#777777")
    ax.set_rlabel_position(180 / n)
    ax.set_title("Multi-Dimensional Model Capability Radar", fontsize=18, pad=36)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12))
    fig.savefig(out)
    plt.close(fig)


def plot_latency_vs_f1(cards, out):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    offsets = {
        "qwen3.5-9b": (8, 8), "qwen2.5-7b": (8, -16), "mistral-7b": (-10, 10),
        "llama3.1-8b": (8, -24), "claude-opus-5.5": (10, -4), "gpt-6-astra": (10, -4),
    }
    for key in LOCAL_ORDER + COMMERCIAL_ORDER:
        c = cards[key]
        x = c["operational_metrics"]["avg_latency_per_sample_sec"]
        y = c["overall_classification_metrics"]["f1_score"]
        ax.scatter(x, y, s=170, color=COLORS[key], marker=MARKERS[key], label=DISPLAY[key],
                   edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(DISPLAY[key], (x, y), textcoords="offset points", xytext=offsets[key],
                    fontsize=10, fontweight="bold", color=COLORS[key],
                    ha="right" if offsets[key][0] < 0 else "left")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Average Latency per Sample (seconds)")
    ax.set_ylabel("Overall F1-Score")
    ax.set_title("Inference Latency vs. Overall F1-Score Trade-off")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.02,
             "Local: RTX 5070 Ti, llama.cpp batch. Commercial: API wall time / unique prompts, "
             "8 concurrent requests.", fontsize=9, color="#555555")
    fig.savefig(out)
    plt.close(fig)


def plot_confusion(cards, out):
    keys = LOCAL_ORDER + COMMERCIAL_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    cmap = plt.get_cmap("Blues")
    for ax, key in zip(axes.flat, keys):
        m = cards[key]["overall_classification_metrics"]
        grid = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=grid.sum() / 2)
        for i in range(2):
            for j in range(2):
                v = grid[i, j]
                ax.text(j, i, str(v), ha="center", va="center", fontsize=15, fontweight="bold",
                        color="white" if v > grid.sum() / 4 else "#222222")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred: Det", "Pred: Flaky"], fontsize=11)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual: Det", "Actual: Flaky"], fontsize=11, rotation=90, va="center")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("Ground Truth Label", fontsize=11)
        ax.set_title(f"{DISPLAY[key]}\n(F1: {m['f1_score']:.2f})", fontsize=13)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Raw Count Confusion Matrices (TN, FP, FN, TP)", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


def api_cost(card, key):
    op = card["operational_metrics"]
    price = PRICE_PER_MTOK[key]
    inp = op["api_input_tokens"] * price["input"] / 1e6
    outp = op["api_output_tokens"] * price["output"] / 1e6
    return inp, outp


def plot_cost(cards, out):
    keys = COMMERCIAL_ORDER + LOCAL_ORDER
    labels = [DISPLAY[k] for k in keys]
    inputs, outputs = [], []
    for key in keys:
        if key in PRICE_PER_MTOK:
            i, o = api_cost(cards[key], key)
        else:
            i, o = 0.0, 0.0
        inputs.append(i)
        outputs.append(o)
    totals = [i + o for i, o in zip(inputs, outputs)]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("white")
    x = np.arange(len(keys))
    ax.bar(x, inputs, width=0.6, color=UT_CHARCOAL, label="Input tokens", zorder=3)
    ax.bar(x, outputs, width=0.6, bottom=inputs, color=UT_BURNT_ORANGE, label="Output tokens (incl. reasoning)", zorder=3)

    top = max(totals) * 1.22
    for xi, key, total in zip(x, keys, totals):
        if total > 0:
            ax.text(xi, total + top * 0.015, f"${total:.2f}", ha="center", va="bottom",
                    fontsize=14, fontweight="bold", color=UT_BURNT_ORANGE)
        else:
            ax.text(xi, top * 0.015, "$0.00", ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=UT_CHARCOAL)
            ax.text(xi, top * 0.075, "local GPU", ha="center", va="bottom",
                    fontsize=9, color="#6B6B6B")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold", color=UT_CHARCOAL)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}"))
    ax.set_ylabel("API cost (USD)", fontsize=12, color=UT_CHARCOAL)
    ax.set_title("Cost to Evaluate the Full FlakySLM Test Split (2,304 tests)",
                 fontsize=16, fontweight="bold", color=UT_CHARCOAL, pad=14)
    ax.grid(axis="y", color=UT_LIGHT_GRAY, linewidth=1, zorder=0)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(UT_CHARCOAL)
    ax.tick_params(colors=UT_CHARCOAL)
    ax.axvspan(-0.5, len(COMMERCIAL_ORDER) - 0.5, color=UT_ORANGE_LIGHT, alpha=0.08, zorder=0)
    ax.text(0.5, top * 0.93, "Commercial API", ha="center", fontsize=11, color=UT_BURNT_ORANGE,
            fontweight="bold")
    ax.text(len(COMMERCIAL_ORDER) + (len(LOCAL_ORDER) - 1) / 2, top * 0.93, "Open-weight (local)",
            ha="center", fontsize=11, color=UT_CHARCOAL, fontweight="bold")
    ax.legend(loc="center right", frameon=False, fontsize=10)
    fig.text(0.01, -0.03,
             r"Prices per 1M tokens: Claude Opus 5.5 \$4 in / \$20 out; GPT-6 Astra \$10 in / \$50 out "
             "(standard tier). Low reasoning effort; 1,151 unique prompts sent per model.",
             fontsize=9, color="#555555")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return dict(zip(keys, zip(inputs, outputs, totals)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cards = load_cards()
    base_style()
    plot_radar(cards, out / "model_radar_capability.png")
    plot_latency_vs_f1(cards, out / "latency_vs_f1_scatter.png")
    plot_confusion(cards, out / "raw_confusion_matrix_heatmaps.png")
    costs = plot_cost(cards, out / "cost_full_test_split.png")

    for name in ("model_radar_capability.png", "latency_vs_f1_scatter.png",
                 "raw_confusion_matrix_heatmaps.png", "cost_full_test_split.png"):
        print(f"[+] {out / name}")
    for key, (i, o, t) in costs.items():
        print(f"    {DISPLAY[key]:16s} input ${i:6.2f}  output ${o:6.2f}  total ${t:6.2f}")


if __name__ == "__main__":
    main()
