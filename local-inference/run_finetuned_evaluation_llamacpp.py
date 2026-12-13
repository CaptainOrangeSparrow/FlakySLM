import argparse
import datetime
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, Tuple

import config_llamacpp as config
from llama_cpp import Llama, LlamaGrammar
from tqdm import tqdm


# ==============================================================================
# USER CONFIGURATION (MODELS, LEVELS, DATASETS, CONTEXT SIZES)
# ==============================================================================
MODEL_KEYS = ["qwen2.5-7b", "qwen3.5-9b", "llama3.1-8b", "mistral-7b"]
LEVELS = ["base", "level2", "level4"]

# Update level2 / level4 paths to your corresponding context-enried test sets
# LEVEL_TEST_DATASETS = {
#     "base": config.TEST_DATASET_PATH,
#     "level2": getattr(config, "TEST_DATASET_PATH_LEVEL2", config.TEST_DATASET_PATH),
#     "level4": getattr(config, "TEST_DATASET_PATH_LEVEL4", config.TEST_DATASET_PATH),
# }

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

LEVEL_TEST_DATASETS = {
    "base": os.path.join(SCRIPT_DIR, "dataset_test.jsonl"),
    "level2": os.path.join(SCRIPT_DIR, "dataset_test_level2.jsonl"),
    "level4": os.path.join(SCRIPT_DIR, "dataset_test_level4.jsonl"),
}

# Minimum context window per level (override via --n_ctx if GPU VRAM is tight)
LEVEL_N_CTX = {
    "base": config.N_CTX,
    # "level2": max(config.N_CTX, 8192),
    "level2": max(config.N_CTX, 32768),
    # "level4": max(config.N_CTX, 16384),
    "level4": max(config.N_CTX, 32768),
}


def resolve_gguf_path(model_key: str, level: str) -> str:
    suffix = "" if level == "base" else f"-{level}"
    filename = f"{model_key}{suffix}-Q4_K_M.gguf"
    return os.path.join(config.BASE_DIR, "finetuned_ggufs", filename)
# ==============================================================================


class DualLogger:
    def __init__(self, filepath: str):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def setup_file_logging(model_key: str, run_tag: str) -> str:
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"logs/eval_llamacpp_{model_key}_{run_tag}_{timestamp}.txt"
    sys.stdout = DualLogger(log_filename)
    print(f"[*] Execution log saved to: {log_filename}\n")
    return log_filename


def parse_model_prediction(raw_response: str) -> Tuple[str, bool]:
    if not raw_response or not raw_response.strip():
        return "non_flaky", True

    cleaned = raw_response.strip().lower()
    if "non_flaky" in cleaned or "non-flaky" in cleaned or "deterministic" in cleaned:
        return "non_flaky", False
    elif "flaky" in cleaned:
        return "flaky", False

    for pattern in config.NEGATIVE_PATTERNS:
        if re.search(pattern, cleaned):
            return "non_flaky", False

    for pattern in config.POSITIVE_PATTERNS:
        if re.search(pattern, cleaned):
            return "flaky", False

    return "non_flaky", True


def extract_predicted_sub_category(raw_response: str) -> str:
    match = re.search(r"root cause category:\s*(.+)", raw_response, flags=re.IGNORECASE)
    if not match:
        return "Unparsed"
    val = match.group(1).strip().lower()
    if "order-dependent" in val or "od" == val:
        return "Order-Dependent (OD)"
    if "infrastructure" in val or "environment" in val:
        return "Infrastructure / Environment"
    if "general" in val:
        return "General Flakiness"
    if "none" in val:
        return "None (Deterministic)"
    return match.group(1).strip()


def compute_classification_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_key",
        default=config.ACTIVE_MODEL_KEY,
        choices=MODEL_KEYS,
        help="Base model family key to evaluate",
    )
    parser.add_argument(
        "--level",
        default="base",
        choices=LEVELS,
        help="Context fine-tuning level: 'base' (test fn only), 'level2', or 'level4'",
    )
    parser.add_argument(
        "--gguf_path",
        default=None,
        help="Optional explicit path to a fine-tuned .gguf file",
    )
    parser.add_argument(
        "--dataset_path",
        default=None,
        help="Optional explicit path to the test .jsonl dataset (defaults to LEVEL_TEST_DATASETS[level])",
    )
    parser.add_argument(
        "--n_ctx",
        type=int,
        default=None,
        help="Optional context window override (defaults to LEVEL_N_CTX[level])",
    )
    parser.add_argument(
        "--mode",
        default="binary",
        choices=["binary", "structured"],
        help="'binary' uses CLASSIFICATION_GRAMMAR (exact baseline match); 'structured' evaluates 3-line root cause output",
    )
    args = parser.parse_args()

    model_key = args.model_key
    level = args.level
    gguf_path = args.gguf_path or resolve_gguf_path(model_key, level)
    dataset_path = args.dataset_path or LEVEL_TEST_DATASETS[level]
    n_ctx = args.n_ctx or LEVEL_N_CTX[level]

    level_suffix = "" if level == "base" else f"-{level}"
    run_tag = f"finetuned_{args.mode}_llamacpp"
    ft_model_label = (
        f"{model_key}{level_suffix}-ft"
        if args.mode == "binary"
        else f"{model_key}{level_suffix}-ft-structured"
    )

    setup_file_logging(ft_model_label, run_tag)

    print("=====================================================")
    print(f"    FINE-TUNED EVALUATION (llama.cpp): {ft_model_label}")
    print(f"    Level: {level} | n_ctx: {n_ctx}")
    print("=====================================================")

    if not os.path.exists(dataset_path):
        print(f"[-] Error: Test dataset not found at '{dataset_path}'")
        sys.exit(1)
    if not os.path.exists(gguf_path):
        print(f"[-] Error: Fine-tuned GGUF not found at '{gguf_path}'")
        sys.exit(1)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(
        config.BASE_BENCHMARK_DIR, f"run_{ft_model_label}_{run_tag}_{timestamp}"
    )
    os.makedirs(run_output_dir, exist_ok=True)

    predictions_log_path = os.path.join(run_output_dir, "predictions_log.jsonl")
    scorecard_summary_path = os.path.join(run_output_dir, "scorecard_summary.json")

    test_records = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_records.append(json.loads(line))
    print(f"[*] Loaded {len(test_records):,} test records from {dataset_path}")
    print(f"[*] Loading local fine-tuned GGUF: {gguf_path}")

    llm = Llama(
        model_path=gguf_path,
        n_gpu_layers=config.N_GPU_LAYERS,
        n_ctx=n_ctx,
        verbose=False,
    )

    if args.mode == "binary":
        grammar = LlamaGrammar.from_string(config.CLASSIFICATION_GRAMMAR)
        max_tokens = config.MAX_TOKENS
        stop_seqs = ["\n"]
    else:
        grammar = None
        max_tokens = 160
        stop_seqs = ["<|im_end|>", "<|eot_id|>", "</s>"]

    detailed_logs = []
    category_counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    overall_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    subcat_exact_matches = 0

    total_prompt_tokens = 0
    total_completion_tokens = 0
    parsing_error_count = 0
    start_time = time.time()

    pbar = tqdm(
        enumerate(test_records),
        total=len(test_records),
        desc=f"{ft_model_label}",
        unit="sample",
        file=sys.stderr,
        dynamic_ncols=True,
    )

    for idx, rec in pbar:
        messages = rec.get("messages", [])
        prompt_text = ""
        for m in messages:
            if m["role"] == "system":
                prompt_text += f"System: {m['content']}\n\n"
            elif m["role"] == "user":
                prompt_text += f"User: {m['content']}\n\nAssistant:"
        if not prompt_text:
            prompt_text = f"Analyze this Python test function for flakiness and output either flaky or non_flaky:\n\n{rec.get('code', '')}\n\nAssistant:"

        response = llm(
            prompt=prompt_text,
            max_tokens=max_tokens,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            grammar=grammar,
            stop=stop_seqs,
        )

        generated_text = response["choices"][0]["text"]
        prompt_tokens = response["usage"]["prompt_tokens"]
        completion_tokens = response["usage"]["completion_tokens"]
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens

        ground_truth = rec.get("label", "non_flaky").lower()
        sub_category = rec.get("metadata", {}).get("sub_category", "General Flakiness")
        if ground_truth == "non_flaky":
            sub_category = "None (Deterministic)"

        pred_label, parsing_error = parse_model_prediction(generated_text)
        if parsing_error:
            parsing_error_count += 1

        pred_sub_cat = extract_predicted_sub_category(generated_text) if args.mode == "structured" else "N/A"
        if args.mode == "structured" and pred_sub_cat == sub_category:
            subcat_exact_matches += 1

        is_tp = (ground_truth == "flaky" and pred_label == "flaky")
        is_fp = (ground_truth == "non_flaky" and pred_label == "flaky")
        is_fn = (ground_truth == "flaky" and pred_label == "non_flaky")
        is_tn = (ground_truth == "non_flaky" and pred_label == "non_flaky")

        if is_tp:
            overall_counts["tp"] += 1
            category_counts[sub_category]["tp"] += 1
        elif is_fp:
            overall_counts["fp"] += 1
            category_counts[sub_category]["fp"] += 1
        elif is_fn:
            overall_counts["fn"] += 1
            category_counts[sub_category]["fn"] += 1
        elif is_tn:
            overall_counts["tn"] += 1
            category_counts[sub_category]["tn"] += 1

        # Update live metrics on the progress bar
        live = compute_classification_metrics(
            overall_counts["tp"], overall_counts["fp"], overall_counts["fn"], overall_counts["tn"]
        )
        pbar.set_postfix(F1=f"{live['f1_score']:.3f}", acc=f"{live['accuracy']:.3f}", err=parsing_error_count)

        detailed_logs.append({
            "sample_index": idx,
            "project_url": rec.get("project_url", ""),
            "test_identifier": rec.get("test_identifier", ""),
            "ground_truth": ground_truth,
            "predicted_label": pred_label,
            "sub_category": sub_category,
            "predicted_sub_category": pred_sub_cat,
            "parsing_error": parsing_error,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "raw_output": generated_text,
        })

    pbar.close()
    total_batch_latency = time.time() - start_time

    with open(predictions_log_path, "w", encoding="utf-8") as f:
        for log in detailed_logs:
            f.write(json.dumps(log) + "\n")

    overall_metrics = compute_classification_metrics(
        overall_counts["tp"], overall_counts["fp"], overall_counts["fn"], overall_counts["tn"]
    )
    disaggregated_category_metrics = {
        cat_name: compute_classification_metrics(c["tp"], c["fp"], c["fn"], c["tn"])
        for cat_name, c in category_counts.items()
    }
    avg_latency_per_sample = total_batch_latency / len(test_records) if test_records else 0.0

    summary_scorecard = {
        "model_name": gguf_path,
        "model_key": ft_model_label,
        "base_model_key": model_key,
        "context_level": level,
        "dataset_path": dataset_path,
        "n_ctx": n_ctx,
        "run_tag": run_tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_samples": len(test_records),
        "parsing_errors": parsing_error_count,
        "sub_category_exact_match_accuracy": round(subcat_exact_matches / len(test_records), 4)
        if args.mode == "structured" and test_records
        else None,
        "operational_metrics": {
            "total_inference_time_sec": round(total_batch_latency, 2),
            "avg_latency_per_sample_sec": round(avg_latency_per_sample, 4),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens_consumed": total_prompt_tokens + total_completion_tokens,
            "avg_tokens_per_sample": round((total_prompt_tokens + total_completion_tokens) / len(test_records), 2)
            if test_records else 0.0,
        },
        "overall_classification_metrics": overall_metrics,
        "disaggregated_sub_category_metrics": disaggregated_category_metrics,
    }

    with open(scorecard_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_scorecard, f, indent=2)

    print("\n====================================================")
    print("      FINE-TUNED EVALUATION (llama.cpp) COMPLETE    ")
    print("====================================================")
    print(f" Model Label    : {ft_model_label}")
    print(f" Context Level  : {level} (n_ctx={n_ctx})")
    print(f" Dataset        : {dataset_path}")
    print(f" Saved Results  : {run_output_dir}")
    print(f" Overall F1     : {overall_metrics['f1_score']}")
    print(f" Precision      : {overall_metrics['precision']}")
    print(f" Recall         : {overall_metrics['recall']}")
    print(f" Accuracy       : {overall_metrics['accuracy']}")
    print(f" Total Time     : {round(total_batch_latency, 2)}s (Avg {round(avg_latency_per_sample, 3)}s/sample)")
    print(f" Parsing Errors : {parsing_error_count} / {len(test_records)}")
    print("====================================================\n")


if __name__ == "__main__":
    main()