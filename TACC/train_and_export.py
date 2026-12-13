import argparse
import datetime
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
import numpy as np
import torch
import unsloth
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import TrainerCallback
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTConfig, SFTTrainer


# ==============================================================================
# USER CONFIGURATION (ADJUST ALL PARAMETERS IN THIS ONE SECTION)
# ==============================================================================
# Options: "qwen2.5-7b" | "qwen3.5-9b" | "llama3.1-8b" | "mistral-7b"
DEFAULT_SELECTED_MODEL = "qwen2.5-7b"

# Optional: Set path to an interrupted run folder to resume from latest checkpoint
DEFAULT_RESUME_DIR = None

# Smoke Test Toggle (or pass --smoke_test via sbatch without editing this file)
DEFAULT_SMOKE_TEST = False
SMOKE_TEST_TRAIN_SAMPLES = 32
SMOKE_TEST_VAL_SAMPLES = 8
SMOKE_TEST_MAX_STEPS = 5

MODEL_REGISTRY = {
    "qwen2.5-7b": {
        "model_id": "unsloth/Qwen2.5-7B-Instruct",
        "chat_template": "qwen-2.5",
        "instruction_part": "<|im_start|>user\n",
        "response_part": "<|im_start|>assistant\n",
        "disable_thinking": False,
    },
    "qwen3.5-9b": {
        "model_id": "unsloth/Qwen3.5-9B",
        "chat_template": "native",
        "instruction_part": "<|im_start|>user\n",
        "response_part": "<|im_start|>assistant\n",
        "disable_thinking": True,
    },
    "llama3.1-8b": {
        "model_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "chat_template": "llama-3.1",
        "instruction_part": "<|start_header_id|>user<|end_header_id|>\n\n",
        "response_part": "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "disable_thinking": False,
    },
    "mistral-7b": {
        "model_id": "unsloth/mistral-7b-instruct-v0.3",
        "chat_template": "mistral",
        "instruction_part": "[INST] ",
        "response_part": "[/INST]",
        "disable_thinking": False,
    },
}

# Storage Paths
WORK_DIR = os.environ.get("WORK", ".")
SCRATCH_DIR = os.environ.get("SCRATCH", "/tmp")
TRAIN_FILE = os.path.join(WORK_DIR, "flaky_llm/data/dataset_train.jsonl")
VAL_FILE = os.path.join(WORK_DIR, "flaky_llm/data/dataset_val.jsonl")
OUTPUT_ROOT = os.path.join(WORK_DIR, "flaky_llm/outputs")
LLAMA_CPP_DIR = os.path.join(WORK_DIR, "llama.cpp")

# QLoRA & Context Parameters (identical across all 4 models)
MAX_SEQ_LENGTH = 16384
LOAD_IN_4BIT = True
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Training & Checkpoint Hyperparameters
NUM_EPOCHS = 3
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8   # Effective batch size = 16
PER_DEVICE_EVAL_BATCH_SIZE = 1
EVAL_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
LR_SCHEDULER_TYPE = "cosine"
OPTIMIZER = "adamw_8bit"
LOGGING_STEPS = 10
SAVE_STEPS = 100                  # Evaluates & saves checkpoint every 100 steps
SAVE_TOTAL_LIMIT = 2              # Keeps best checkpoint + latest checkpoint
LOAD_BEST_MODEL_AT_END = True     # Reloads lowest eval_loss checkpoint before export
SEED = 3407

# Output & Export Toggles
SAVE_LORA_ADAPTER = True
SAVE_FULL_MERGED_MODEL = True     # Keeps full 16-bit model in $WORK
SAVE_GGUF_MODEL = True
GGUF_QUANT_TYPE = "Q4_K_M"        # Matches your baseline quantization
# ==============================================================================


class SaveTimerCallback(TrainerCallback):
    """Persists cumulative fine-tuning seconds whenever a checkpoint is saved."""
    def __init__(self, timer_path: str, prior_sec: float = 0.0):
        self.timer_path = timer_path
        self.prior_sec = prior_sec
        self.session_start = time.time()

    def on_save(self, args, state, control, **kwargs):
        elapsed = self.prior_sec + (time.time() - self.session_start)
        with open(self.timer_path, "w") as f:
            json.dump({"accumulated_train_sec": round(elapsed, 2)}, f)


def find_latest_checkpoint(checkpoints_dir: str):
    if not os.path.isdir(checkpoints_dir):
        return None
    ckpts = []
    for path in glob.glob(os.path.join(checkpoints_dir, "checkpoint-*")):
        base = os.path.basename(path)
        parts = base.split("-")
        if len(parts) == 2 and parts[1].isdigit() and os.path.isdir(path):
            ckpts.append((int(parts[1]), path))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def get_path_size_gb(path: str) -> float:
    if not path or not os.path.exists(path):
        return 0.0
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 1e9, 3)
    total_bytes = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root, fname)
            if os.path.isfile(fpath):
                total_bytes += os.path.getsize(fpath)
    return round(total_bytes / 1e9, 3)


def compute_split_audit(raw_ds, formatted_texts, tokenizer, max_seq_length: int):
    projects = set()
    label_counts = Counter()
    subcat_counts = Counter()

    for row in raw_ds:
        p_url = row.get("project_url")
        if p_url:
            projects.add(p_url)
        lbl = str(row.get("label", "unknown")).lower()
        label_counts[lbl] += 1
        meta = row.get("metadata") or {}
        subcat = meta.get("sub_category", "Unknown")
        subcat_counts[subcat] += 1

    lengths = [
        len(tokenizer(txt, add_special_tokens=False)["input_ids"])
        for txt in formatted_texts
    ]
    arr = np.array(lengths, dtype=np.int64) if lengths else np.array([0], dtype=np.int64)
    exceeding = int(np.sum(arr > max_seq_length))

    return {
        "num_records": len(raw_ds),
        "unique_repositories": len(projects),
        "label_distribution": dict(label_counts),
        "sub_category_distribution": dict(subcat_counts),
        "token_length_stats": {
            "min": int(np.min(arr)),
            "median": float(np.median(arr)),
            "mean": round(float(np.mean(arr)), 1),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": int(np.max(arr)),
            "exceeding_max_seq_length": exceeding,
            "truncation_rate_percent": round(100.0 * exceeding / max(len(arr), 1), 4),
        },
    }


def save_loss_curves_plot(log_history, out_path: str, model_key: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[{model_key}] matplotlib not installed; skipping loss_curves.png", flush=True)
        return None

    train_steps = [x["step"] for x in log_history if "loss" in x and "step" in x]
    train_losses = [x["loss"] for x in log_history if "loss" in x and "step" in x]
    eval_steps = [x["step"] for x in log_history if "eval_loss" in x and "step" in x]
    eval_losses = [x["eval_loss"] for x in log_history if "eval_loss" in x and "step" in x]

    if not train_steps:
        return None

    plt.figure(figsize=(9, 5))
    plt.plot(train_steps, train_losses, label="Training Loss", linewidth=1.8, alpha=0.85)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", marker="o", linewidth=2.2)
    plt.title(f"QLoRA Training & Validation Loss Convergence ({model_key})", fontsize=13, fontweight="bold")
    plt.xlabel("Optimizer Step", fontsize=11)
    plt.ylabel("Cross-Entropy Loss", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def build_formatter(tokenizer, disable_thinking=False):
    def apply_template(convo):
        if disable_thinking:
            try:
                return tokenizer.apply_chat_template(
                    convo,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                pass
        return tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        )

    def format_batch(examples):
        texts = []
        if "messages" in examples:
            for convo in examples["messages"]:
                texts.append(apply_template(convo))
        else:
            instructions = examples["instruction"]
            inputs = examples.get("input", [""] * len(instructions))
            outputs = examples["output"]
            for inst, inp, out in zip(instructions, inputs, outputs):
                user_msg = f"{inst}\n\n{inp}".strip() if inp else inst
                convo = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": out},
                ]
                texts.append(apply_template(convo))
        return {"text": texts}

    return format_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_key",
        default=DEFAULT_SELECTED_MODEL,
        choices=MODEL_REGISTRY.keys(),
        help="Model key from MODEL_REGISTRY to fine-tune",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        default=DEFAULT_SMOKE_TEST,
        help="Run a 5-step end-to-end test on a small data slice",
    )
    parser.add_argument(
        "--resume_dir",
        default=DEFAULT_RESUME_DIR,
        help="Path to a previous run directory to resume from its latest checkpoint",
    )
    parser.add_argument(
        "--level",
        default=None,
        help="Dataset subdirectory under flaky_llm/data/ (e.g. level2, level4)",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=MAX_SEQ_LENGTH,
        help="Override MAX_SEQ_LENGTH",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=PER_DEVICE_TRAIN_BATCH_SIZE,
        help="Override PER_DEVICE_TRAIN_BATCH_SIZE",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=GRADIENT_ACCUMULATION_STEPS,
        help="Override GRADIENT_ACCUMULATION_STEPS",
    )
    args = parser.parse_args()

    model_key = args.model_key
    dataset_level = args.level
    is_smoke = args.smoke_test
    max_seq_length = args.max_seq_length
    train_batch_size = args.batch_size
    grad_accum_steps = args.grad_accum
    cfg = MODEL_REGISTRY[model_key]
    job_tag = os.environ.get(
        "SLURM_JOB_ID", datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    data_dir = (
        os.path.join(WORK_DIR, "flaky_llm/data", dataset_level)
        if dataset_level
        else os.path.join(WORK_DIR, "flaky_llm/data")
    )
    train_file = os.path.join(data_dir, "dataset_train.jsonl")
    val_file = os.path.join(data_dir, "dataset_val.jsonl")
    output_base = os.path.join(OUTPUT_ROOT, dataset_level) if dataset_level else OUTPUT_ROOT

    latest_ckpt = None
    prior_train_sec = 0.0
    if args.resume_dir:
        run_dir = os.path.abspath(args.resume_dir)
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"Requested --resume_dir does not exist: {run_dir}")
        run_folder_name = os.path.basename(run_dir)
        latest_ckpt = find_latest_checkpoint(os.path.join(run_dir, "checkpoints"))
        timer_file = os.path.join(run_dir, "train_timer.json")
        if os.path.exists(timer_file):
            with open(timer_file, "r") as f:
                prior_train_sec = float(json.load(f).get("accumulated_train_sec", 0.0))
        print(f"[{run_folder_name}] Resuming in existing directory. Latest checkpoint: {latest_ckpt}", flush=True)
    else:
        level_tag = f"_{dataset_level}" if dataset_level else ""
        prefix = f"{model_key}{level_tag}_SMOKETEST" if is_smoke else f"{model_key}{level_tag}"
        run_folder_name = f"{prefix}_job{job_tag}"
        run_dir = os.path.join(output_base, run_folder_name)
        os.makedirs(run_dir, exist_ok=True)

    t_pipeline_start = time.time()

    # 1. Resolve exact local snapshot directory in $WORK/hf_cache so merging is 100% offline
    t0 = time.time()
    local_model_path = snapshot_download(cfg["model_id"], local_files_only=True)
    print(f"[{run_folder_name}] Loading {cfg['model_id']} from local snapshot: {local_model_path}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=local_model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=LOAD_IN_4BIT,
        local_files_only=True,
    )
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    load_time_sec = round(time.time() - t0, 2)

    # 2. Attach QLoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    trainable_params, total_params = model.get_nb_trainable_parameters()
    trainable_pct = round(100.0 * trainable_params / total_params, 4)

    if cfg["chat_template"] != "native":
        tokenizer = get_chat_template(tokenizer, chat_template=cfg["chat_template"])

    # 3. Load, format, and audit train & validation splits
    formatter = build_formatter(tokenizer, disable_thinking=cfg["disable_thinking"])
    raw_train = load_dataset("json", data_files=train_file, split="train")
    raw_val = load_dataset("json", data_files=val_file, split="train")

    if is_smoke:
        raw_train = raw_train.select(range(min(SMOKE_TEST_TRAIN_SAMPLES, len(raw_train))))
        raw_val = raw_val.select(range(min(SMOKE_TEST_VAL_SAMPLES, len(raw_val))))
        print(f"[{run_folder_name}] SMOKE TEST MODE: {len(raw_train)} train / {len(raw_val)} val rows, {SMOKE_TEST_MAX_STEPS} steps", flush=True)

    train_ds = raw_train.map(
        formatter, batched=True, remove_columns=raw_train.column_names
    )
    val_ds = raw_val.map(
        formatter, batched=True, remove_columns=raw_val.column_names
    )

    print(f"[{run_folder_name}] Running dataset & tokenizer length audit...", flush=True)
    dataset_stats = {
        "model_key": model_key,
        "dataset_level": dataset_level or "default",
        "max_seq_length": max_seq_length,
        "train_split": compute_split_audit(raw_train, train_ds["text"], tokenizer, max_seq_length),
        "val_split": compute_split_audit(raw_val, val_ds["text"], tokenizer, max_seq_length),
    }
    stats_path = os.path.join(run_dir, "dataset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(dataset_stats, f, indent=2)

    effective_eval_steps = SMOKE_TEST_MAX_STEPS if is_smoke else SAVE_STEPS
    effective_save_steps = SMOKE_TEST_MAX_STEPS if is_smoke else SAVE_STEPS

    config_snapshot = {
        "run_folder": run_folder_name,
        "dataset_level": dataset_level or "default",
        "smoke_test": is_smoke,
        "resumed_from_checkpoint": latest_ckpt,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "interactive"),
        "model_key": model_key,
        "model_id": cfg["model_id"],
        "local_snapshot_path": local_model_path,
        "chat_template": cfg["chat_template"],
        "train_file": train_file,
        "val_file": val_file,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "max_seq_length": max_seq_length,
        "load_in_4bit": LOAD_IN_4BIT,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": LORA_TARGET_MODULES,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_percent": trainable_pct,
        },
        "hyperparameters": {
            "num_epochs": NUM_EPOCHS if not is_smoke else None,
            "max_steps": SMOKE_TEST_MAX_STEPS if is_smoke else -1,
            "per_device_train_batch_size": train_batch_size,
            "gradient_accumulation_steps": grad_accum_steps,
            "effective_batch_size": train_batch_size * grad_accum_steps,
            "per_device_eval_batch_size": PER_DEVICE_EVAL_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "lr_scheduler_type": LR_SCHEDULER_TYPE,
            "optimizer": OPTIMIZER,
            "eval_steps": effective_eval_steps,
            "save_steps": effective_save_steps,
            "save_total_limit": SAVE_TOTAL_LIMIT,
            "load_best_model_at_end": LOAD_BEST_MODEL_AT_END,
            "seed": SEED,
        },
        "environment": {
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "torch_version": torch.__version__,
            "unsloth_version": unsloth.__version__,
        },
    }
    with open(os.path.join(run_dir, "config_used.json"), "w") as f:
        json.dump(config_snapshot, f, indent=2)

    # 4. Configure SFTTrainer with aligned eval/save checkpoints & best-model selection
    timer_callback = SaveTimerCallback(
        timer_path=os.path.join(run_dir, "train_timer.json"),
        prior_sec=prior_train_sec,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=1,
        packing=False,
        callbacks=[timer_callback],
        args=SFTConfig(
            output_dir=os.path.join(run_dir, "checkpoints"),
            per_device_train_batch_size=train_batch_size,
            gradient_accumulation_steps=grad_accum_steps,
            per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
            eval_accumulation_steps=EVAL_ACCUMULATION_STEPS,
            eval_strategy="steps",
            eval_steps=effective_eval_steps,
            save_strategy="steps",
            save_steps=effective_save_steps,
            save_total_limit=SAVE_TOTAL_LIMIT,
            load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            warmup_ratio=WARMUP_RATIO,
            num_train_epochs=NUM_EPOCHS,
            max_steps=SMOKE_TEST_MAX_STEPS if is_smoke else -1,
            learning_rate=LEARNING_RATE,
            bf16=True,
            bf16_full_eval=True,
            logging_steps=1 if is_smoke else LOGGING_STEPS,
            optim=OPTIMIZER,
            weight_decay=WEIGHT_DECAY,
            lr_scheduler_type=LR_SCHEDULER_TYPE,
            seed=SEED,
            report_to="none",
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part=cfg["instruction_part"],
        response_part=cfg["response_part"],
    )

    # 5. Fine-tune and record timing + VRAM
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.time()
    print(f"[{run_folder_name}] Starting QLoRA fine-tuning (resume={latest_ckpt})...", flush=True)
    train_output = trainer.train(resume_from_checkpoint=latest_ckpt)
    train_time_sec = round(prior_train_sec + (time.time() - t_train_start), 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else 0.0
    )

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    loss_plot_path = save_loss_curves_plot(
        trainer.state.log_history,
        os.path.join(run_dir, "loss_curves.png"),
        model_key,
    )

    # 6. Save LoRA adapter
    adapter_dir = os.path.join(run_dir, "lora_adapter")
    if SAVE_LORA_ADAPTER:
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

    # 7. Save full merged 16-bit model and quantized GGUF
    merged_dir = (
        os.path.join(run_dir, "merged_16bit")
        if SAVE_FULL_MERGED_MODEL
        else os.path.join(SCRATCH_DIR, f"tmp_merged_{run_folder_name}")
    )
    merge_time_sec = 0.0
    gguf_export_time_sec = 0.0
    q4_gguf_path = None

    if SAVE_FULL_MERGED_MODEL or SAVE_GGUF_MODEL:
        t_merge = time.time()
        print(f"[{run_folder_name}] Merging LoRA weights to 16-bit ({merged_dir})...", flush=True)
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        merge_time_sec = round(time.time() - t_merge, 2)

    if SAVE_GGUF_MODEL:
        t_gguf = time.time()
        f16_gguf = os.path.join(SCRATCH_DIR, f"{run_folder_name}-f16.gguf")
        gguf_stem = f"{model_key}-{dataset_level}" if dataset_level else model_key
        q4_gguf_path = os.path.join(run_dir, f"{gguf_stem}-{GGUF_QUANT_TYPE}.gguf")

        print(f"[{run_folder_name}] Converting merged model to F16 GGUF...", flush=True)
        subprocess.run(
            [
                sys.executable,
                os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py"),
                merged_dir,
                "--outfile", f16_gguf,
                "--outtype", "f16",
            ],
            check=True,
        )

        print(f"[{run_folder_name}] Quantizing to {GGUF_QUANT_TYPE}...", flush=True)
        subprocess.run(
            [
                os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize"),
                f16_gguf,
                q4_gguf_path,
                GGUF_QUANT_TYPE,
            ],
            check=True,
        )

        if os.path.exists(f16_gguf):
            os.remove(f16_gguf)
        if not SAVE_FULL_MERGED_MODEL:
            shutil.rmtree(merged_dir, ignore_errors=True)
        gguf_export_time_sec = round(time.time() - t_gguf, 2)

    # 8. Save consolidated report summary
    train_logs = [x for x in trainer.state.log_history if "loss" in x]
    eval_logs = [x for x in trainer.state.log_history if "eval_loss" in x]
    final_eval_loss = eval_logs[-1]["eval_loss"] if eval_logs else None
    best_eval_loss = trainer.state.best_metric if trainer.state.best_metric is not None else final_eval_loss
    best_ckpt = trainer.state.best_model_checkpoint

    merged_size_gb = get_path_size_gb(merged_dir) if SAVE_FULL_MERGED_MODEL else 0.0
    gguf_size_gb = get_path_size_gb(q4_gguf_path) if SAVE_GGUF_MODEL else 0.0

    run_summary = {
        "run_folder": run_folder_name,
        "dataset_level": dataset_level or "default",
        "smoke_test": is_smoke,
        "resumed_from_checkpoint": latest_ckpt,
        "model_key": model_key,
        "model_id": cfg["model_id"],
        "timing_seconds": {
            "model_load_sec": load_time_sec,
            "fine_tune_sec": train_time_sec,
            "fine_tune_minutes": round(train_time_sec / 60.0, 2),
            "merge_16bit_sec": merge_time_sec,
            "gguf_export_sec": gguf_export_time_sec,
            "total_pipeline_minutes": round((time.time() - t_pipeline_start) / 60.0, 2),
        },
        "training_metrics": {
            "initial_train_loss": train_logs[0]["loss"] if train_logs else None,
            "final_train_loss": train_logs[-1]["loss"] if train_logs else None,
            "final_eval_loss": final_eval_loss,
            "best_eval_loss": round(float(best_eval_loss), 6) if best_eval_loss is not None else None,
            "best_eval_perplexity": round(math.exp(float(best_eval_loss)), 4) if best_eval_loss is not None else None,
            "best_checkpoint": best_ckpt,
            "train_samples_per_second": train_output.metrics.get("train_samples_per_second"),
            "total_steps": trainer.state.global_step,
            "peak_gpu_vram_gb": peak_vram_gb,
        },
        "model_footprint_gb": {
            "merged_16bit_gb": merged_size_gb,
            "quantized_gguf_gb": gguf_size_gb,
            "compression_ratio": round(merged_size_gb / gguf_size_gb, 2) if gguf_size_gb > 0 else None,
        },
        "dataset_audit_summary": {
            "train_records": dataset_stats["train_split"]["num_records"],
            "train_max_tokens": dataset_stats["train_split"]["token_length_stats"]["max"],
            "train_truncated": dataset_stats["train_split"]["token_length_stats"]["exceeding_max_seq_length"],
            "val_records": dataset_stats["val_split"]["num_records"],
            "val_max_tokens": dataset_stats["val_split"]["token_length_stats"]["max"],
            "val_truncated": dataset_stats["val_split"]["token_length_stats"]["exceeding_max_seq_length"],
        },
        "saved_artifacts": {
            "config": os.path.join(run_dir, "config_used.json"),
            "dataset_stats": stats_path,
            "metrics_history": os.path.join(run_dir, "metrics.json"),
            "loss_curves_plot": loss_plot_path,
            "lora_adapter": adapter_dir if SAVE_LORA_ADAPTER else None,
            "full_merged_model": merged_dir if SAVE_FULL_MERGED_MODEL else None,
            "quantized_gguf": q4_gguf_path,
        },
    }

    with open(os.path.join(run_dir, "run_summary.json"), "w") as f:
        json.dump(run_summary, f, indent=2)

    print(json.dumps(run_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
