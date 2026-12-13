# Fine-tuning on TACC

After you have created your base empirical dataset, level2, and level4 datasets, SCP them over to TACC and run this slurm script to submit your job for fine-tuning.

```bash
#!/bin/bash
#SBATCH -J flaky_finetune
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --mail-user=[UPDATE WITH YOUR EMAIL]
#SBATCH --mail-type=all
#SBATCH -A [PROJECT CODE TO CHARGE]

# ==============================================================================
# SELECT ONE MODEL TO FINE-TUNE:
# Options: "qwen2.5-7b" | "qwen3.5-9b" | "llama3.1-8b" | "mistral-7b"
# ==============================================================================
SELECTED_MODEL="${1:-qwen2.5-7b}"
shift || true

module purge
module load cuda/12.8
unset PYTHONPATH
unset LD_PRELOAD
export XALT_EXECUTABLE_TRACKING=0

export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$WORK/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UNSLOTH_DISABLE_AUTO_UPDATES=1
export UNSLOTH_STUDIO_DISABLED=1
export TOKENIZERS_PARALLELISM=false

export TRITON_CACHE_DIR="$SCRATCH/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/torchinductor_cache"
export XDG_CACHE_HOME="$SCRATCH/.cache"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate unsloth_env

echo "Launching fine-tuning run for: $SELECTED_MODEL $* (Job ID: $SLURM_JOB_ID)"
python -u "$WORK/flaky_llm/train_and_export.py" --model_key "$SELECTED_MODEL" "$@"****
```
