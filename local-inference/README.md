# Local Model Inference
Once your models have finished fine-tuning on TACC, make sure you download their new .GGUF files and store them locally.

Run this locally in Windows WSL command line to inference each model on RTX 5070ti. Ensure you have setup and activated the necessary Conda environment as well.
```bash
MODELS=(qwen2.5-7b llama3.1-8b mistral-7b)
LEVELS=(level2 level4)

TOTAL=$(( ${#MODELS[@]} * ${#LEVELS[@]} ))
CURRENT=0
START_ALL=$(date +%s)

for lvl in "${LEVELS[@]}"; do
  for m in "${MODELS[@]}"; do
    CURRENT=$((CURRENT + 1))
    RUN_START=$(date +%s)
    echo ""
    echo ">>> [$CURRENT/$TOTAL] Evaluating model=$m | level=$lvl | mode=binary"

    python run_finetuned_evaluation_llamacpp.py \
      --model_key "$m" \
      --level "$lvl" \
      --mode binary

    RUN_END=$(date +%s)
    ELAPSED=$((RUN_END - RUN_START))
    AVG=$(( (RUN_END - START_ALL) / CURRENT ))
    ETA=$(( AVG * (TOTAL - CURRENT) ))
    echo ">>> Finished [$CURRENT/$TOTAL] in ${ELAPSED}s | Est. remaining: ~$((ETA / 60))m $((ETA % 60))s"
  done
done
```

After running the inference on your local RTX 5070Ti, you should get a folder `final_runs` containing `run_<model-name>-<level>-ft_finetuned_binary_llamacpp_<timestamp>`. Pass this file path to `plot_flakyslm_paper_figures.py'.

Generate your figures using `plot_flakyslm_paper_figures.py` .

```python
python plot_flakyslm_paper_figures.py --input_dir /Users/user/.../.../final_runs --output_dir <specify an output directory>
```

Expected Output:
```
[OK] Loaded 16 runs across 4 conditions from /Users/user/.../.../final_runs
[OK] Saved PNGs, SVGs, CSV, and LaTeX table to:
     /Users/user/.../.../outputs/flakyslm_figs_20261212_013525
```
