# Creating Expanded level2 and level4 datasets

## This script expands an existing dataset of isolated Python test functions by fetching their full original source files from GitHub, masking potential label-leaking hints, and appending surrounding code context to each prompt.
Run build_context_datasets.py to create the expanded context dataset for level2 and level4.

NOTE: Dataset .jsonl files can be large so they are not uploaded to Github. Re-create them by following these steps below.

## Overview

* **Source Retrieval & Caching:** Downloads original test files from GitHub using repository URLs, commit SHAs, and file paths stored in the dataset metadata. Files are cached locally in `source_cache/` to support offline reruns and avoid redundant network requests.
* **Leakage Masking:** Scans surrounding code for decorators (e.g., `@flaky`, `@pytest.mark.rerun`), comments mentioning flakiness/nondeterminism, and identifier/code mentions of "flaky" to prevent data leakage before building context.
* **Multi-Level Context Generation:**
  * **Level 2 (Dependency Context):** Uses Python's `ast` module to extract only relevant surrounding code that the target test depends on (imports, module/class assignments, lifecycle methods like `setUp`/`tearDown`, `autouse` fixtures, and referenced helper functions/classes).
  * **Level 4 (Full File Context):** Appends the entire masked test file (intelligently truncated around the file header and the target test function if it exceeds character limits).
* **Reporting & Cost Estimation:** Outputs expanded JSONL datasets into `level2/` and `level4/` directories alongside a `build_report.json` summarizing context statistics, masking counts, and estimated API token costs for downstream LLM evaluation.

## Prerequisites

* Python 3.9+ (uses only the Python standard library; no third-party packages required).
* Input dataset files (`dataset_train.jsonl`, `dataset_val.jsonl`, `dataset_test.jsonl`) located in `../empirical_test_dataset/` (or specified via `--source-dir`).
* *(Optional)* A `GITHUB_TOKEN` environment variable (or defined in a `.env` file in the repository root) to avoid GitHub API rate limits when fetching uncached files.

## How to Run
### Basic Usage (Default)

By default, the script processes only the `test` split for both `level 2` and `level 4`:

```bash
python build_context.py
```

*(Replace `build_context.py` with whatever filename you saved this script under).*

### Common CLI Examples

**Process all splits (`train`, `val`, and `test`):**

```bash
python build_context.py --splits train val test
```

**Dry run on the first 20 records:**

```bash
python build_context.py --limit 20
```

**Run completely offline using previously cached source files:**

```bash
python build_context.py --offline
```

**Build only Level 2 context with custom character limits and worker threads:**

```bash
python build_context.py --levels 2 --level2-max-chars 15000 --workers 16
```

## CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--splits` | `test` | Dataset splits to process (`train`, `val`, `test`). |
| `--levels` | `2 4` | Context levels to generate (`2` for dependencies, `4` for full file). |
| `--source-dir` | `../empirical_test_dataset` | Directory containing the base `dataset_<split>.jsonl` files. |
| `--out-dir` | Current script directory | Output directory where `level2/`, `level4/`, and `build_report.json` are saved. |
| `--cache-dir` | `./source_cache` | Directory used to cache downloaded GitHub source files. |
| `--level2-max-chars` | `12000` | Maximum character budget for Level 2 dependency context. |
| `--level4-max-chars` | `40000` | Maximum character budget for Level 4 full-file context. |
| `--workers` | `8` | Number of concurrent threads for fetching GitHub files. |
| `--offline` | `False` | Flag to disable network requests and rely solely on cached files. |
| `--limit` | `None` | Limit processing to the first $N$ records per split (useful for testing). |
