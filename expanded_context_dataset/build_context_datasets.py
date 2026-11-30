import argparse
import ast
import io
import json
import os
import re
import statistics
import sys
import time
import tokenize
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_SOURCE_DIR = REPO_ROOT / "empirical_test_dataset"
DEFAULT_CACHE_DIR = HERE / "source_cache"
SPLITS = ("train", "val", "test")
LEVELS = (2, 4)

LIFECYCLE_METHODS = {
    "setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp", "asyncTearDown",
    "setup_method", "teardown_method", "setup_class", "teardown_class", "setup", "teardown",
}
MODULE_LIFECYCLE = {"setup_module", "teardown_module", "setup_function", "teardown_function"}

LEAK_DECORATOR_RE = re.compile(r"^(?:[\w.]*\.)?(?:flaky|rerun\w*|retry\w*)\b|^backoff\.", re.I)
LEAK_COMMENT_RE = re.compile(
    r"flak|intermittent|sporadic|non-?determinis|race[ -]?condition|re-?run|unstable"
    r"|sometimes fail|fails? (?:randomly|occasionally|sometimes)", re.I)
LEAK_CODE_RE = re.compile(r"flak(?:y|e|iness|ily)?", re.I)

LEVEL_SUFFIX = {
    2: ("\n\nSurrounding code from the same test file that this test depends on (imports, module-level "
        "state, class setup/teardown, fixtures and helpers). It is provided for context only; classify "
        "the test above.\n\n```python\n{ctx}\n```"),
    4: ("\n\nFull source of the test file that contains this test, provided for context only; classify "
        "the test above.\n\n```python\n{ctx}\n```"),
}

PRICES_PER_MTOK = {"claude-opus-5.5": (4.00, 20.00), "gpt-6-astra": (10.00, 50.00)}


def load_env_file(path=REPO_ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def safe_rel_path(p):
    parts = Path(p).parts
    if not p or Path(p).is_absolute() or ".." in parts:
        return None
    return Path(*parts)


def cache_file(cache_dir, url, sha, rel):
    owner_repo = url.rstrip("/").split("github.com/")[-1].replace("/", "__")
    return cache_dir / owner_repo / sha / rel


def fetch_source(cache_dir, url, sha, path, token, offline):
    rel = safe_rel_path(path)
    if rel is None or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha or ""):
        return None, "unsafe_path"
    target = cache_file(cache_dir, url, sha, rel)
    missing = target.with_name(target.name + ".missing")
    if target.exists():
        return target.read_text(encoding="utf-8", errors="replace"), "cached"
    if missing.exists():
        return None, "http_404"
    if offline:
        return None, "not_cached"
    repo = url.rstrip("/").split("github.com/")[-1]
    raw = f"https://raw.githubusercontent.com/{repo}/{sha}/{rel.as_posix()}"
    headers = {"User-Agent": "FlakySLM-context-builder"}
    if token:
        headers["Authorization"] = f"token {token}"
    delay = 2.0
    for _ in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(raw, headers=headers), timeout=20) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            return text, "fetched"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                target.parent.mkdir(parents=True, exist_ok=True)
                missing.write_text("")
                return None, "http_404"
            if e.code not in (403, 429, 500, 502, 503, 504):
                return None, f"http_{e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(delay)
        delay = min(delay * 2, 60)
    return None, "fetch_error"


def node_start(node):
    decs = getattr(node, "decorator_list", None) or []
    return min([d.lineno for d in decs] + [node.lineno])


def names_used(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def func_args(node):
    a = node.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} - {"self", "cls"}


def is_fixture(node, src):
    return any("fixture" in (ast.get_source_segment(src, d) or "") for d in node.decorator_list)


def is_autouse(node, src):
    return any("autouse=True" in (ast.get_source_segment(src, d) or "").replace(" ", "")
               for d in node.decorator_list)


def assigned_names(node):
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    out = set()
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


MASK_KINDS = ("decorators", "comments", "code_mentions")


def count_masks(marks, included_lines):
    out = dict.fromkeys(MASK_KINDS, 0)
    for ln in included_lines:
        for k, v in marks.get(ln, {}).items():
            out[k] += v
    return out


def mask_leaks(src, tree):
    lines = src.splitlines()
    marks = {}

    def mark(ln, kind, n=1):
        marks.setdefault(ln, dict.fromkeys(MASK_KINDS, 0))[kind] += n

    if tree is not None:
        for node in ast.walk(tree):
            for d in getattr(node, "decorator_list", None) or []:
                seg = (ast.get_source_segment(src, d) or "").strip()
                if LEAK_DECORATOR_RE.search(seg):
                    for ln in range(d.lineno, d.end_lineno + 1):
                        lines[ln - 1] = ""
                    mark(d.lineno, "decorators")
    text = "\n".join(lines) + "\n"
    comment_spots = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and LEAK_COMMENT_RE.search(tok.string):
                comment_spots.append((tok.start[0], tok.start[1]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for i, line in enumerate(lines, 1):
            m = re.search(r"#.*$", line)
            if m and LEAK_COMMENT_RE.search(m.group(0)):
                comment_spots.append((i, m.start()))
    for row, col in comment_spots:
        lines[row - 1] = lines[row - 1][:col] + "# [comment masked]"
        mark(row, "comments")
    for i, line in enumerate(lines):
        code = line.split("# [comment masked]")[0]
        rest = line[len(code):]
        new, n = LEAK_CODE_RE.subn("masked", code)
        if n:
            mark(i + 1, "code_mentions", n)
            lines[i] = new + rest
    return lines, marks


def target_leak_markers(code):
    n = sum(1 for line in code.splitlines()
            if line.strip().startswith("@") and LEAK_DECORATOR_RE.search(line.strip()[1:].strip()))
    n += sum(1 for m in re.finditer(r"#.*$", code, re.M) if LEAK_COMMENT_RE.search(m.group(0)))
    return n


def extract_target_code(user_content):
    m = re.search(r"```python\n(.*)\n```\s*$", user_content, re.S)
    return m.group(1) if m else None


def find_target(tree, lines, classname, funcname, target_code):
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    cands = [n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == funcname]
    if not cands:
        return None, parents, "function_not_found"
    norm = (target_code or "").strip()
    for n in cands:
        if "\n".join(lines[n.lineno - 1:n.end_lineno]).strip() == norm:
            return n, parents, "ok"
    cls = (classname or "").split(".")[-1]
    for n in cands:
        p = parents.get(n)
        if isinstance(p, ast.ClassDef) and p.name == cls:
            return n, parents, "ok_name_match"
    return cands[0], parents, "ok_name_match"


def enclosing_classes(node, parents):
    out = []
    p = parents.get(node)
    while p is not None and not isinstance(p, ast.Module):
        if isinstance(p, ast.ClassDef):
            out.append(p)
        p = parents.get(p)
    return out


def class_header_range(cls):
    first = cls.body[0]
    return node_start(cls), node_start(first) - 1


def build_level2(src, lines, tree, target, parents, max_chars):
    module = tree.body
    mod_funcs, mod_classes, mod_assigns, imports, mod_life = {}, {}, {}, [], []
    for n in module:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mod_funcs[n.name] = n
            if n.name in MODULE_LIFECYCLE:
                mod_life.append(n)
        elif isinstance(n, ast.ClassDef):
            mod_classes[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for name in assigned_names(n):
                mod_assigns.setdefault(name, []).append(n)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            imports.append(n)

    picked = {}
    headers_for = {}

    def add(node, prio, owner_classes=()):
        key = (node_start(node), node.end_lineno)
        if node is target or key in picked and picked[key] <= prio:
            return False
        picked[key] = prio
        headers_for[key] = [class_header_range(c) for c in owner_classes]
        return True

    classes = enclosing_classes(target, parents)
    class_chain = list(classes)
    for c in classes:
        for b in c.bases:
            if isinstance(b, ast.Name) and b.id in mod_classes and mod_classes[b.id] not in class_chain:
                class_chain.append(mod_classes[b.id])

    queue = [(target, 0)]
    for c in class_chain:
        for item in c.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if item.name in LIFECYCLE_METHODS or (is_fixture(item, src) and is_autouse(item, src)):
                    if add(item, 0, enclosing_classes(item, parents)):
                        queue.append((item, 1))
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                if add(item, 0, enclosing_classes(item, parents)):
                    queue.append((item, 1))
    for n in mod_life:
        if add(n, 0):
            queue.append((n, 1))
    for n in mod_funcs.values():
        if is_fixture(n, src) and is_autouse(n, src) and add(n, 0):
            queue.append((n, 1))
    for n in imports:
        add(n, 1)

    class_methods = {}
    for c in class_chain:
        for item in c.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                class_methods.setdefault(item.name, item)

    seen = set()
    while queue:
        node, depth = queue.pop(0)
        if id(node) in seen:
            continue
        seen.add(id(node))
        wanted = names_used(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            wanted |= func_args(node)
        for name in wanted:
            if name in mod_funcs and is_fixture(mod_funcs[name], src):
                if add(mod_funcs[name], 1):
                    queue.append((mod_funcs[name], depth + 1))
            elif name in class_methods and class_methods[name] is not target \
                    and not name.startswith("test"):
                m = class_methods[name]
                prio = 1 if is_fixture(m, src) else 2
                if depth < 3 and add(m, prio, enclosing_classes(m, parents)):
                    queue.append((m, depth + 1))
            elif name in mod_assigns:
                for a in mod_assigns[name]:
                    if add(a, 1):
                        queue.append((a, depth + 1))
            elif name in mod_funcs and not name.startswith("test") and depth < 2:
                if add(mod_funcs[name], 2):
                    queue.append((mod_funcs[name], depth + 1))
            elif name in mod_classes and not name.startswith("Test") and depth < 2:
                if add(mod_classes[name], 2):
                    queue.append((mod_classes[name], depth + 1))

    ranges, used, truncated = {}, 0, False
    for (start, end), prio in sorted(picked.items(), key=lambda kv: (kv[1], kv[0][0])):
        extra = [(s, e) for s, e in headers_for[(start, end)] if (s, e) not in ranges and e >= s]
        cost = sum(len("\n".join(lines[s - 1:e])) + 1 for s, e in [(start, end)] + extra)
        if used + cost > max_chars:
            truncated = True
            continue
        used += cost
        ranges[(start, end)] = None
        for r in extra:
            ranges[r] = None
    if not ranges:
        return "", truncated, set()

    t_start = node_start(target)
    indent = re.match(r"\s*", lines[target.lineno - 1]).group(0)
    marker = (t_start, t_start)
    ranges[marker] = f"{indent}# >>> target test `{target.name}` (shown above) <<<"
    out, last_end, included = [], 0, set()
    for (start, end) in sorted(ranges):
        if last_end and start > last_end + 1:
            gap = lines[last_end:start - 1]
            if all(not g.strip() for g in gap):
                out.append("")
            else:
                pad = re.match(r"\s*", lines[start - 1]).group(0)
                out.append(f"{pad}# ...")
        if (start, end) == marker:
            out.append(ranges[marker])
            last_end = max(last_end, target.end_lineno)
            continue
        if end <= last_end:
            continue
        s = max(start, last_end + 1)
        out.extend(lines[s - 1:end])
        included.update(range(s, end + 1))
        last_end = end
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text).strip("\n")
    return text, truncated, included


def build_level4(lines, target, max_chars):
    text, trunc, included = _build_level4(lines, target, max_chars)
    return re.sub(r"\n{3,}", "\n\n", text), trunc, included


def _build_level4(lines, target, max_chars):
    full = "\n".join(lines).strip("\n")
    if len(full) <= max_chars:
        return full, False, set(range(1, len(lines) + 1))
    head_budget = max_chars // 4
    head, used = [], 0
    for line in lines:
        if used + len(line) + 1 > head_budget:
            break
        head.append(line)
        used += len(line) + 1
    if target is None:
        return ("\n".join(head) + f"\n# ... ({len(lines) - len(head)} lines omitted)", True,
                set(range(1, len(head) + 1)))
    lo, hi = node_start(target) - 1, target.end_lineno
    lo = max(lo, len(head))
    budget = max_chars - used - sum(len(x) + 1 for x in lines[lo:hi])
    while budget > 0 and (lo > len(head) or hi < len(lines)):
        grew = False
        if hi < len(lines) and len(lines[hi]) + 1 <= budget:
            budget -= len(lines[hi]) + 1
            hi += 1
            grew = True
        if lo > len(head) and len(lines[lo - 1]) + 1 <= budget:
            budget -= len(lines[lo - 1]) + 1
            lo -= 1
            grew = True
        if not grew:
            break
    parts = list(head)
    if lo > len(head):
        parts.append(f"# ... ({lo - len(head)} lines omitted)")
    parts.extend(lines[lo:hi])
    if hi < len(lines):
        parts.append(f"# ... ({len(lines) - hi} lines omitted)")
    return "\n".join(parts), True, set(range(1, len(head) + 1)) | set(range(lo + 1, hi + 1))


def build_contexts(src, meta, target_code, levels, max_chars):
    result = {}
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        tree = None
    masked_lines, marks = mask_leaks(src, tree)
    masked_src = "\n".join(masked_lines)
    target, parents, status = None, {}, "parse_error"
    if tree is not None:
        try:
            mtree = ast.parse(masked_src)
        except (SyntaxError, ValueError):
            mtree = None
        if mtree is not None:
            target, parents, status = find_target(mtree, masked_lines, meta.get("test_classname"),
                                                  meta.get("test_funcname"), None)
            orig_target, _, orig_status = find_target(tree, src.splitlines(), meta.get("test_classname"),
                                                      meta.get("test_funcname"), target_code)
            if orig_target is not None:
                same = [n for n in ast.walk(mtree)
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n.lineno == orig_target.lineno and n.name == orig_target.name]
                target, status = (same[0], orig_status) if same else (target, orig_status)
            tree = mtree
        else:
            status = "parse_error_after_mask"
    for level in levels:
        if level == 2:
            if target is None:
                result[2] = ("", False, status, count_masks(marks, ()))
            else:
                ctx, trunc, inc = build_level2(masked_src, masked_lines, tree, target, parents, max_chars[2])
                result[2] = (ctx, trunc, status if ctx else "no_dependencies_found", count_masks(marks, inc))
        elif level == 4:
            ctx, trunc, inc = build_level4(masked_lines, target, max_chars[4])
            st = status if target is not None else ("ok_target_not_located" if status != "parse_error"
                                                    else "ok_unparsed_file")
            result[4] = (ctx, trunc, st, count_masks(marks, inc))
    return result


def expand_record(rec, level, ctx, truncated, status, mask_counts, target_leaks):
    out = json.loads(json.dumps(rec))
    user = next(m for m in out["messages"] if m["role"] == "user")
    if ctx:
        user["content"] = user["content"] + LEVEL_SUFFIX[level].format(ctx=ctx)
    if not ctx and status.startswith("ok"):
        status = "empty_context"
    out["metadata"]["context"] = {
        "level": level,
        "status": status,
        "context_added": bool(ctx),
        "context_chars": len(ctx),
        "truncated": truncated,
        "masked_in_context": mask_counts if ctx else dict.fromkeys(MASK_KINDS, 0),
        "leak_markers_in_original_test": target_leaks,
    }
    return out


def estimate_costs(level_rows, source_rows):
    try:
        sys.path.insert(0, str(REPO_ROOT / "large_model_comparisons"))
        from common import build_messages
    except Exception:
        return None

    def unique_chars(rows):
        seen = {}
        for r in rows:
            system, messages = build_messages(r, "formatted")
            key = messages[-1]["content"]
            seen[key] = len(system) + len(key)
        return sum(seen.values()), len(seen)

    base_chars, n_base = unique_chars(source_rows)
    new_chars, n_new = unique_chars(level_rows)
    ratio = new_chars / base_chars if base_chars else 0.0
    out = {"size_ratio_vs_level1": round(ratio, 3), "unique_prompts": n_new, "models": {}}
    for key, (p_in, p_out) in PRICES_PER_MTOK.items():
        f = REPO_ROOT / "large_model_comparisons" / "results" / f"{key}.json"
        if not f.exists():
            continue
        op = json.loads(f.read_text())["operational"]
        est_in = op["api_input_tokens"] * ratio
        est_out = op["api_output_tokens"]
        out["models"][key] = {
            "est_input_tokens": int(est_in),
            "assumed_output_tokens_from_level1_run": est_out,
            "est_cost_usd_full_test_split": round(est_in * p_in / 1e6 + est_out * p_out / 1e6, 2),
            "est_cost_usd_40_test_pilot": round((est_in * p_in / 1e6 + est_out * p_out / 1e6) * 34 / 1151, 2),
            "level1_input_tokens": op["api_input_tokens"],
        }
    return out


def summarize(rows, source_rows, level, split):
    ctx = [r["metadata"]["context"] for r in rows]
    users = [len(next(m for m in r["messages"] if m["role"] == "user")["content"]) for r in rows]
    base = [len(next(m for m in r["messages"] if m["role"] == "user")["content"]) for r in source_rows]
    statuses = {}
    for c in ctx:
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    by_label = {}
    for r, c in zip(rows, ctx):
        b = by_label.setdefault(r["label"], {"records": 0, "context_added": 0, "decorators": 0,
                                             "comments": 0, "code_mentions": 0,
                                             "records_with_any_masking": 0,
                                             "leak_markers_in_original_test": 0})
        b["records"] += 1
        b["context_added"] += c["context_added"]
        for k in ("decorators", "comments", "code_mentions"):
            b[k] += c["masked_in_context"][k]
        b["records_with_any_masking"] += any(c["masked_in_context"].values())
        b["leak_markers_in_original_test"] += bool(c["leak_markers_in_original_test"])
    est_tokens = [u / 3.2 for u in users]
    summary = {
        "level": level,
        "split": split,
        "records": len(rows),
        "context_added": sum(c["context_added"] for c in ctx),
        "status_counts": dict(sorted(statuses.items())),
        "truncated": sum(c["truncated"] for c in ctx),
        "user_prompt_chars": {
            "level1_mean": round(statistics.mean(base), 1),
            "mean": round(statistics.mean(users), 1),
            "median": statistics.median(users),
            "max": max(users),
        },
        "records_over_3500_est_tokens": sum(t > 3500 for t in est_tokens),
        "leakage_masking_by_label": by_label,
    }
    if split == "test":
        summary["benchmark_cost_estimate"] = estimate_costs(rows, source_rows)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=["test"])
    ap.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=list(LEVELS))
    ap.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--level2-max-chars", type=int, default=12000)
    ap.add_argument("--level4-max-chars", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--offline", action="store_true", help="use only already-downloaded files")
    ap.add_argument("--limit", type=int, default=None, help="first N records per split (dry run)")
    args = ap.parse_args()

    source_dir = Path(args.source_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    if out_dir == source_dir or source_dir in out_dir.parents or out_dir in source_dir.parents:
        sys.exit("[-] --out-dir must be separate from the source dataset folder")

    load_env_file()
    token = os.environ.get("GITHUB_TOKEN", "")
    max_chars = {2: args.level2_max_chars, 4: args.level4_max_chars}

    data = {}
    for split in args.splits:
        rows = read_jsonl(source_dir / f"dataset_{split}.jsonl")
        data[split] = rows[:args.limit] if args.limit else rows

    files = sorted({(r["metadata"]["project_url"], r["metadata"]["project_hash"], r["metadata"]["test_filename"])
                    for rows in data.values() for r in rows})
    print(f"[*] {sum(map(len, data.values()))} records, {len(files)} unique source files"
          f"{' (offline: cache only)' if args.offline else ''}")
    sources, fetch_status = {}, {}

    def get(f):
        return f, fetch_source(cache_dir, *f, token, args.offline)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (f, (text, st)) in enumerate(pool.map(get, files), 1):
            sources[f] = text
            fetch_status[st] = fetch_status.get(st, 0) + 1
            if i % 100 == 0 or i == len(files):
                print(f"  files {i}/{len(files)}  {fetch_status}")

    report = {"source_dir": str(source_dir), "fetch_status": fetch_status,
              "max_chars": {f"level{k}": v for k, v in max_chars.items()}, "outputs": []}
    built = {}
    for split, rows in data.items():
        per_level = {lvl: [] for lvl in args.levels}
        for rec in rows:
            m = rec["metadata"]
            key = (m["project_url"], m["project_hash"], m["test_filename"])
            user = next(x for x in rec["messages"] if x["role"] == "user")["content"]
            target_code = extract_target_code(user) or ""
            t_leaks = target_leak_markers(target_code)
            src = sources.get(key)
            if src is None:
                st = next((s for s in ("unsafe_path",) if safe_rel_path(m["test_filename"]) is None), None)
                fail = st or ("fetch_failed" if not args.offline else "not_cached")
                for lvl in args.levels:
                    per_level[lvl].append(expand_record(rec, lvl, "", False, fail,
                                                        dict.fromkeys(MASK_KINDS, 0), t_leaks))
                continue
            ctxs = build_contexts(src, m, target_code, args.levels, max_chars)
            for lvl in args.levels:
                ctx, trunc, st, counts = ctxs[lvl]
                per_level[lvl].append(expand_record(rec, lvl, ctx, trunc, st, counts, t_leaks))
        for lvl, out_rows in per_level.items():
            assert len(out_rows) == len(rows)
            assert all(a["label"] == b["label"] and a["test_identifier"] == b["test_identifier"]
                       for a, b in zip(out_rows, rows))
            path = out_dir / f"level{lvl}" / f"dataset_{split}.jsonl"
            write_jsonl(path, out_rows)
            summary = summarize(out_rows, rows, lvl, split)
            summary["path"] = str(path.relative_to(REPO_ROOT)) if REPO_ROOT in path.parents else str(path)
            report["outputs"].append(summary)
            built[(lvl, split)] = summary
            print(f"[+] {summary['path']}: {summary['records']} records, context added to "
                  f"{summary['context_added']}, truncated {summary['truncated']}, "
                  f"mean prompt {summary['user_prompt_chars']['mean']:.0f} chars "
                  f"(level 1: {summary['user_prompt_chars']['level1_mean']:.0f})")
            est = summary.get("benchmark_cost_estimate")
            if est:
                for k, v in est["models"].items():
                    print(f"      est. benchmark cost {k}: ${v['est_cost_usd_full_test_split']} full, "
                          f"${v['est_cost_usd_40_test_pilot']} for a 40-test pilot")

    report_path = out_dir / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[+] {report_path}")


if __name__ == "__main__":
    main()
