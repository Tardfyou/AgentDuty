"""Multi-process Polyglot Approval Duty Graph (ADG) Ecosystem Scanner (`ecosystem_runner.py`).

Scans large multi-wave Python + TypeScript/JavaScript repository pools in parallel
processes (e.g., multi-source Python + TypeScript Agent & MCP repository pools), computing:
  - Polyglot codebase parsing & structural fork deduplication
  - Agentic grounding & duty-bearing repository prevalence (`has_active_duty`)
  - Discrepancy hypothesis funnel across D1, D2, D3, D4 (including D2d, D3c, D4c)
  - Contract-polarity suppressions (`DOCUMENTED_FAIL_OPEN`, `CLIENT_DELEGATED`)
  - Stratified 50-repository False-Negative Audit on `has_active_duty == False` agentic repos
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import random
import re
import time
from typing import Any

from ..adg import analyze_discrepancies, build_adg, index_codebase
from .stats import wilson_ci

CODE_EXTS = (".py", ".ts", ".tsx", ".js", ".mjs")

SECONDARY_HITL_AUDIT_RE = re.compile(
    r"\b(HumanApprovalCallbackHandler|interrupt_before|interrupt_on|ToolConfirmation|"
    r"click\.confirm|typer\.confirm|inquirer\.confirm|RichPrompt\.ask)\b",
    re.I,
)


def _fingerprint_repo(root: str) -> str:
    """Compute a lightweight structural fingerprint over relative code paths."""
    entries: list[str] = []
    for dp, dirs, files in os.walk(root):
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in (".git", "__pycache__", "node_modules", "venv", ".venv", ".next", "dist", "build")
        ]
        for f in sorted(files):
            if f.endswith(CODE_EXTS) and not f.endswith((".d.ts", ".min.js")):
                rel = os.path.relpath(os.path.join(dp, f), root)
                entries.append(rel)
        if len(entries) >= 80:
            break
    if not entries:
        return ""
    return hashlib.sha1("\n".join(entries[:80]).encode("utf-8")).hexdigest()[:16]


def _scan_single_repo(args: tuple[str, str, int]) -> dict[str, Any]:
    name, path, max_files = args
    t0 = time.perf_counter()
    try:
        fp = _fingerprint_repo(path)
        idx = index_codebase(path, repo_name=name, max_files=max_files, enable_ts=True)
        if idx.files_scanned == 0:
            return {
                "repo": name,
                "path": path,
                "status": "no_code",
                "fingerprint": fp,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        adg = build_adg(idx)
        summary = analyze_discrepancies(adg)
        d = summary.to_dict()
        d["path"] = path
        d["status"] = "ok"
        d["fingerprint"] = fp
        d["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return d
    except Exception as exc:
        return {
            "repo": name,
            "path": path,
            "status": "error",
            "error": repr(exc)[:200],
            "fingerprint": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def _secondary_fn_grep(repo_path: str, max_files: int = 120) -> list[str]:
    """Secondary raw-text regex check on `has_active_duty=False` repos to bound ADG carrier FN rate."""
    hits: list[str] = []
    scanned = 0
    for dp, dirs, files in os.walk(repo_path):
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in (".git", "__pycache__", "node_modules", "venv", ".venv", "tests", "test", "examples", "docs")
        ]
        for fn in sorted(files):
            if not fn.endswith(CODE_EXTS) or fn.endswith((".d.ts", ".min.js")):
                continue
            if scanned >= max_files:
                return hits
            scanned += 1
            full = os.path.join(dp, fn)
            try:
                if os.path.getsize(full) > 600_000:
                    continue
                with open(full, encoding="utf-8", errors="ignore") as fh:
                    txt = fh.read()
                m = SECONDARY_HITL_AUDIT_RE.search(txt)
                if m:
                    hits.append(f"{os.path.relpath(full, repo_path)}:{m.group(1)}")
            except OSError:
                continue
    return hits


def discover_pool_targets(
    pool_roots: str | list[str],
    subdirs: tuple[str, ...] = ("downloads", "repos", "wave2", "wave4"),
) -> list[tuple[str, str]]:
    """Collect `(repo_name, abs_path)` across one or more structured/flat repository pools."""
    roots = [pool_roots] if isinstance(pool_roots, str) else list(pool_roots)
    targets: dict[str, str] = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        has_sub = any(os.path.isdir(os.path.join(root, s)) for s in subdirs)
        if has_sub:
            for sub in subdirs:
                sub_p = os.path.join(root, sub)
                if not os.path.isdir(sub_p):
                    continue
                for entry in sorted(os.listdir(sub_p)):
                    full = os.path.join(sub_p, entry)
                    if os.path.isdir(full) and entry.lower() not in {k.lower() for k in targets}:
                        targets[entry] = full
        else:
            for entry in sorted(os.listdir(root)):
                full = os.path.join(root, entry)
                if os.path.isdir(full) and not entry.startswith(".") and entry.lower() not in {k.lower() for k in targets}:
                    targets[entry] = full
    return sorted(targets.items())


def scan_repository_pool(
    pool_root: str | list[str],
    limit: int | None = None,
    workers: int = 8,
    max_files_per_repo: int = 600,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Run parallel polyglot ADG analysis across one or more pools and aggregate ecosystem stats."""
    raw_targets = discover_pool_targets(pool_root)
    if limit is not None:
        raw_targets = raw_targets[:limit]

    t_start = time.perf_counter()
    tasks = [(name, path, max_files_per_repo) for name, path in raw_targets]
    records: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_scan_single_repo, t) for t in tasks]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: r["repo"])

    # Deduplicate structural forks by non-empty fingerprint
    seen_fp: dict[str, str] = {}
    unique_records: list[dict[str, Any]] = []
    fork_duplicates: list[tuple[str, str]] = []
    for r in records:
        if r.get("status") != "ok":
            continue
        fp = r.get("fingerprint", "")
        if fp and fp in seen_fp:
            fork_duplicates.append((r["repo"], seen_fp[fp]))
            continue
        if fp:
            seen_fp[fp] = r["repo"]
        unique_records.append(r)

    n_total = len(records)
    n_parsed = sum(1 for r in records if r.get("status") == "ok")
    n_unique = len(unique_records)
    n_py_bearing = sum(1 for r in unique_records if r.get("py_files_scanned", 0) > 0)
    n_ts_bearing = sum(1 for r in unique_records if r.get("ts_files_scanned", 0) > 0)
    n_polyglot = sum(
        1 for r in unique_records if r.get("py_files_scanned", 0) > 0 and r.get("ts_files_scanned", 0) > 0
    )
    n_agentic = sum(1 for r in unique_records if r.get("is_agentic_codebase", False))

    duty_repos = [r for r in unique_records if r.get("has_active_duty")]
    ddh_repos = [r for r in duty_repos if r.get("hypotheses_count", 0) > 0]
    ts_ddh_repos = [r for r in ddh_repos if r.get("ts_files_scanned", 0) > 0]

    seam_counts: Counter[str] = Counter()
    all_hyps: list[dict[str, Any]] = []
    total_suppressed = 0
    unique_root_causes: set[str] = set()
    for r in unique_records:
        total_suppressed += len(r.get("suppressed_by_polarity", []))
        for h in r.get("hypotheses", []):
            seam_counts[h["seam"]] += 1
            unique_root_causes.add(f"{r['repo']}::{h['root_cause_key']}")
            all_hyps.append(h)

    all_hyps.sort(key=lambda h: (-h["confidence"], h["repo"]))
    duty_rate_ci = wilson_ci(len(duty_repos), n_unique)
    ddh_among_duty_ci = wilson_ci(len(ddh_repos), len(duty_repos))

    # Stratified 50-repo False-Negative Audit on `has_active_duty == False` agentic codebases
    non_duty_agentic = [
        r for r in unique_records if r.get("is_agentic_codebase") and not r.get("has_active_duty")
    ]
    rng = random.Random(20270111)
    sample_size = min(50, len(non_duty_agentic))
    sampled_non_duty = rng.sample(non_duty_agentic, sample_size) if sample_size > 0 else []
    fn_candidates: list[dict[str, Any]] = []
    for sr in sampled_non_duty:
        hits = _secondary_fn_grep(sr["path"])
        if hits:
            fn_candidates.append({"repo": sr["repo"], "secondary_hits": hits[:5]})
    fn_ci = wilson_ci(len(fn_candidates), sample_size) if sample_size > 0 else (0.0, 0.0)

    roots_repr = (
        [os.path.abspath(pool_root)]
        if isinstance(pool_root, str)
        else [os.path.abspath(p) for p in pool_root]
    )

    agg = {
        "pool_roots": roots_repr,
        "wall_time_s": round(time.perf_counter() - t_start, 2),
        "funnel": {
            "repositories_discovered": n_total,
            "codebases_parsed": n_parsed,
            "fork_duplicates_removed": len(fork_duplicates),
            "unique_codebases": n_unique,
            "python_bearing_codebases": n_py_bearing,
            "ts_js_bearing_codebases": n_ts_bearing,
            "polyglot_py_and_ts_codebases": n_polyglot,
            "agentic_grounded_codebases": n_agentic,
            "duty_bearing_repositories": len(duty_repos),
            "duty_bearing_proportion": round(len(duty_repos) / n_unique, 4) if n_unique else 0.0,
            "duty_bearing_wilson_95ci": [round(duty_rate_ci[0], 4), round(duty_rate_ci[1], 4)],
            "repos_with_discrepancy_hypotheses": len(ddh_repos),
            "ts_bearing_repos_with_ddh": len(ts_ddh_repos),
            "ddh_rate_among_duty_bearing": round(len(ddh_repos) / len(duty_repos), 4) if duty_repos else 0.0,
            "ddh_rate_wilson_95ci": [round(ddh_among_duty_ci[0], 4), round(ddh_among_duty_ci[1], 4)],
            "total_ddh_emitted": len(all_hyps),
            "unique_repo_root_causes": len(unique_root_causes),
            "polarity_suppressions_count": total_suppressed,
        },
        "false_negative_screening_audit": {
            "sampled_non_duty_agentic_repos": sample_size,
            "secondary_hitl_keyword_matches": len(fn_candidates),
            "estimated_screening_fn_rate": round(len(fn_candidates) / sample_size, 4) if sample_size else 0.0,
            "screening_fn_wilson_95ci": [round(fn_ci[0], 4), round(fn_ci[1], 4)],
            "flagged_for_manual_check": fn_candidates,
        },
        "seam_distribution": dict(sorted(seam_counts.items())),
        "top_ranked_hypotheses": all_hyps[:80],
        "fork_duplicates_sample": fork_duplicates[:25],
    }

    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(agg, fh, ensure_ascii=False, indent=2)

    return agg
