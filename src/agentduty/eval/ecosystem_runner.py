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
    for r in duty_repos:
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


def _canon_repo_keys(repo_str: str) -> set[str]:
    """Return canonical comparison keys (`owner/repo` and bare `repo` slug when unambiguous)."""
    s = repo_str.strip().lower().replace("__", "/")
    keys = {s}
    if "/" in s:
        keys.add(s.split("/", 1)[1])
    return keys


GITHUB_REPO_URL_RE = re.compile(
    r"github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git|/|#|\s|\"|'|\)|,|$)",
    re.I,
)
GITHUB_IO_URL_RE = re.compile(
    r"([A-Za-z0-9_.-]+)\.github\.io/([A-Za-z0-9_.-]+?)(?:/|#|\s|\"|'|\)|,|$)",
    re.I,
)
EMPTY_FILE_SHA256 = hashlib.sha256(b"").hexdigest()
GENERIC_BARE_SLUGS = {
    "mcp",
    "agents",
    "servers",
    "sdk",
    "python-sdk",
    "typescript-sdk",
    "cli",
    "switch",
}


def _collect_repo_urls_from_field(text: str, out: set[str]) -> None:
    for m in GITHUB_REPO_URL_RE.finditer(text):
        rp = m.group(1).strip("/.").lower()
        if "/" in rp and not rp.startswith("sponsors/"):
            out.add(rp)
    for m in GITHUB_IO_URL_RE.finditer(text):
        owner = m.group(1).strip(".").lower()
        repo = m.group(2).strip("/.").lower()
        if owner and repo:
            out.add(f"{owner}/{repo}")


def _extract_declared_github_repos(repo_path: str) -> set[str]:
    """Extract own-package GitHub `owner/repo` URLs from structured git/package metadata headers
    (excluding README bodies and third-party dependency lists).
    """
    found: set[str] = set()
    git_cfg = os.path.join(repo_path, ".git", "config")
    if os.path.isfile(git_cfg):
        try:
            with open(git_cfg, encoding="utf-8", errors="ignore") as fh:
                _collect_repo_urls_from_field(fh.read(32_000), found)
        except OSError:
            pass
    for dp, dirs, files in os.walk(repo_path):
        rel_depth = dp[len(repo_path) :].count(os.sep)
        if rel_depth > 2:
            dirs[:] = []
            continue
        dirs[:] = [
            d
            for d in dirs
            if d not in (".git", "node_modules", "__pycache__", "venv", ".venv", "tests", "docs", "examples")
        ]
        for fn in files:
            fp = os.path.join(dp, fn)
            try:
                if fn in ("PKG-INFO", "METADATA"):
                    import email.parser

                    with open(fp, encoding="utf-8", errors="ignore") as fh:
                        raw_meta = fh.read(64_000)
                    msg = email.parser.Parser().parsestr(raw_meta)
                    has_url_hdr = False
                    for hdr_key in ("Home-page", "Download-URL", "Project-URL"):
                        for val in msg.get_all(hdr_key, []):
                            has_url_hdr = True
                            _collect_repo_urls_from_field(str(val), found)
                    if not has_url_hdr:
                        payload = msg.get_payload()
                        if isinstance(payload, str):
                            for m in GITHUB_IO_URL_RE.finditer(payload[:1500]):
                                owner = m.group(1).strip(".").lower()
                                repo = m.group(2).strip("/.").lower()
                                if owner and repo:
                                    found.add(f"{owner}/{repo}")
                elif fn in ("pyproject.toml", "setup.cfg", "setup.py"):
                    with open(fp, encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read(64_000)
                    for ln in txt.splitlines():
                        if re.search(r"(?:homepage|repository|source|url|bug\s*tracker)\s*[=:]", ln, re.I):
                            _collect_repo_urls_from_field(ln, found)
                elif fn == "package.json":
                    with open(fp, encoding="utf-8", errors="ignore") as fh:
                        pkg = json.loads(fh.read(64_000))
                    if isinstance(pkg, dict):
                        for k in ("repository", "homepage", "bugs"):
                            val = pkg.get(k)
                            if val is not None:
                                _collect_repo_urls_from_field(json.dumps(val), found)
            except (OSError, ValueError, TypeError):
                pass
    return found


def _has_benchmark_target_sha256(repo_path: str, bench_shas: set[str]) -> bool:
    if not bench_shas:
        return False
    for dp, dirs, files in os.walk(repo_path):
        dirs[:] = [
            d
            for d in dirs
            if d not in (".git", "__pycache__", "node_modules", "venv", ".venv", ".next", "dist", "build")
        ]
        for fn in files:
            if fn.endswith(CODE_EXTS) and not fn.endswith("__init__.py"):
                fp = os.path.join(dp, fn)
                try:
                    if os.path.getsize(fp) < 128:
                        continue
                    with open(fp, "rb") as fh:
                        h = hashlib.sha256(fh.read()).hexdigest()
                    if h in bench_shas:
                        return True
                except OSError:
                    pass
    return False


def _leaf_symbol(sym: str | None) -> str:
    if not sym:
        return ""
    parts = [p for p in str(sym).replace("/", ".").split(".") if p]
    return parts[-1] if parts else ""


def anonymize_wild_hypothesis(h: dict[str, Any]) -> dict[str, Any]:
    """Redact wild repository names and package-specific file/module paths for responsible disclosure."""
    raw_repo = str(h.get("repo") or "").strip().lower()
    anon_repo = "WILD-" + hashlib.sha256(raw_repo.encode("utf-8")).hexdigest()[:8]
    span = h.get("span") if isinstance(h.get("span"), dict) else {}
    raw_file = str(span.get("file") or "")
    _, ext = os.path.splitext(raw_file)
    rc_raw = str(h.get("root_cause_key") or "")
    rc_kind = rc_raw.split("::", 1)[0] if "::" in rc_raw else _leaf_symbol(rc_raw)
    return {
        "ddh_id": h.get("ddh_id", ""),
        "repo": anon_repo,
        "seam": h.get("seam", ""),
        "confidence": h.get("confidence", 0.0),
        "polarity": h.get("polarity", ""),
        "root_cause_kind": rc_kind,
        "carrier_symbol": _leaf_symbol(h.get("carrier_symbol")),
        "entry_leaf": _leaf_symbol(h.get("entry_symbol")),
        "guard_leaf": _leaf_symbol(h.get("guard_symbol")),
        "sink_leaf": _leaf_symbol(h.get("sink_symbol")),
        "span": {
            "file": f"<redacted>{ext or '.py'}",
            "line": int(span.get("line", 0) or 0),
            "end_line": int(span.get("end_line", 0) or 0),
        },
    }


def anonymize_fn_candidate(c: dict[str, Any]) -> dict[str, Any]:
    """Redact repository name and directory path from false-negative screening audit hits."""
    raw_repo = str(c.get("repo") or "").strip().lower()
    anon_repo = "WILD-" + hashlib.sha256(raw_repo.encode("utf-8")).hexdigest()[:8]
    anon_hits: list[str] = []
    for hit in c.get("secondary_hits", []):
        s = str(hit)
        if ":" in s:
            fpath, kw = s.rsplit(":", 1)
            _, ext = os.path.splitext(fpath)
            anon_hits.append(f"<redacted>{ext or '.py'}:{kw}")
        else:
            anon_hits.append("<redacted>")
    return {"repo": anon_repo, "secondary_hits": anon_hits}


def anonymize_summary_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Produce a public-safe summary payload with zero unpatched wild repository identifiers."""
    out = dict(payload)
    fn_audit = dict(payload.get("false_negative_screening_audit") or {})
    if "flagged_for_manual_check" in fn_audit:
        fn_audit["flagged_for_manual_check"] = [
            anonymize_fn_candidate(c) for c in fn_audit.get("flagged_for_manual_check", [])
        ]
    out["false_negative_screening_audit"] = fn_audit
    if "top_ranked_hypotheses_sample" in out:
        out["top_ranked_hypotheses_sample"] = [
            anonymize_wild_hypothesis(h) for h in out.get("top_ranked_hypotheses_sample", [])
        ]
    return out


def scan_curated_manifest(
    curated_manifest_json: str,
    benchmark_manifest_json: str | None = None,
    workers: int = 12,
    max_files_per_repo: int = 600,
    full_output_json: str | None = None,
    anonymized_summary_json: str | None = None,
    engine_commit: str = "HEAD",
) -> dict[str, Any]:
    """Run non-circular wild ecosystem scan over `corpus_clean_manifest.json` (`included`),
    strictly excluding all repositories, PyPI/npm package distributions, and non-trivial target
    files affiliated with `AgentDuty-Bench` (`benchmark_manifest_json`).
    """
    import statistics

    curated = json.load(open(curated_manifest_json, encoding="utf-8"))
    included_items = curated.get("included", [])

    bench_exact: set[str] = set()
    bench_pkg_slugs: set[str] = set()
    bench_target_shas: set[str] = set()
    if benchmark_manifest_json and os.path.isfile(benchmark_manifest_json):
        bm = json.load(open(benchmark_manifest_json, encoding="utf-8"))
        for c in bm.get("cases", []):
            for rk in (c.get("repo"), c.get("repo_canonical")):
                rp = str(rk or "").strip().lower().replace("__", "/")
                if rp:
                    bench_exact.add(rp)
                    if "/" in rp:
                        sl = rp.split("/", 1)[1].replace("_", "-")
                        if sl not in GENERIC_BARE_SLUGS:
                            bench_pkg_slugs.add(sl)
            tsha = str(c.get("target_sha256") or "").strip().lower()
            tf = str(c.get("target_file") or "")
            if tsha and tsha != EMPTY_FILE_SHA256 and not tf.endswith("__init__.py"):
                bench_target_shas.add(tsha)

    excluded_bench_overlap: list[str] = []
    tasks: list[tuple[str, str, int]] = []
    for item in included_items:
        rid = str(item.get("repo_id") or "").strip()
        p = str(item.get("path") or "").strip()
        if not rid or not p or not os.path.isdir(p):
            continue
        norm_id = rid.lower().replace("__", "/")
        is_bare_pkg = "/" not in norm_id
        nslug = (norm_id.split("/", 1)[1] if "/" in norm_id else norm_id).replace("_", "-")
        declared_upstreams = _extract_declared_github_repos(p)
        if (
            norm_id in bench_exact
            or bool(declared_upstreams & bench_exact)
            or (is_bare_pkg and nslug in bench_pkg_slugs)
            or _has_benchmark_target_sha256(p, bench_target_shas)
        ):
            excluded_bench_overlap.append(rid)
            continue
        tasks.append((rid, p, max_files_per_repo))

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_scan_single_repo, t) for t in tasks]
        for fut in as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: r["repo"])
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

    n_discovered = curated.get("raw_discovered", len(included_items))
    n_curated_in = len(included_items)
    n_scanned_targets = len(tasks)
    n_parsed = sum(1 for r in records if r.get("status") == "ok")
    n_errors = sum(1 for r in records if r.get("status") == "error")
    n_no_code = sum(1 for r in records if r.get("status") == "no_code")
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
    py_only_ddh_repos = [r for r in ddh_repos if r.get("ts_files_scanned", 0) == 0]

    seam_counts: Counter[str] = Counter()
    short_seam_counts: Counter[str] = Counter()
    all_hyps: list[dict[str, Any]] = []
    total_suppressed = sum(len(r.get("suppressed_by_polarity", [])) for r in unique_records)
    unique_root_causes: set[str] = set()
    for r in duty_repos:
        for h in r.get("hypotheses", []):
            seam_counts[h["seam"]] += 1
            short_seam_counts[h["seam"][:2]] += 1
            unique_root_causes.add(f"{r['repo']}::{h['root_cause_key']}")
            all_hyps.append(h)

    all_hyps.sort(key=lambda h: (-h["confidence"], h["repo"]))
    duty_rate_ci = wilson_ci(len(duty_repos), n_unique)
    ddh_among_duty_ci = wilson_ci(len(ddh_repos), len(duty_repos))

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

    el_vals = sorted(float(r.get("elapsed_ms", 0.0)) for r in unique_records)
    wall_s = round(time.perf_counter() - t_start, 2)
    summary_payload = {
        "engine_version": "BIPAD_FULL_v3",
        "engine_git_commit": engine_commit,
        "non_circular_benchmark_exclusion": True,
        "wall_time_s": wall_s,
        "latency_ms": {
            "median_ms": round(statistics.median(el_vals), 2) if el_vals else 0.0,
            "mean_ms": round(statistics.mean(el_vals), 2) if el_vals else 0.0,
            "p95_ms": round(el_vals[min(len(el_vals) - 1, int(0.95 * len(el_vals)))], 2) if el_vals else 0.0,
        },
        "funnel": {
            "raw_discovered_repositories": n_discovered,
            "curated_software_repositories": n_curated_in,
            "benchmark_overlap_excluded_count": len(excluded_bench_overlap),
            "non_overlapping_wild_targets": n_scanned_targets,
            "codebases_parsed_ok": n_parsed,
            "scan_errors": n_errors,
            "no_code_skipped": n_no_code,
            "fork_duplicates_removed": len(fork_duplicates),
            "unique_wild_codebases": n_unique,
            "python_bearing_codebases": n_py_bearing,
            "ts_js_bearing_codebases": n_ts_bearing,
            "polyglot_py_and_ts_codebases": n_polyglot,
            "agentic_grounded_codebases": n_agentic,
            "duty_bearing_repositories": len(duty_repos),
            "duty_bearing_proportion": round(len(duty_repos) / n_unique, 4) if n_unique else 0.0,
            "duty_bearing_wilson_95ci": [round(duty_rate_ci[0], 4), round(duty_rate_ci[1], 4)],
            "duty_bearing_repos_with_ddh": len(ddh_repos),
            "py_only_repos_with_ddh": len(py_only_ddh_repos),
            "ts_bearing_repos_with_ddh": len(ts_ddh_repos),
            "ddh_rate_among_duty_bearing": round(len(ddh_repos) / len(duty_repos), 4) if duty_repos else 0.0,
            "ddh_rate_wilson_95ci": [round(ddh_among_duty_ci[0], 4), round(ddh_among_duty_ci[1], 4)],
            "total_ddh_emitted": len(all_hyps),
            "unique_repo_root_causes": len(unique_root_causes),
            "polarity_suppressions_count": total_suppressed,
        },
        "seam_distribution": dict(sorted(seam_counts.items())),
        "seam_short_counts": {k: short_seam_counts.get(k, 0) for k in ("D1", "D2", "D3", "D4")},
        "false_negative_screening_audit": {
            "sampled_non_duty_agentic_repos": sample_size,
            "secondary_hitl_keyword_matches": len(fn_candidates),
            "estimated_screening_fn_rate": round(len(fn_candidates) / sample_size, 4) if sample_size else 0.0,
            "screening_fn_wilson_95ci": [round(fn_ci[0], 4), round(fn_ci[1], 4)],
            "flagged_for_manual_check": fn_candidates,
        },
        "excluded_benchmark_overlap_repos": sorted(excluded_bench_overlap),
        "top_ranked_hypotheses_sample": all_hyps[:50],
    }

    if anonymized_summary_json:
        anon_payload = anonymize_summary_payload(summary_payload)
        os.makedirs(os.path.dirname(os.path.abspath(anonymized_summary_json)), exist_ok=True)
        with open(anonymized_summary_json, "w", encoding="utf-8") as fh:
            json.dump(anon_payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    if full_output_json:
        full_payload = {
            **summary_payload,
            "all_hypotheses": all_hyps,
            "duty_bearing_repo_summaries": [
                {k: v for k, v in r.items() if k != "path"}
                for r in duty_repos
            ],
        }
        os.makedirs(os.path.dirname(os.path.abspath(full_output_json)), exist_ok=True)
        with open(full_output_json, "w", encoding="utf-8") as fh:
            json.dump(full_payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    return summary_payload
