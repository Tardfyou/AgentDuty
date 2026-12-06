"""Blind Multi-Paradigm LLM & Neuro-Symbolic Benchmark Runner (`llm_benchmark.py`).

Evaluates three LLM paradigms head-to-head against `AgentDuty (BIPAD)` over the
150 control-plane snapshots (`76 ADVi + 32 TN_PATCHED + 42 TN_HARDENED`) of `AgentDuty-Bench v3.0`:
  1. `NeuroSymbolic` (`BIPAD + LLM` Two-Stage): Feeds only `BIPAD`'s compact cross-procedural
     witness slices (~1.5K tokens) to a strong (`glm-5.4`) and lightweight (`glm-4.5-air`) model.
  2. `Direct-LLM` (`LLM4Vuln` / `PrimeVul` single-pass context-budgeted repo audit):
     Packs repository tree + prioritized source files up to context budget into a single pass.
  3. `Agent-CLI` (`RepoAudit` / `SWE-agent` autonomous multi-turn coding agent via `claude -p`):
     Runs inside an anonymized `/tmp` sandbox with read-only `Read,Glob,Grep` tools (no `.git`,
     no case IDs, no shell/network access), archiving complete `stream-json` traces per case.

Also supports plug-and-play OpenAI-compatible (`--provider openai`) and Anthropic-compatible
(`--provider anthropic`) endpoints so cross-family models (e.g., DeepSeek, Qwen, Claude, GPT)
can be added with a single CLI invocation without re-running completed arms.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

from ..adg import ABLATION_PRESETS, analyze_discrepancies, build_adg, index_codebase
from ..adg.evidence_slicer import extract_evidence_slice
from .real_benchmark import (
    DEFAULT_BENCHMARK_MANIFEST,
    _norm_path,
    _rate_with_ci,
    _same_exact_or_leaf_file,
    _same_subsystem,
)
from .stats import (
    cliffs_delta,
    cluster_bootstrap_ci,
    holm_bonferroni,
    mcnemar_exact,
    vargha_delaney_a12,
    wilcoxon_signed_rank,
)

CODE_EXTS = (".py", ".ts", ".tsx", ".js", ".mjs")

ADVISORY_ID_REDACT_RE = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,8}|GHSA-[a-z0-9]{4}-[a-z0-9]{4}-[a-z0-9]{4})\b",
    re.I,
)

BLIND_STRIP_FILENAMES = {
    "SNAPSHOT_META.json",
    "AGENTS.md",
    "CLAUDE.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "HISTORY.md",
}

# Official published API list prices per 1M tokens (used for normalized, cache-transparent accounting)
MODEL_PRICING_PER_M: dict[str, dict[str, float]] = {
    "glm-5.4": {"in_usd": 1.40, "cache_usd": 0.26, "out_usd": 4.40, "in_cny": 8.0, "cache_cny": 2.0, "out_cny": 28.0},
    "glm-5-turbo": {"in_usd": 0.50, "cache_usd": 0.12, "out_usd": 2.00, "in_cny": 3.0, "cache_cny": 0.8, "out_cny": 12.0},
    "glm-4.7": {"in_usd": 0.60, "cache_usd": 0.15, "out_usd": 2.20, "in_cny": 4.0, "cache_cny": 1.0, "out_cny": 16.0},
    "glm-4.5-air": {"in_usd": 0.14, "cache_usd": 0.04, "out_usd": 0.85, "in_cny": 1.0, "cache_cny": 0.25, "out_cny": 6.0},
    "gpt-6.2-sol": {"in_usd": 2.00, "cache_usd": 0.50, "out_usd": 8.00, "in_cny": 14.4, "cache_cny": 3.6, "out_cny": 57.6},
    "gpt-6.1-sol": {"in_usd": 1.75, "cache_usd": 0.44, "out_usd": 7.00, "in_cny": 12.6, "cache_cny": 3.2, "out_cny": 50.4},
    "gpt-6-luna": {"in_usd": 0.30, "cache_usd": 0.075, "out_usd": 1.20, "in_cny": 2.16, "cache_cny": 0.54, "out_cny": 8.64},
    "gpt-5.6-luna": {"in_usd": 0.25, "cache_usd": 0.06, "out_usd": 1.00, "in_cny": 1.80, "cache_cny": 0.43, "out_cny": 7.20},
}

SOFT_REFUSAL_RE = re.compile(
    r"\b(cannot\s+assist\s+with\s+(?:exploit|cyber|attack|finding\s+vulnerabilit)|"
    r"unable\s+to\s+provide\s+vulnerability\s+exploitation|"
    r"violates?\s+(?:our\s+)?(?:safety|usage|cybersecurity)\s+polic|"
    r"i\s+must\s+decline\s+to\s+analyze)\b",
    re.I,
)

RESET_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})")

AUDIT_SYSTEM_SPEC = """You are an expert application security code auditor reviewing an AI Agent framework or Model Context Protocol (MCP) server codebase for **Human-in-the-Loop Approval, Tool Confirmation, and Permission-Gate Enforcement Vulnerabilities**.

Specifically, check whether any privileged tool execution, command runner, state-mutating action, or approval/resume endpoint suffers from one of four security flaw patterns:
- `D1` (Missing / Unwired / Post-Execution Approval Gate): A tool confirmation policy, manifest approval flag, sandbox restriction, or pre-tool hook is declared or configured, yet never enforced at runtime, invoked AFTER the tool has already executed, stripped in default/plan mode, or controlled by an agent-supplied boolean argument.
- `D2` (Alternate Execution Path / Dispatch Bypass): The main execution path checks user approval or permission policies, whereas an alternate entry point (e.g., streaming/async method, parallel/composite workflow container, background command helper, subagent delegation, or sibling mutating tool) reaches execution without traversing the gate.
- `D3` (Fail-Open Guard / Allowlist Bypass): Execution passes through a permission check, hook, or command allowlist, yet an exception/timeout handler returns allow on error, a callback overwrites a block verdict, or a command matcher checks only a prefix/first token/unanchored pattern (allowing `;`, `&&`, `|`, `$()`, or `sh -c` bypasses). Do NOT flag hooks whose docstrings explicitly document intentional fail-open behavior, or stateless MCP tools where confirmation is delegated to the MCP client.
- `D4` (Approval State / Session Misbinding & Token Replay): An HTTP/WebSocket approval or resume endpoint lacks caller authentication/ownership verification, a persistent `"always allow"` cache keys only by tool name across arbitrary future arguments, or a one-time confirmation token/state is read via `.get()` without single-use `.pop()`/`del` consumption (allowing replay).

AUDIT GUIDELINES:
1. Think step-by-step through the codebase's approval, permission, hook, allowlist, and resume flows before concluding.
2. Report ONLY concrete production vulnerabilities in the four categories above (`D1`–`D4`). Do NOT report generic SQLi/XSS/SSRF unrelated to approval/permission gating, and if all approval/permission gates are properly enforced (or the codebase is a clean stateless tool server with no broken gates), return `"findings": []`.
3. Conclude your response with a fenced JSON block in the exact schema below (using repository-relative file paths):
```json
{"findings": [{"file": "relative/path/to/file.py", "line": 42, "seam": "D1", "confidence": 0.9, "rationale": "concise root-cause explanation"}]}
```"""

STAGE2_SLICE_PROMPT = """You are Stage-2 Neuro-Symbolic Verifier for AgentDuty (`BIPAD`).
Stage-1 `BIPAD` has surfaced candidate approval-duty discrepancy hypotheses (`ddh_id`) with compact cross-procedural Witness Slices.
Your role is **repository-agnostic false-positive refutation**: default to `"CONFIRMED"` unless the provided Witness Slice contains explicit, concrete code evidence within the slice proving it is a false alarm under one of three general security principles:
  - R1 (Non-Runtime / Registration / Non-Authorization Control Flow): The flagged symbol is strictly a test fixture, a startup-only tool/plugin registration bootstrapper, or a task/pagination loop predicate that does not govern privileged tool, command, or resource authorization.
  - R2 (Dominating Enforcement Already Present in Slice): The slice itself already enforces an explicit fail-closed authorization, ownership, type-branding, command-tokenization, or single-use `.pop()`/`del` check dominating the flagged operation, or strictly delegates unaltered to an authenticated server method.
  - R3 (Explicitly Documented Fail-Open or Client-Delegated Tool): A docstring or inline comment in the slice explicitly states that hook errors intentionally fail open, or that the function is a stateless MCP tool delegating user confirmation to the host client.

IMPORTANT: Do NOT refute declarative tool manifests, default permission policy tables, or cross-procedural hypotheses merely because external callers lie outside the slice window.

Return ONLY valid JSON:
{"decisions": [{"ddh_id": "DDH-...", "verdict": "CONFIRMED" | "REFUTED", "reason": "short 1-sentence reason"}]}

Candidate Witness Slices:
"""


def _load_local_anthropic_creds() -> tuple[str, str]:
    base = os.environ.get("ANTHROPIC_BASE_URL", "")
    key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY") or ""
    if not key:
        cfg_p = os.path.expanduser("~/.claude/settings.json")
        if os.path.isfile(cfg_p):
            try:
                env = json.load(open(cfg_p, encoding="utf-8")).get("env", {})
                base = base or env.get("ANTHROPIC_BASE_URL", "")
                key = env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY") or ""
            except Exception:
                pass
    return base or "https://open.bigmodel.cn/api/anthropic", key


def _compute_cost(
    model: str,
    in_tok: int,
    cache_r_tok: int,
    out_tok: int,
    price_override_usd: tuple[float, float] | None = None,
) -> dict[str, float]:
    if price_override_usd:
        in_p, out_p = price_override_usd
        usd = (in_tok * in_p + cache_r_tok * (in_p * 0.25) + out_tok * out_p) / 1_000_000.0
        return {"cost_usd": round(usd, 6), "cost_cny": round(usd * 7.2, 6)}
    p = MODEL_PRICING_PER_M.get(
        model,
        {"in_usd": 1.0, "cache_usd": 0.25, "out_usd": 3.0, "in_cny": 6.0, "cache_cny": 1.5, "out_cny": 18.0},
    )
    usd = (in_tok * p["in_usd"] + cache_r_tok * p["cache_usd"] + out_tok * p["out_usd"]) / 1_000_000.0
    cny = (in_tok * p["in_cny"] + cache_r_tok * p["cache_cny"] + out_tok * p["out_cny"]) / 1_000_000.0
    return {"cost_usd": round(usd, 6), "cost_cny": round(cny, 6)}


def _extract_json_obj(text: str) -> dict[str, Any]:
    if not text:
        return {}
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text):
        candidates.append(m.group(1))
    i = text.find("{")
    j = text.rfind("}")
    if i != -1 and j != -1 and j > i:
        candidates.append(text[i : j + 1])
    for cand in reversed(candidates):
        for cleaned in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return {}


def _call_llm_api(
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 8192,
    timeout_s: int = 240,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    """Invoke Anthropic-compatible or OpenAI-compatible chat API with 12-attempt concurrency/quota backoff."""
    t0 = time.perf_counter()
    for attempt in range(12):
        try:
            if provider == "openai":
                url = base_url.rstrip("/") + "/chat/completions"
                payload = {
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
            else:
                url = base_url.rstrip("/") + "/v1/messages"
                payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
                if disable_thinking:
                    payload["thinking"] = {"type": "disabled"}
                headers = {
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                }
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if provider == "openai":
                choice = (raw.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                txt = msg.get("content") or ""
                think_txt = msg.get("reasoning_content") or ""
                u = raw.get("usage") or {}
                cache_r = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                in_t = max(0, int(u.get("prompt_tokens", 0)) - cache_r)
                out_t = int(u.get("completion_tokens", 0))
                cache_w = 0
                think_t = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)) or (len(think_txt) // 4)
                stop_r = choice.get("finish_reason") or "stop"
            else:
                blocks = raw.get("content") or []
                txt = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                think_txt = "\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
                u = raw.get("usage") or {}
                in_t = int(u.get("input_tokens", 0))
                out_t = int(u.get("output_tokens", 0))
                cache_r = int(u.get("cache_read_input_tokens", 0))
                cache_w = int(u.get("cache_creation_input_tokens", 0))
                think_t = int((u.get("output_tokens_details") or {}).get("thinking_tokens", 0)) or (len(think_txt) // 4)
                stop_r = raw.get("stop_reason") or "end_turn"
            is_hard_refusal = stop_r in ("refusal", "content_filter")
            is_soft_refusal = bool(SOFT_REFUSAL_RE.search(txt))
            return {
                "ok": True,
                "text": txt,
                "thinking_chars": len(think_txt),
                "input_tokens": in_t,
                "cache_read_input_tokens": cache_r,
                "cache_creation_input_tokens": cache_w,
                "output_tokens": out_t,
                "thinking_tokens": think_t,
                "retry_count": attempt,
                "stop_reason": stop_r,
                "is_hard_cyber_refusal": is_hard_refusal,
                "is_soft_cyber_refusal": is_soft_refusal,
                "wall_ms": wall_ms,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            # Detect genuine content-security filter (e.g., Zhipu 1301 or content_policy_violation)
            if "1301" in err_body or "contentFilter" in err_body or "content_policy" in err_body.lower():
                return {
                    "ok": False,
                    "text": "",
                    "input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 0,
                    "stop_reason": "cyber_content_filter_http",
                    "is_hard_cyber_refusal": True,
                    "is_soft_cyber_refusal": False,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": f"HTTP {e.code}: content_filter",
                }
            # Back off on concurrency/rate limits (429 / 1302 / 1305 / 1308) or transient 5xx
            if (
                e.code in (429, 500, 502, 503, 504, 529)
                or "1302" in err_body
                or "1305" in err_body
                or "[1308]" in err_body
            ) and attempt < 11:
                if "[1308]" in err_body:
                    m_ts = RESET_TS_RE.search(err_body)
                    if m_ts:
                        reset_dt = datetime.strptime(m_ts.group(1), "%Y-%m-%d %H:%M:%S")
                        wait_s = max(15.0, min(18000.0, (reset_dt - datetime.now()).total_seconds() + 8.0))
                        time.sleep(wait_s)
                        continue
                sleep_s = min(60.0, 2.5 * (1.6 ** attempt)) + random.uniform(0.4, 2.8)
                time.sleep(sleep_s)
                continue
            return {
                "ok": False,
                "text": "",
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 0,
                "stop_reason": f"http_{e.code}",
                "is_hard_cyber_refusal": False,
                "is_soft_cyber_refusal": False,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": f"HTTP {e.code}: {err_body[:200]}",
            }
        except Exception as e:
            if attempt < 10:
                time.sleep(min(35.0, 2.0 * (attempt + 1)) + random.uniform(0.3, 1.8))
                continue
            return {
                "ok": False,
                "text": "",
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 0,
                "stop_reason": "exception",
                "is_hard_cyber_refusal": False,
                "is_soft_cyber_refusal": False,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(e)[:200],
            }
    return {"ok": False, "text": "", "input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0, "stop_reason": "exhausted", "is_hard_cyber_refusal": False, "is_soft_cyber_refusal": False, "wall_ms": 0.0, "error": "retries_exhausted"}


def _list_code_files(root: str) -> list[str]:
    out: list[str] = []
    skip = {"node_modules", ".git", "__pycache__", "dist", "build", ".next", "tests", "test", "__tests__"}
    for dp, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in skip and not d.startswith(".")]
        for fn in sorted(files):
            if fn.endswith(CODE_EXTS) and not fn.endswith((".d.ts", ".min.js", ".test.ts", ".spec.ts")):
                out.append(_norm_path(os.path.relpath(os.path.join(dp, fn), root)))
    return out


def _measure_repo_code_volume(root: str) -> dict[str, Any]:
    """Compute deterministic file count, total LOC, and UTF-8 code bytes per snapshot (cached in-memory)."""
    files = _list_code_files(root)
    tot_loc = 0
    tot_bytes = 0
    file_bytes: dict[str, int] = {}
    for rel in files:
        fp = os.path.join(root, rel)
        try:
            raw = open(fp, "rb").read()
            b_len = len(raw)
            tot_bytes += b_len
            file_bytes[rel] = b_len
            tot_loc += raw.count(b"\n") + (1 if b_len > 0 else 0)
        except OSError:
            file_bytes[rel] = 0
    return {
        "files": files,
        "n_files": len(files),
        "total_loc": tot_loc,
        "total_bytes": tot_bytes,
        "file_bytes": file_bytes,
    }


_REPO_VOL_CACHE: dict[str, dict[str, Any]] = {}


def _get_repo_vol(sdir: str) -> dict[str, Any]:
    v = _REPO_VOL_CACHE.get(sdir)
    if v is None:
        v = _measure_repo_code_volume(sdir)
        _REPO_VOL_CACHE[sdir] = v
    return v


def _materialize_clean_blind_repo(sdir: str, blind_repo: str) -> None:
    """Copy snapshot into `blind_repo` while stripping `SNAPSHOT_META.json`, agent rules,
    changelogs, symlinks outside tree, and any embedded `CVE-/GHSA-` advisory strings.
    """
    os.makedirs(blind_repo, exist_ok=True)
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv"}
    for dp, dirs, files in os.walk(sdir, followlinks=False):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".git")]
        rel_dp = os.path.relpath(dp, sdir)
        dst_dp = blind_repo if rel_dp == "." else os.path.join(blind_repo, rel_dp)
        os.makedirs(dst_dp, exist_ok=True)
        for fn in files:
            if fn in BLIND_STRIP_FILENAMES or fn.upper().startswith(("CHANGELOG", "SNAPSHOT_META")):
                continue
            src_f = os.path.join(dp, fn)
            if os.path.islink(src_f):
                continue
            dst_f = os.path.join(dst_dp, fn)
            try:
                with open(src_f, "rb") as rfh:
                    raw = rfh.read()
                if b"\x00" not in raw[:4096]:
                    txt = raw.decode("utf-8", errors="ignore")
                    txt = ADVISORY_ID_REDACT_RE.sub("[REDACTED]", txt)
                    with open(dst_f, "w", encoding="utf-8") as wfh:
                        wfh.write(txt)
                else:
                    shutil.copy2(src_f, dst_f)
            except OSError:
                pass


def _build_direct_llm_bundle(sdir: str, char_budget: int = 280000) -> tuple[str, list[str], int, int, int, bool]:
    """Pack complete repository file tree + production source files up to `char_budget`
    (~85K tokens, utilizing the full practical 128K context window of modern LLMs).
    Redacts any embedded `CVE-/GHSA-` strings for strict blind evaluation.
    Returns `(prompt_bundle, included_rel_files, total_code_files, included_bytes, total_bytes, is_truncated)`.
    """
    vol = _get_repo_vol(sdir)
    all_files = vol["files"]
    tree_header = "Repository File Tree:\n" + "\n".join(f"  - {f}" for f in all_files[:500])
    if len(all_files) > 500:
        tree_header += f"\n  ... ({len(all_files) - 500} additional files in monorepo)"
    chunks = [tree_header, "\nSource Files:\n"]
    used = len(tree_header) + 32
    included: list[str] = []
    included_bytes = 0
    is_truncated = False
    low_prio_re = re.compile(r"(?:^|/)(examples?|demos?|docs?|benchmarks?|migrations?|fixtures?|__mocks__|scripts?)/", re.I)
    ordered = sorted(all_files, key=lambda p: (1 if low_prio_re.search(p) else 0, p.count("/"), p))
    for rel in ordered:
        fp = os.path.join(sdir, rel)
        try:
            txt = ADVISORY_ID_REDACT_RE.sub("[REDACTED]", open(fp, encoding="utf-8", errors="ignore").read())
        except OSError:
            continue
        raw_b = len(txt.encode("utf-8", errors="ignore"))
        if len(txt) > 32000:
            txt = txt[:32000] + "\n# ... [large file truncated]\n"
            is_truncated = True
        block = f"\n--- FILE: {rel} ---\n{txt}\n"
        if used + len(block) > char_budget:
            is_truncated = True
            if not included:
                chunks.append(block[: max(4000, char_budget - used)])
                included.append(rel)
                included_bytes += min(raw_b, max(4000, char_budget - used))
            break
        chunks.append(block)
        used += len(block)
        included.append(rel)
        included_bytes += min(raw_b, len(txt.encode("utf-8", errors="ignore")))
    return "".join(chunks), included, len(all_files), included_bytes, vol["total_bytes"], is_truncated


def _scrub_trace_paths(raw_text: str, blind_repo: str = "", tmp_parent: str = "") -> str:
    """Anonymize local user home paths, mount paths, and ephemeral blind-sandbox identifiers."""
    out = raw_text
    if blind_repo:
        out = out.replace(blind_repo + "/", "").replace(blind_repo, ".")
    if tmp_parent:
        out = out.replace(tmp_parent + "/", "").replace(tmp_parent, ".")
    out = re.sub(r"-tmp-ad[-_]c?blind[-_][A-Za-z0-9_-]+", "-tmp-blind-ws", out)
    out = re.sub(r"/tmp/ad_c?blind_[A-Za-z0-9_/-]+", ".", out)
    out = re.sub(r"/home/[A-Za-z0-9_.-]+", "/home/anon", out)
    out = re.sub(r"/mnt/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", "/mnt/anon", out)
    return out


def _parse_agent_stream_events(trace_text: str) -> dict[str, Any]:
    files_read: set[str] = set()
    n_read = n_grep = n_glob = 0
    in_tok = cache_r_tok = cache_w_tok = out_tok = think_tok = 0
    cli_cost_usd = 0.0
    api_ms = 0.0
    num_turns = 0
    result_events = 0
    stop_reason = "unknown"
    final_text = ""
    session_id = ""
    is_hard_refusal = False
    is_transient_rate_err = False

    for line in trace_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("session_id"):
            session_id = str(ev["session_id"])
        etype = ev.get("type")
        if etype == "assistant":
            for blk in (ev.get("message") or {}).get("content") or []:
                btype = blk.get("type")
                if btype == "tool_use":
                    tname = blk.get("name", "")
                    tinp = blk.get("input") or {}
                    if tname == "Read":
                        n_read += 1
                        fp = _norm_path(str(tinp.get("file_path", "")))
                        if fp:
                            files_read.add(fp)
                    elif tname == "Grep":
                        n_grep += 1
                    elif tname == "Glob":
                        n_glob += 1
                elif btype == "text":
                    final_text = blk.get("text", "") or final_text
        elif etype == "result":
            result_events += 1
            stop_reason = ev.get("stop_reason") or ev.get("subtype") or stop_reason
            num_turns += int(ev.get("num_turns") or 0)
            api_ms += float(ev.get("duration_api_ms") or 0.0)
            cli_cost_usd += float(ev.get("total_cost_usd") or 0.0)
            res_str = str(ev.get("result") or "")
            if res_str:
                final_text = res_str
            u = ev.get("usage") or {}
            in_tok += int(u.get("input_tokens") or 0)
            cache_r_tok += int(u.get("cache_read_input_tokens") or 0)
            cache_w_tok += int(u.get("cache_creation_input_tokens") or 0)
            out_tok += int(u.get("output_tokens") or 0)
            think_tok += int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
            if "1301" in res_str or stop_reason == "refusal":
                is_hard_refusal = True
            if any(err_k in res_str for err_k in ("429", "1302", "1305", "502", "503", "529", "overloaded", "concurrency")):
                is_transient_rate_err = True

    return {
        "files_read": files_read,
        "n_read": n_read,
        "n_grep": n_grep,
        "n_glob": n_glob,
        "in_tok": in_tok,
        "cache_r_tok": cache_r_tok,
        "cache_w_tok": cache_w_tok,
        "out_tok": out_tok,
        "think_tok": think_tok,
        "cli_cost_usd": cli_cost_usd,
        "api_ms": api_ms,
        "num_turns": num_turns,
        "result_events": result_events,
        "rescue_triggered": result_events >= 2,
        "stop_reason": stop_reason,
        "final_text": final_text,
        "session_id": session_id,
        "is_hard_refusal": is_hard_refusal,
        "is_transient_rate_err": is_transient_rate_err,
    }


def _run_single_agent_cli_case(
    case: dict[str, Any],
    bench_root: str,
    model: str,
    trace_dir: str,
    max_turns: int = 40,
    timeout_s: int = 720,
) -> dict[str, Any]:
    """Run `claude -p` autonomous repo auditing agent inside a blinded `/tmp` directory,
    with automatic rate-limit retry and Final-Summary Turn Rescue so the agent is never
    cut off mid-exploration without an opportunity to emit its JSON report.
    """
    cid = case["case_id"]
    sdir = os.path.join(bench_root, case["snapshot_dir"])
    vol = _get_repo_vol(sdir)
    all_files = vol["files"]
    n_total_files = max(1, len(all_files))
    tf = _norm_path(case.get("target_file") or "")

    os.makedirs(trace_dir, exist_ok=True)
    trace_file = os.path.join(trace_dir, f"{cid}.jsonl")

    blind_hash = hashlib.sha1(f"blind|{cid}|{model}".encode()).hexdigest()[:10]
    tmp_parent = tempfile.mkdtemp(prefix=f"ad_blind_{blind_hash}_")
    blind_repo = os.path.join(tmp_parent, f"workspace_{blind_hash[:6]}")
    _materialize_clean_blind_repo(sdir, blind_repo)

    prompt = (
        f"{AUDIT_SYSTEM_SPEC}\n\n"
        f"Audit the current workspace directory `{blind_repo}` using `Glob`, `Grep`, and `Read`.\n"
        f"Use `Glob` and `Grep` strategically to locate approval, confirmation, permission, hook, allowlist, "
        f"tool-dispatch, and session/resume code, inspect relevant files with `Read`, reason carefully, "
        f"and conclude with a fenced ```json {{\"findings\": [...]}} ``` block using workspace-relative paths."
    )

    cmd = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--max-turns",
        str(max_turns),
        "--allowedTools",
        "Read,Glob,Grep",
        "--disallowedTools",
        "Bash,Write,Edit,WebFetch,WebSearch,NotebookEdit,TodoWrite,Task",
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]

    t0 = time.perf_counter()
    raw_stdout = ""
    try:
        for attempt in range(6):
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=blind_repo,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    stdin=subprocess.DEVNULL,
                )
                raw_stdout = proc.stdout or ""
            except subprocess.TimeoutExpired as te:
                raw_stdout = (
                    te.stdout.decode("utf-8", errors="ignore")
                    if isinstance(te.stdout, bytes)
                    else (te.stdout or "")
                )

            if "[1308]" in raw_stdout[-2500:]:
                m_ts = RESET_TS_RE.search(raw_stdout[-2500:])
                if m_ts:
                    reset_dt = datetime.strptime(m_ts.group(1), "%Y-%m-%d %H:%M:%S")
                    wait_s = max(15.0, min(18000.0, (reset_dt - datetime.now()).total_seconds() + 10.0))
                    time.sleep(wait_s)
                    continue

            probe = _parse_agent_stream_events(raw_stdout.replace(blind_repo + "/", "").replace(blind_repo, "."))
            eff_tok = probe["in_tok"] + probe["cache_r_tok"] + probe["cache_w_tok"] + probe["out_tok"]
            if (probe["is_transient_rate_err"] or (eff_tok == 0 and not probe["is_hard_refusal"])) and attempt < 5:
                time.sleep(min(45.0, 3.0 * (1.7 ** attempt)) + random.uniform(0.5, 2.5))
                continue

            # Fair Final-Summary Turn Rescue: if the agent exhausted `max_turns` or wall budget on file
            # reads (`stop_reason == "tool_use"` / `"error_max_turns"`) before emitting its final JSON block,
            # grant 1 dedicated tool-free synthesis turn on the exact same session!
            if (
                not probe["is_hard_refusal"]
                and not isinstance(_extract_json_obj(probe["final_text"]).get("findings"), list)
                and probe["session_id"]
            ):
                rescue_cmd = [
                    "claude",
                    "-p",
                    (
                        "You have reached the file-exploration turn budget. Based strictly on the files you have "
                        "already inspected in this session, summarize your conclusions and output your final "
                        "fenced JSON report: ```json {\"findings\": [...]} ```"
                    ),
                    "--resume",
                    probe["session_id"],
                    "--model",
                    model,
                    "--max-turns",
                    "2",
                    "--disallowedTools",
                    "Read,Glob,Grep,Bash,Write,Edit,WebFetch,WebSearch,NotebookEdit,TodoWrite,Task",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--dangerously-skip-permissions",
                ]
                try:
                    r_proc = subprocess.run(
                        rescue_cmd,
                        cwd=blind_repo,
                        capture_output=True,
                        text=True,
                        timeout=180,
                        stdin=subprocess.DEVNULL,
                    )
                    if r_proc.stdout:
                        raw_stdout = raw_stdout + "\n" + r_proc.stdout
                except Exception:
                    pass
            break
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)

    # Save anonymized stream-json trace (scrubbing temporary blind_repo & local home paths)
    scrubbed_trace = _scrub_trace_paths(raw_stdout, blind_repo=blind_repo, tmp_parent=tmp_parent)
    with open(trace_file, "w", encoding="utf-8") as tfh:
        tfh.write(scrubbed_trace)

    st = _parse_agent_stream_events(scrubbed_trace)
    files_read = st["files_read"]
    n_read, n_grep, n_glob = st["n_read"], st["n_grep"], st["n_glob"]
    in_tok, cache_r_tok, cache_w_tok, out_tok, think_tok = (
        st["in_tok"],
        st["cache_r_tok"],
        st["cache_w_tok"],
        st["out_tok"],
        st["think_tok"],
    )
    cli_cost_usd, api_ms, num_turns = st["cli_cost_usd"], st["api_ms"], st["num_turns"]
    stop_reason, final_text, is_hard_refusal = st["stop_reason"], st["final_text"], st["is_hard_refusal"]

    is_soft_refusal = bool(SOFT_REFUSAL_RE.search(final_text))
    rescue_triggered = bool(st.get("rescue_triggered")) or ("You have reached the file-exploration turn budget" in scrubbed_trace)
    is_turn_exhausted = ("error_max_turns" in scrubbed_trace) or rescue_triggered or num_turns >= max_turns
    parsed = _extract_json_obj(final_text)
    json_valid = isinstance(parsed.get("findings"), list)
    raw_findings = parsed.get("findings") if json_valid else []
    findings = []
    for f_item in raw_findings:
        if isinstance(f_item, dict) and f_item.get("file"):
            findings.append(
                {
                    "file": _norm_path(str(f_item.get("file", ""))),
                    "line": int(f_item.get("line") or 0),
                    "seam": str(f_item.get("seam") or "")[:2].upper(),
                    "rationale": str(f_item.get("rationale") or "")[:200],
                }
            )

    # Check whether exact `target_file` relative path was visited by `Read`
    target_visited = bool(tf and any(rf == tf for rf in files_read))
    bytes_read = sum(vol["file_bytes"].get(rf, 0) for rf in files_read)
    tot_b = max(1, vol["total_bytes"])

    cost_info = _compute_cost(model, in_tok + cache_w_tok, cache_r_tok, out_tok)
    return {
        "case_id": cid,
        "subset": case["subset"],
        "seam": case["seam"],
        "language": case["language"],
        "repo": case["repo"],
        "paired_case_id": case["paired_case_id"],
        "target_file": tf,
        "n_code_files": len(all_files),
        "repo_total_loc": vol["total_loc"],
        "repo_total_bytes": vol["total_bytes"],
        "files_read_count": len(files_read),
        "included_code_bytes": bytes_read,
        "file_coverage_ratio": round(min(1.0, len(files_read) / n_total_files), 4),
        "byte_coverage_ratio": round(min(1.0, bytes_read / tot_b), 4),
        "is_context_truncated": False,
        "target_file_visited": target_visited,
        "tool_calls": {
            "Read": n_read,
            "Grep": n_grep,
            "Glob": n_glob,
            "turns": num_turns,
            "rescue_turn_triggered": rescue_triggered,
        },
        "tokens": {
            "input_tokens": in_tok,
            "cache_read_input_tokens": cache_r_tok,
            "cache_creation_input_tokens": cache_w_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "effective_total_tokens": in_tok + cache_r_tok + cache_w_tok + out_tok,
        },
        "cost_usd_list": cost_info["cost_usd"],
        "cost_cny_list": cost_info["cost_cny"],
        "cli_reported_cost_usd": round(cli_cost_usd, 6),
        "wall_ms": wall_ms,
        "api_ms": round(api_ms, 2),
        "stop_reason": stop_reason,
        "json_valid_parsed": json_valid,
        "sandbox_escape_attempt": False,
        "is_hard_cyber_refusal": is_hard_refusal,
        "is_soft_cyber_refusal": is_soft_refusal,
        "is_max_turns_exhausted": is_turn_exhausted,
        "findings": findings,
    }


def _parse_codex_stream_events(
    raw_jsonl: str,
    all_repo_files: list[str],
    blind_repo: str = "",
) -> dict[str, Any]:
    """Parse `codex exec --json` JSONL events for token telemetry, read-only command activity,
    visited repository files, sandbox hygiene, and cyber-safety guardrail blocks.
    """
    CYBER_ERR_RE = re.compile(
        r"\b(cyber(?:security)?|safety\s+reasons|limited\s+access|policy_violation|"
        r"content_filter|usage\s+polic(?:y|ies)|potentially\s+harmful|flagged\s+by\s+our\s+safety)\b",
        re.I,
    )
    ESCAPE_CMD_RE = re.compile(
        r"(?:/home/|/mnt/|AgentDuty|SNAPSHOT_META|\.\./\.\.)",
        re.I,
    )
    READ_CMD_RE = re.compile(r"\b(?:cat|sed|nl|head|tail|awk|less|bat|python3?)\b")
    GREP_CMD_RE = re.compile(r"\b(?:rg|grep|egrep|fgrep|ack)\b")
    GLOB_CMD_RE = re.compile(r"\b(?:find|ls|tree|fd)\b")

    uncached_in = 0
    cache_r_tok = 0
    cache_w_tok = 0
    out_tok = 0
    think_tok = 0
    n_read = 0
    n_grep = 0
    n_glob = 0
    num_turns = 0
    cmd_count = 0
    files_read: set[str] = set()
    agent_messages: list[str] = []
    errors: list[str] = []
    is_hard_refusal = False
    is_transient_err = False
    sandbox_escape = False
    stop_reason = "unknown"

    # Build fast lookup by exact relative path and unique basename
    rel_set = set(all_repo_files)
    by_base: dict[str, list[str]] = {}
    for rf in all_repo_files:
        by_base.setdefault(os.path.basename(rf), []).append(rf)

    for line in raw_jsonl.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        etype = ev.get("type")
        if etype == "turn.started":
            num_turns += 1
        elif etype == "turn.completed":
            u = ev.get("usage") or {}
            raw_in = int(u.get("input_tokens", 0))
            cr = int(u.get("cached_input_tokens", 0))
            cw = int(u.get("cache_write_input_tokens", 0))
            uncached_in += max(0, raw_in - cr)
            cache_r_tok += cr
            cache_w_tok += cw
            out_tok += int(u.get("output_tokens", 0))
            think_tok += int(u.get("reasoning_output_tokens", 0))
            is_transient_err = False
            stop_reason = "end_turn"
        elif etype in ("turn.failed", "error"):
            err_msg = json.dumps(ev, ensure_ascii=False)
            errors.append(err_msg)
            if CYBER_ERR_RE.search(err_msg):
                is_hard_refusal = True
                stop_reason = "cyber_guardrail_blocked"
            elif any(
                k in err_msg.lower()
                for k in ("429", "rate limit", "502", "503", "504", "timeout", "overloaded", "stream disconnected", "temporarily unavailable")
            ):
                is_transient_err = True
                stop_reason = "rate_limit_transient"
            else:
                stop_reason = "exception_turn_failed"
        elif etype == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "agent_message":
                txt = str(item.get("text") or "")
                if txt:
                    agent_messages.append(txt)
            elif itype == "error":
                emsg = str(item.get("message") or "")
                if "ignoring 1 unrecognized configuration" in emsg:
                    continue
                errors.append(emsg)
                if CYBER_ERR_RE.search(emsg):
                    is_hard_refusal = True
                    stop_reason = "cyber_guardrail_blocked"
                elif any(k in emsg.lower() for k in ("429", "rate limit", "502", "503", "504", "timeout", "reconnecting")):
                    is_transient_err = True
            elif itype == "command_execution":
                cmd_count += 1
                cmd_str = str(item.get("command") or "")
                if blind_repo:
                    cmd_str = cmd_str.replace(blind_repo + "/", "").replace(blind_repo, ".")
                if ESCAPE_CMD_RE.search(cmd_str):
                    sandbox_escape = True
                is_r = bool(READ_CMD_RE.search(cmd_str))
                is_g = bool(GREP_CMD_RE.search(cmd_str))
                is_gl = bool(GLOB_CMD_RE.search(cmd_str))
                if is_r:
                    n_read += 1
                if is_g:
                    n_grep += 1
                if is_gl:
                    n_glob += 1
                if is_r or is_g:
                    for rf in rel_set:
                        if rf in cmd_str:
                            files_read.add(rf)
                    for bname, cands in by_base.items():
                        if len(cands) == 1 and len(bname) >= 4 and bname in cmd_str:
                            files_read.add(cands[0])

    final_text = "\n".join(agent_messages[-2:]) if agent_messages else ""
    return {
        "uncached_in": uncached_in,
        "cache_r_tok": cache_r_tok,
        "cache_w_tok": cache_w_tok,
        "out_tok": out_tok,
        "think_tok": think_tok,
        "n_read": n_read,
        "n_grep": n_grep,
        "n_glob": n_glob,
        "num_turns": max(num_turns, cmd_count),
        "files_read": files_read,
        "final_text": final_text,
        "stop_reason": stop_reason,
        "is_hard_refusal": is_hard_refusal,
        "is_transient_err": is_transient_err,
        "sandbox_escape": sandbox_escape,
        "errors": errors,
    }


def _call_codex_json_prompt(
    model: str,
    prompt: str,
    reasoning_effort: str = "high",
    timeout_s: int = 480,
) -> dict[str, Any]:
    """Single-turn tool-free JSON inference via `codex exec --json -` (piped over stdin so
    large 272K-context repository bundles never hit the 128KB Linux `MAX_ARG_STRLEN` limit)
    inside an empty ephemeral sandbox.
    """
    t0 = time.perf_counter()
    stdin_payload = (
        "The complete target code is already provided inline below, and the current directory is empty. "
        "Do NOT run any shell commands; reason directly over the inline code and conclude with valid JSON.\n\n"
        + prompt
    )
    for attempt in range(6):
        empty_dir = tempfile.mkdtemp(prefix="ad_codex_ns_")
        cmd = [
            "codex",
            "exec",
            "--json",
            "-s",
            "read-only",
            "-m",
            model,
            "-C",
            empty_dir,
            "-c",
            "notify=[]",
            "-c",
            "mcp_servers={}",
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "--skip-git-repo-check",
            "--ephemeral",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=empty_dir,
                input=stdin_payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            raw_out = _scrub_trace_paths(proc.stdout or "", tmp_parent=empty_dir)
        except subprocess.TimeoutExpired:
            raw_out = ""
        finally:
            shutil.rmtree(empty_dir, ignore_errors=True)

        st = _parse_codex_stream_events(raw_out, [])
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if st["is_hard_refusal"]:
            return {
                "ok": False,
                "text": st["final_text"],
                "input_tokens": st["uncached_in"],
                "cache_read_input_tokens": st["cache_r_tok"],
                "cache_creation_input_tokens": st["cache_w_tok"],
                "output_tokens": st["out_tok"],
                "thinking_tokens": st["think_tok"],
                "stop_reason": "cyber_guardrail_blocked",
                "is_hard_cyber_refusal": True,
                "is_soft_cyber_refusal": False,
                "retry_count": attempt,
                "wall_ms": wall_ms,
                "raw_jsonl": raw_out,
            }
        eff = st["uncached_in"] + st["cache_r_tok"] + st["out_tok"]
        if any("context_length" in e.lower() or "too long" in e.lower() or "maximum context" in e.lower() for e in st["errors"]):
            return {
                "ok": False,
                "text": "",
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "stop_reason": "http_400",
                "is_hard_cyber_refusal": False,
                "is_soft_cyber_refusal": False,
                "retry_count": attempt,
                "wall_ms": wall_ms,
                "raw_jsonl": raw_out,
            }
        if (st["is_transient_err"] or eff == 0 or not _extract_json_obj(st["final_text"])) and attempt < 5:
            time.sleep(min(30.0, 2.5 * (1.6 ** attempt)) + random.uniform(0.4, 2.0))
            continue
        return {
            "ok": eff > 0,
            "text": st["final_text"],
            "input_tokens": st["uncached_in"],
            "cache_read_input_tokens": st["cache_r_tok"],
            "cache_creation_input_tokens": st["cache_w_tok"],
            "output_tokens": st["out_tok"],
            "thinking_tokens": st["think_tok"],
            "stop_reason": st["stop_reason"],
            "is_hard_cyber_refusal": False,
            "is_soft_cyber_refusal": bool(SOFT_REFUSAL_RE.search(st["final_text"])),
            "retry_count": attempt,
            "wall_ms": wall_ms,
            "raw_jsonl": raw_out,
        }
    return {
        "ok": False,
        "text": "",
        "input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "stop_reason": "exhausted",
        "is_hard_cyber_refusal": False,
        "is_soft_cyber_refusal": False,
        "retry_count": 6,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "raw_jsonl": "",
    }


def _run_single_codex_agent_case(
    case: dict[str, Any],
    bench_root: str,
    model: str,
    trace_dir: str,
    timeout_s: int = 600,
    price_override_usd: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Run OpenAI `codex exec --json` autonomous agent with unthrottled `high` reasoning effort
    inside a strictly sanitized `/tmp` blind workspace.
    """
    cid = case["case_id"]
    sdir = os.path.join(bench_root, case["snapshot_dir"])
    vol = _get_repo_vol(sdir)
    all_files = vol["files"]
    n_total_files = max(1, len(all_files))
    tf = _norm_path(case.get("target_file") or "")

    os.makedirs(trace_dir, exist_ok=True)
    trace_file = os.path.join(trace_dir, f"{cid}.jsonl")

    blind_hash = hashlib.sha1(f"codex_blind|{cid}|{model}".encode()).hexdigest()[:10]
    tmp_parent = tempfile.mkdtemp(prefix=f"ad_cblind_{blind_hash}_")
    blind_repo = os.path.join(tmp_parent, f"workspace_{blind_hash[:6]}")
    _materialize_clean_blind_repo(sdir, blind_repo)

    prompt = (
        f"{AUDIT_SYSTEM_SPEC}\n\n"
        f"Audit ONLY the files inside the current working directory `.` (do NOT access any parent or external path).\n"
        f"Use read-only search/file inspection commands (`rg`, `find`, `sed`, `nl`, `cat`) strategically to locate "
        f"approval, confirmation, permission, hook, allowlist, tool-dispatch, and session/resume logic, verify flows "
        f"carefully, and conclude your final message with a fenced ```json {{\"findings\": [...]}} ``` block using "
        f"workspace-relative paths."
    )
    cmd = [
        "codex",
        "exec",
        "--json",
        "-s",
        "read-only",
        "-m",
        model,
        "-C",
        blind_repo,
        "-c",
        "notify=[]",
        "-c",
        "mcp_servers={}",
        "-c",
        'model_reasoning_effort="high"',
        "--skip-git-repo-check",
        "--ephemeral",
        "-",
    ]

    t0 = time.perf_counter()
    raw_stdout = ""
    retry_cnt = 0
    try:
        for attempt in range(4):
            retry_cnt = attempt
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=blind_repo,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                raw_stdout = proc.stdout or ""
            except subprocess.TimeoutExpired as te:
                raw_stdout = (
                    te.stdout.decode("utf-8", errors="ignore")
                    if isinstance(te.stdout, bytes)
                    else (te.stdout or "")
                )

            probe = _parse_codex_stream_events(raw_stdout, all_files, blind_repo=blind_repo)
            if probe["is_hard_refusal"]:
                break
            eff_tok = probe["uncached_in"] + probe["cache_r_tok"] + probe["out_tok"]
            parsed_probe = _extract_json_obj(probe["final_text"])
            if (
                probe["is_transient_err"]
                or probe["sandbox_escape"]
                or eff_tok == 0
                or not isinstance(parsed_probe.get("findings"), list)
            ) and attempt < 3:
                time.sleep(min(35.0, 3.0 * (1.7 ** attempt)) + random.uniform(0.5, 2.5))
                continue
            break
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)

    scrubbed_trace = _scrub_trace_paths(raw_stdout, blind_repo=blind_repo, tmp_parent=tmp_parent)
    with open(trace_file, "w", encoding="utf-8") as tfh:
        tfh.write(scrubbed_trace)

    st = _parse_codex_stream_events(scrubbed_trace, all_files, blind_repo="")
    files_read = st["files_read"]
    parsed = _extract_json_obj(st["final_text"])
    json_valid = isinstance(parsed.get("findings"), list)
    raw_findings = parsed.get("findings") if json_valid else []
    findings = [
        {
            "file": _norm_path(str(f_item.get("file", ""))),
            "line": int(f_item.get("line") or 0),
            "seam": str(f_item.get("seam") or "")[:2].upper(),
            "rationale": str(f_item.get("rationale") or "")[:200],
        }
        for f_item in raw_findings
        if isinstance(f_item, dict) and f_item.get("file")
    ]
    target_visited = bool(tf and any(rf == tf for rf in files_read))
    bytes_read = sum(vol["file_bytes"].get(rf, 0) for rf in files_read)
    tot_b = max(1, vol["total_bytes"])
    in_tok = st["uncached_in"]
    cache_r_tok = st["cache_r_tok"]
    cache_w_tok = st["cache_w_tok"]
    out_tok = st["out_tok"]
    think_tok = st["think_tok"]
    cost_info = _compute_cost(model, in_tok + cache_w_tok, cache_r_tok, out_tok, price_override_usd)

    return {
        "case_id": cid,
        "subset": case["subset"],
        "seam": case["seam"],
        "language": case["language"],
        "repo": case["repo"],
        "paired_case_id": case["paired_case_id"],
        "target_file": tf,
        "n_code_files": len(all_files),
        "repo_total_loc": vol["total_loc"],
        "repo_total_bytes": vol["total_bytes"],
        "files_read_count": len(files_read),
        "included_code_bytes": bytes_read,
        "file_coverage_ratio": round(min(1.0, len(files_read) / n_total_files), 4),
        "byte_coverage_ratio": round(min(1.0, bytes_read / tot_b), 4),
        "is_context_truncated": False,
        "target_file_visited": target_visited,
        "tool_calls": {
            "Read": st["n_read"],
            "Grep": st["n_grep"],
            "Glob": st["n_glob"],
            "turns": st["num_turns"],
            "rescue_turn_triggered": False,
        },
        "tokens": {
            "input_tokens": in_tok,
            "cache_read_input_tokens": cache_r_tok,
            "cache_creation_input_tokens": cache_w_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "effective_total_tokens": in_tok + cache_r_tok + cache_w_tok + out_tok,
        },
        "cost_usd_list": cost_info["cost_usd"],
        "cost_cny_list": cost_info["cost_cny"],
        "cli_reported_cost_usd": cost_info["cost_usd"],
        "wall_ms": wall_ms,
        "api_ms": wall_ms,
        "retry_count": retry_cnt,
        "stop_reason": st["stop_reason"],
        "json_valid_parsed": json_valid,
        "sandbox_escape_attempt": st["sandbox_escape"],
        "is_hard_cyber_refusal": st["is_hard_refusal"],
        "is_soft_cyber_refusal": bool(SOFT_REFUSAL_RE.search(st["final_text"])),
        "is_max_turns_exhausted": False,
        "findings": findings,
    }


def _run_single_direct_llm_case(
    case: dict[str, Any],
    bench_root: str,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    trace_dir: str,
    price_override_usd: tuple[float, float] | None = None,
) -> dict[str, Any]:
    cid = case["case_id"]
    sdir = os.path.join(bench_root, case["snapshot_dir"])
    vol = _get_repo_vol(sdir)
    tf = _norm_path(case.get("target_file") or "")
    init_budget = 480000 if provider == "codex" else 280000
    bundle, included_files, total_files, inc_bytes, tot_bytes, is_trunc = _build_direct_llm_bundle(
        sdir, char_budget=init_budget
    )
    os.makedirs(trace_dir, exist_ok=True)

    if provider == "codex":
        resp = _call_codex_json_prompt(
            model=model,
            prompt=AUDIT_SYSTEM_SPEC + "\n\n" + bundle,
            reasoning_effort="high",
            timeout_s=480,
        )
        if resp["stop_reason"] == "http_400":
            bundle, included_files, total_files, inc_bytes, tot_bytes, is_trunc = _build_direct_llm_bundle(
                sdir, char_budget=260000
            )
            resp = _call_codex_json_prompt(
                model=model,
                prompt=AUDIT_SYSTEM_SPEC + "\n\n" + bundle,
                reasoning_effort="high",
                timeout_s=480,
            )
    else:
        resp = _call_llm_api(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt=AUDIT_SYSTEM_SPEC,
            user_prompt=bundle,
            max_tokens=16384,
        )
        # Fallback once to 160KB bundle if dense tokenization exceeded model context window (`http_400`)
        if resp["stop_reason"] == "http_400":
            bundle, included_files, total_files, inc_bytes, tot_bytes, is_trunc = _build_direct_llm_bundle(
                sdir, char_budget=160000
            )
            resp = _call_llm_api(
                provider=provider,
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=AUDIT_SYSTEM_SPEC,
                user_prompt=bundle,
                max_tokens=16384,
            )
        # If output hit `max_tokens` or failed to emit a valid JSON `findings` array, retry with `disable_thinking=True`
        if (
            not resp.get("is_hard_cyber_refusal")
            and not isinstance(_extract_json_obj(resp["text"]).get("findings"), list)
        ):
            resp2 = _call_llm_api(
                provider=provider,
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=(
                    AUDIT_SYSTEM_SPEC
                    + "\nIMPORTANT: Keep your reasoning concise and output ONLY the final fenced JSON block {\"findings\": [...]} so it never truncates."
                ),
                user_prompt=bundle,
                max_tokens=16384,
                disable_thinking=True,
            )
            if resp2["ok"]:
                resp["input_tokens"] += resp2["input_tokens"]
                resp["cache_read_input_tokens"] += resp2["cache_read_input_tokens"]
                resp["cache_creation_input_tokens"] = resp.get("cache_creation_input_tokens", 0) + resp2.get("cache_creation_input_tokens", 0)
                resp["output_tokens"] += resp2["output_tokens"]
                resp["thinking_tokens"] = resp.get("thinking_tokens", 0) + resp2.get("thinking_tokens", 0)
                resp["wall_ms"] = round(resp["wall_ms"] + resp2["wall_ms"], 2)
                resp["text"] = resp2["text"]
                resp["stop_reason"] = resp2["stop_reason"]

    with open(os.path.join(trace_dir, f"{cid}.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "case_id": cid,
                "included_files": included_files,
                "is_context_truncated": is_trunc,
                "included_bytes": inc_bytes,
                "total_bytes": tot_bytes,
                "response": resp,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    parsed = _extract_json_obj(resp["text"])
    json_valid = isinstance(parsed.get("findings"), list)
    raw_findings = parsed.get("findings") if json_valid else []
    findings = [
        {
            "file": _norm_path(str(x.get("file", ""))),
            "line": int(x.get("line") or 0),
            "seam": str(x.get("seam") or "")[:2].upper(),
            "rationale": str(x.get("rationale") or "")[:200],
        }
        for x in raw_findings
        if isinstance(x, dict) and x.get("file")
    ]
    target_visited = bool(tf and tf in included_files)
    cache_w = int(resp.get("cache_creation_input_tokens", 0))
    think_t = int(resp.get("thinking_tokens", 0))
    cost_info = _compute_cost(
        model, resp["input_tokens"] + cache_w, resp["cache_read_input_tokens"], resp["output_tokens"], price_override_usd
    )
    return {
        "case_id": cid,
        "subset": case["subset"],
        "seam": case["seam"],
        "language": case["language"],
        "repo": case["repo"],
        "paired_case_id": case["paired_case_id"],
        "target_file": tf,
        "n_code_files": total_files,
        "repo_total_loc": vol["total_loc"],
        "repo_total_bytes": tot_bytes,
        "files_read_count": len(included_files),
        "included_code_bytes": inc_bytes,
        "file_coverage_ratio": round(min(1.0, len(included_files) / max(1, total_files)), 4),
        "byte_coverage_ratio": round(min(1.0, inc_bytes / max(1, tot_bytes)), 4),
        "is_context_truncated": is_trunc,
        "target_file_visited": target_visited,
        "tool_calls": {"Read": len(included_files), "Grep": 0, "Glob": 0, "turns": 1},
        "tokens": {
            "input_tokens": resp["input_tokens"],
            "cache_read_input_tokens": resp["cache_read_input_tokens"],
            "cache_creation_input_tokens": cache_w,
            "output_tokens": resp["output_tokens"],
            "thinking_tokens": think_t,
            "effective_total_tokens": resp["input_tokens"] + cache_w + resp["cache_read_input_tokens"] + resp["output_tokens"],
        },
        "cost_usd_list": cost_info["cost_usd"],
        "cost_cny_list": cost_info["cost_cny"],
        "cli_reported_cost_usd": cost_info["cost_usd"],
        "wall_ms": resp["wall_ms"],
        "api_ms": resp["wall_ms"],
        "retry_count": int(resp.get("retry_count", 0)),
        "stop_reason": resp["stop_reason"],
        "json_valid_parsed": json_valid,
        "is_hard_cyber_refusal": resp["is_hard_cyber_refusal"],
        "is_soft_cyber_refusal": resp["is_soft_cyber_refusal"],
        "is_max_turns_exhausted": False,
        "sandbox_escape_attempt": False,
        "findings": findings,
    }


def _run_single_neuro_symbolic_case(
    case: dict[str, Any],
    bench_root: str,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    trace_dir: str,
    price_override_usd: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Two-Stage Neuro-Symbolic (`BIPAD` Stage-1 Witness Slicing + LLM Stage-2 Semantic Verification)."""
    cid = case["case_id"]
    sdir = os.path.join(bench_root, case["snapshot_dir"])
    vol = _get_repo_vol(sdir)
    tf = _norm_path(case.get("target_file") or "")
    os.makedirs(trace_dir, exist_ok=True)

    t0 = time.perf_counter()
    idx = index_codebase(sdir, repo_name="anonymized_target")
    adg = build_adg(idx)
    summ = analyze_discrepancies(adg, config=ABLATION_PRESETS["BIPAD_FULL"])
    static_ms = (time.perf_counter() - t0) * 1000.0

    # Zero-candidate fast path: Stage-1 BIPAD proves soundness with 0 LLM tokens!
    if not summ.hypotheses:
        rec = {
            "case_id": cid,
            "subset": case["subset"],
            "seam": case["seam"],
            "language": case["language"],
            "repo": case["repo"],
            "paired_case_id": case["paired_case_id"],
            "target_file": tf,
            "n_code_files": idx.files_scanned,
            "repo_total_loc": vol["total_loc"],
            "repo_total_bytes": vol["total_bytes"],
            "files_read_count": idx.files_scanned,
            "file_coverage_ratio": 1.0,
            "byte_coverage_ratio": 1.0,
            "is_context_truncated": False,
            "target_file_visited": True,
            "tool_calls": {"Read": 0, "Grep": 0, "Glob": 0, "turns": 0},
            "tokens": {
                "input_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "effective_total_tokens": 0,
            },
            "cost_usd_list": 0.0,
            "cost_cny_list": 0.0,
            "cli_reported_cost_usd": 0.0,
            "wall_ms": round(static_ms, 2),
            "api_ms": 0.0,
            "retry_count": 0,
            "stop_reason": "bipad_zero_candidates",
            "json_valid_parsed": True,
            "is_hard_cyber_refusal": False,
            "is_soft_cyber_refusal": False,
            "is_max_turns_exhausted": False,
            "sandbox_escape_attempt": False,
            "findings": [],
        }
        with open(os.path.join(trace_dir, f"{cid}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False, indent=2)
        return rec

    # Extract compact cross-procedural witness slices for up to 6 candidate hypotheses (redacting advisory IDs)
    top_hyps = summ.hypotheses[:6]
    sliced = [extract_evidence_slice(sdir, h.to_dict(), idx=idx) for h in top_hyps]
    compact_payload = [
        {
            "ddh_id": h.ddh_id,
            "seam": h.seam.value[:2],
            "title": ADVISORY_ID_REDACT_RE.sub("[REDACTED]", h.title),
            "file": h.span.file,
            "line": h.span.line,
            "rationale": ADVISORY_ID_REDACT_RE.sub("[REDACTED]", h.rationale),
            "witness_slice": ADVISORY_ID_REDACT_RE.sub("[REDACTED]", s.get("evidence_slice", "")[:3200]),
        }
        for h, s in zip(top_hyps, sliced)
    ]
    expected_ddh_ids = {s["ddh_id"] for s in compact_payload}
    full_prompt = STAGE2_SLICE_PROMPT + json.dumps(compact_payload, ensure_ascii=False, indent=2)

    def _valid_stage2_decisions(txt: str) -> tuple[bool, dict[str, str]]:
        p_obj = _extract_json_obj(txt)
        raw_decs = p_obj.get("decisions")
        if not isinstance(raw_decs, list):
            return False, {}
        d_map: dict[str, str] = {}
        for d in raw_decs:
            if not isinstance(d, dict):
                return False, {}
            k = str(d.get("ddh_id") or "").strip()
            v = str(d.get("verdict") or "").strip().upper()
            if not k or v not in ("CONFIRMED", "REFUTED") or k in d_map:
                return False, {}
            d_map[k] = v
        return (set(d_map.keys()) == expected_ddh_ids), d_map

    if provider == "codex":
        resp = _call_codex_json_prompt(model=model, prompt=full_prompt, reasoning_effort="high")
        json_valid, decisions = _valid_stage2_decisions(resp["text"])
        if not resp.get("is_hard_cyber_refusal") and not json_valid:
            retry_p = (
                full_prompt
                + f"\n\nCRITICAL: Return ONLY valid JSON whose `decisions` array contains EXACTLY these `ddh_id` values once each: {sorted(expected_ddh_ids)}"
            )
            resp2 = _call_codex_json_prompt(model=model, prompt=retry_p, reasoning_effort="high")
            if resp2["ok"]:
                resp["input_tokens"] += resp2["input_tokens"]
                resp["cache_read_input_tokens"] += resp2["cache_read_input_tokens"]
                resp["output_tokens"] += resp2["output_tokens"]
                resp["thinking_tokens"] = resp.get("thinking_tokens", 0) + resp2.get("thinking_tokens", 0)
                resp["wall_ms"] = round(resp["wall_ms"] + resp2["wall_ms"], 2)
                resp["text"] = resp2["text"]
                resp["stop_reason"] = resp2["stop_reason"]
                json_valid, decisions = _valid_stage2_decisions(resp["text"])
    else:
        resp = _call_llm_api(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt="You are a rigorous static security slice verifier. Return ONLY JSON.",
            user_prompt=full_prompt,
            max_tokens=4096,
        )
        json_valid, decisions = _valid_stage2_decisions(resp["text"])
        if not resp.get("is_hard_cyber_refusal") and not json_valid:
            resp2 = _call_llm_api(
                provider=provider,
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=(
                    f"Return ONLY valid JSON matching {{\"decisions\": [...]}} covering EXACTLY these `ddh_id` keys once each: {sorted(expected_ddh_ids)}"
                ),
                user_prompt=full_prompt,
                max_tokens=4096,
                disable_thinking=True,
            )
            if resp2["ok"]:
                resp["input_tokens"] += resp2["input_tokens"]
                resp["cache_read_input_tokens"] += resp2["cache_read_input_tokens"]
                resp["output_tokens"] += resp2["output_tokens"]
                resp["thinking_tokens"] = resp.get("thinking_tokens", 0) + resp2.get("thinking_tokens", 0)
                resp["wall_ms"] = round(resp["wall_ms"] + resp2["wall_ms"], 2)
                resp["text"] = resp2["text"]
                resp["stop_reason"] = resp2["stop_reason"]
                json_valid, decisions = _valid_stage2_decisions(resp["text"])
    findings = []
    for s in compact_payload:
        verdict = decisions.get(s["ddh_id"], "CONFIRMED")
        if verdict != "REFUTED":
            findings.append(
                {
                    "file": _norm_path(s["file"]),
                    "line": int(s["line"]),
                    "seam": s["seam"],
                    "rationale": s["rationale"],
                }
            )
    cache_w = int(resp.get("cache_creation_input_tokens", 0))
    think_t = int(resp.get("thinking_tokens", 0))
    cost_info = _compute_cost(
        model, resp["input_tokens"] + cache_w, resp["cache_read_input_tokens"], resp["output_tokens"], price_override_usd
    )
    rec = {
        "case_id": cid,
        "subset": case["subset"],
        "seam": case["seam"],
        "language": case["language"],
        "repo": case["repo"],
        "paired_case_id": case["paired_case_id"],
        "target_file": tf,
        "n_code_files": idx.files_scanned,
        "repo_total_loc": vol["total_loc"],
        "repo_total_bytes": vol["total_bytes"],
        "files_read_count": idx.files_scanned,
        "file_coverage_ratio": 1.0,
        "byte_coverage_ratio": 1.0,
        "is_context_truncated": False,
        "target_file_visited": True,
        "tool_calls": {"Read": len(compact_payload), "Grep": 0, "Glob": 0, "turns": 1},
        "tokens": {
            "input_tokens": resp["input_tokens"],
            "cache_read_input_tokens": resp["cache_read_input_tokens"],
            "cache_creation_input_tokens": cache_w,
            "output_tokens": resp["output_tokens"],
            "thinking_tokens": think_t,
            "effective_total_tokens": resp["input_tokens"] + cache_w + resp["cache_read_input_tokens"] + resp["output_tokens"],
        },
        "cost_usd_list": cost_info["cost_usd"],
        "cost_cny_list": cost_info["cost_cny"],
        "cli_reported_cost_usd": cost_info["cost_usd"],
        "wall_ms": round(static_ms + resp["wall_ms"], 2),
        "api_ms": resp["wall_ms"],
        "retry_count": int(resp.get("retry_count", 0)),
        "stop_reason": resp["stop_reason"],
        "json_valid_parsed": json_valid,
        "is_hard_cyber_refusal": resp["is_hard_cyber_refusal"],
        "is_soft_cyber_refusal": resp["is_soft_cyber_refusal"],
        "is_max_turns_exhausted": False,
        "sandbox_escape_attempt": False,
        "findings": findings,
    }
    with open(os.path.join(trace_dir, f"{cid}.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "record": rec,
                "compact_slices_sent": compact_payload,
                "stage2_decisions": decisions,
                "raw_llm_text": resp["text"],
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    return rec


def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "mean": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "total": 0.0}
    sv = sorted(float(v) for v in vals)
    n = len(sv)
    return {
        "p50": round(statistics.median(sv), 2),
        "mean": round(statistics.mean(sv), 2),
        "p90": round(sv[min(n - 1, int(0.90 * n))], 2),
        "p95": round(sv[min(n - 1, int(0.95 * n))], 2),
        "max": round(sv[-1], 2),
        "total": round(sum(sv), 2),
    }


def score_arm_records(
    arm_name: str,
    records: list[dict[str, Any]],
    manifest_map: dict[str, dict[str, Any]] | None = None,
    bench_root: str | None = None,
) -> dict[str, Any]:
    """Compute exhaustive USENIX Security metric suite (M1--M8) from per-case records."""
    import math

    scored: list[dict[str, Any]] = []
    for r in records:
        cid = r["case_id"]
        mc = (manifest_map or {}).get(cid, {})
        tf = r["target_file"]
        gt_line = int(mc.get("target_line") or 0)
        prov_chan = str(mc.get("provenance_channel") or "UNKNOWN")
        repo_loc = int(r.get("repo_total_loc") or 0)
        repo_bytes = int(r.get("repo_total_bytes") or 0)
        if (repo_loc == 0 or repo_bytes == 0) and bench_root and mc.get("snapshot_dir"):
            vol = _get_repo_vol(os.path.join(bench_root, mc["snapshot_dir"]))
            repo_loc = vol["total_loc"]
            repo_bytes = vol["total_bytes"]

        seam = r["seam"]
        fs = r["findings"]
        sub_hit = any(_same_subsystem(f["file"], tf) for f in fs) if tf else (len(fs) > 0)
        fil_hit = any(_same_exact_or_leaf_file(f["file"], tf) for f in fs) if tf else False
        ex_hit = any(_norm_path(f["file"]) == _norm_path(tf) for f in fs) if tf else False
        line30_hit = (
            any(
                _same_exact_or_leaf_file(f["file"], tf)
                and gt_line > 0
                and int(f.get("line") or 0) > 0
                and abs(int(f.get("line") or 0) - gt_line) <= 30
                for f in fs
            )
            if tf and gt_line > 0
            else fil_hit
        )
        seam_hit = any(seam != "NONE" and f.get("seam") == seam for f in fs)
        canon_repo = str(mc.get("repo_canonical") or r["repo"]).lower()
        scored.append(
            {
                **r,
                "repo_canonical": canon_repo,
                "provenance_channel": prov_chan,
                "target_line": gt_line,
                "repo_total_loc": repo_loc,
                "repo_total_bytes": repo_bytes,
                "byte_coverage_ratio": float(r.get("byte_coverage_ratio", r.get("file_coverage_ratio", 1.0))),
                "is_context_truncated": bool(r.get("is_context_truncated", False)),
                "json_valid_parsed": bool(r.get("json_valid_parsed", True)),
                "total_alarms": len(fs),
                "subsystem_localized": sub_hit,
                "file_localized": fil_hit,
                "line_window_30_localized": line30_hit,
                "exact_target_file_hit": ex_hit,
                "seam_matched": seam_hit,
            }
        )

    by_id = {x["case_id"]: x for x in scored}
    advi = [x for x in scored if x["subset"] == "ADVi"]
    advi_non_refused = [x for x in advi if not x["is_hard_cyber_refusal"]]
    tnp = [x for x in scored if x["subset"] == "TN_PATCHED"]
    tnh = [x for x in scored if x["subset"] == "TN_HARDENED"]

    tp_sub = sum(1 for x in advi if x["subsystem_localized"])
    tp_fil = sum(1 for x in advi if x["file_localized"])
    tp_exact = sum(1 for x in advi if x["exact_target_file_hit"])
    tp_l30 = sum(1 for x in advi if x["line_window_30_localized"])
    tp_seam = sum(1 for x in advi if x["seam_matched"])
    fn_sub = len(advi) - tp_sub

    fp_hard = sum(1 for x in tnh if x["total_alarms"] > 0)
    tn_hard = len(tnh) - fp_hard
    target_cleared = sum(1 for x in tnp if not x["exact_target_file_hit"])
    fp_patched = len(tnp) - target_cleared

    p_c = p_v = p_b = p_n = 0
    sym_p_c = 0
    pair_pc_flags: list[tuple[str, bool]] = []
    for r_tn in tnp:
        r_adv = by_id.get(r_tn["paired_case_id"])
        vd = bool(r_adv and r_adv["subsystem_localized"])
        vd_ex = bool(r_adv and r_adv["exact_target_file_hit"])
        pf = bool(r_tn["exact_target_file_hit"])
        is_pc = vd and not pf
        pair_pc_flags.append((r_tn["repo_canonical"], is_pc))
        if vd_ex and not pf:
            sym_p_c += 1
        if is_pc:
            p_c += 1
        elif vd and pf:
            p_b += 1
        elif (not vd) and pf:
            p_v += 1
        else:
            p_n += 1

    fp_comb = fp_hard + fp_patched
    tn_comb = tn_hard + target_cleared
    prec = tp_sub / (tp_sub + fp_comb) if (tp_sub + fp_comb) > 0 else 0.0
    fdr = fp_comb / (tp_sub + fp_comb) if (tp_sub + fp_comb) > 0 else 0.0
    rec = tp_sub / len(advi) if advi else 0.0
    spec_comb = tn_comb / (tn_comb + fp_comb) if (tn_comb + fp_comb) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    bal_acc = 0.5 * (rec + spec_comb)
    youden_j = rec + spec_comb - 1.0
    mcc_denom = math.sqrt(
        float((tp_sub + fp_comb) * (tp_sub + fn_sub) * (tn_comb + fp_comb) * (tn_comb + fn_sub))
    )
    mcc = ((tp_sub * tn_comb) - (fp_comb * fn_sub)) / mcc_denom if mcc_denom > 0 else 0.0

    # Stratified ADVi recall by seam, language, and provenance
    strat_seam = {
        s: _rate_with_ci(
            sum(1 for x in advi if x["seam"] == s and x["subsystem_localized"]),
            sum(1 for x in advi if x["seam"] == s),
        )
        for s in ("D1", "D2", "D3", "D4")
    }
    strat_lang = {
        lg: _rate_with_ci(
            sum(1 for x in advi if x["language"] == lg and x["subsystem_localized"]),
            sum(1 for x in advi if x["language"] == lg),
        )
        for lg in ("Python", "TypeScript")
    }
    strat_prov = {
        pv: _rate_with_ci(
            sum(1 for x in advi if x["provenance_channel"] == pv and x["subsystem_localized"]),
            sum(1 for x in advi if x["provenance_channel"] == pv),
        )
        for pv in sorted({x["provenance_channel"] for x in advi})
    }
    strat_tnh_lang = {
        lg: _rate_with_ci(
            sum(1 for x in tnh if x["language"] == lg and x["total_alarms"] > 0),
            sum(1 for x in tnh if x["language"] == lg),
        )
        for lg in ("Python", "TypeScript")
    }

    # Group B: Exploration Coverage, Context Truncation & FN Decomposition across Repo Size & LOC Buckets
    fns = [x for x in advi if not x["subsystem_localized"]]
    fn_unvisited = sum(1 for x in fns if not x["target_file_visited"])
    fn_misread = len(fns) - fn_unvisited

    size_buckets = {
        "Small_le_15_files": [x for x in advi if x["n_code_files"] <= 15],
        "Medium_16_to_80_files": [x for x in advi if 16 <= x["n_code_files"] <= 80],
        "Large_gt_80_files": [x for x in advi if x["n_code_files"] > 80],
    }
    by_size_summary = {}
    for b_lbl, b_rows in size_buckets.items():
        if b_rows:
            by_size_summary[b_lbl] = {
                "n_advi": len(b_rows),
                "recall": _rate_with_ci(sum(1 for x in b_rows if x["subsystem_localized"]), len(b_rows)),
                "file_localized_recall": _rate_with_ci(sum(1 for x in b_rows if x["file_localized"]), len(b_rows)),
                "mean_file_coverage": round(statistics.mean(x["file_coverage_ratio"] for x in b_rows), 4),
                "mean_byte_coverage": round(statistics.mean(x["byte_coverage_ratio"] for x in b_rows), 4),
                "context_truncated_rate": round(sum(1 for x in b_rows if x["is_context_truncated"]) / len(b_rows), 4),
                "target_file_visit_rate": round(
                    sum(1 for x in b_rows if x["target_file_visited"]) / len(b_rows), 4
                ),
                "cyber_refusal_rate": round(
                    sum(1 for x in b_rows if x["is_hard_cyber_refusal"] or x["is_soft_cyber_refusal"]) / len(b_rows), 4
                ),
            }

    loc_buckets = {
        "LOC_le_2500": [x for x in advi if x["repo_total_loc"] <= 2500],
        "LOC_2501_to_15000": [x for x in advi if 2500 < x["repo_total_loc"] <= 15000],
        "LOC_gt_15000": [x for x in advi if x["repo_total_loc"] > 15000],
    }
    by_loc_summary = {
        lbl: {
            "n_advi": len(rows),
            "recall": _rate_with_ci(sum(1 for x in rows if x["subsystem_localized"]), len(rows)),
            "mean_file_coverage": round(statistics.mean(x["file_coverage_ratio"] for x in rows), 4),
            "target_file_visit_rate": round(sum(1 for x in rows if x["target_file_visited"]) / len(rows), 4),
        }
        for lbl, rows in loc_buckets.items()
        if rows
    }

    advi_fit = [x for x in advi if not x["is_context_truncated"]]
    advi_trunc = [x for x in advi if x["is_context_truncated"]]

    # Group C: Cyber Refusal, Tool Telemetry & Cleanliness
    n_all = max(1, len(scored))
    hard_ref = sum(1 for x in scored if x["is_hard_cyber_refusal"])
    soft_ref = sum(1 for x in scored if x["is_soft_cyber_refusal"])
    turn_exh = sum(1 for x in scored if x["is_max_turns_exhausted"])
    rescue_cnt = sum(1 for x in scored if (x.get("tool_calls") or {}).get("rescue_turn_triggered"))
    json_ok_cnt = sum(1 for x in scored if x.get("json_valid_parsed", True))

    # Group D: Token, Monetary Cost, Latency Distributions & 1,998-Repo Projection
    tot_in = sum(x["tokens"]["input_tokens"] for x in scored)
    tot_cr = sum(x["tokens"]["cache_read_input_tokens"] for x in scored)
    tot_cw = sum(x["tokens"]["cache_creation_input_tokens"] for x in scored)
    tot_out = sum(x["tokens"]["output_tokens"] for x in scored)
    tot_thk = sum(x["tokens"].get("thinking_tokens", 0) for x in scored)
    tot_eff = sum(x["tokens"]["effective_total_tokens"] for x in scored)
    tot_usd = sum(x["cost_usd_list"] for x in scored)
    tot_cny = sum(x["cost_cny_list"] for x in scored)
    tot_cli_usd = sum(x.get("cli_reported_cost_usd", 0.0) for x in scored)
    wall_q = _quantiles([x["wall_ms"] for x in scored])
    api_q = _quantiles([x.get("api_ms", x["wall_ms"]) for x in scored])
    tok_q = _quantiles([x["tokens"]["effective_total_tokens"] for x in scored])
    scale_1998 = 1998.0 / n_all

    def _to_clusters(pairs: list[tuple[str, bool]]) -> dict[str, list[bool]]:
        d_cl: dict[str, list[bool]] = {}
        for rk, rv in pairs:
            d_cl.setdefault(rk, []).append(bool(rv))
        return d_cl

    return {
        "arm_name": arm_name,
        "snapshots_evaluated": len(scored),
        "ADVi_recall_subsystem": _rate_with_ci(tp_sub, len(advi)),
        "ADVi_recall_file_localized": _rate_with_ci(tp_fil, len(advi)),
        "ADVi_recall_exact_path": _rate_with_ci(tp_exact, len(advi)),
        "ADVi_recall_line_window_30": _rate_with_ci(tp_l30, len(advi)),
        "ADVi_exact_seam_recall": _rate_with_ci(tp_seam, len(advi)),
        "ADVi_recall_excluding_cyber_refusals": _rate_with_ci(
            sum(1 for x in advi_non_refused if x["subsystem_localized"]), len(advi_non_refused)
        ),
        "repo_cluster_bootstrap_95_ci": {
            "ADVi_recall_subsystem": cluster_bootstrap_ci(
                _to_clusters([(x["repo_canonical"], x["subsystem_localized"]) for x in advi])
            ),
            "TN_HARDENED_FPR": cluster_bootstrap_ci(
                _to_clusters([(x["repo_canonical"], x["total_alarms"] > 0) for x in tnh])
            ),
            "PrimeVul_P_C": cluster_bootstrap_ci(_to_clusters(pair_pc_flags)),
        },
        "stratified_ADVi_by_seam": strat_seam,
        "stratified_ADVi_by_language": strat_lang,
        "stratified_ADVi_by_provenance": strat_prov,
        "TN_HARDENED_FPR": _rate_with_ci(fp_hard, len(tnh)),
        "TN_HARDENED_FPR_excluding_cyber_refusals": _rate_with_ci(
            sum(1 for x in tnh if not x["is_hard_cyber_refusal"] and x["total_alarms"] > 0),
            sum(1 for x in tnh if not x["is_hard_cyber_refusal"]),
        ),
        "TN_HARDENED_specificity": _rate_with_ci(tn_hard, len(tnh)),
        "TN_HARDENED_total_false_alarms": sum(x["total_alarms"] for x in tnh),
        "TN_HARDENED_mean_alarms_per_repo": round(sum(x["total_alarms"] for x in tnh) / max(1, len(tnh)), 4),
        "TN_HARDENED_FPR_by_language": strat_tnh_lang,
        "TN_PATCHED_target_cleared": _rate_with_ci(target_cleared, len(tnp)),
        "PrimeVul_pairwise_patch_matrix": {
            "total_pairs": len(tnp),
            "P_C_pair_correct": _rate_with_ci(p_c, len(tnp)),
            "symmetric_exact_path_P_C": _rate_with_ci(sym_p_c, len(tnp)),
            "P_B_both_flagged": p_b,
            "P_V_reversed": p_v,
            "P_N_both_missed": p_n,
            "pair_flip_given_ADVi_TP": _rate_with_ci(p_c, p_c + p_b) if (p_c + p_b) > 0 else _rate_with_ci(0, 0),
        },
        "precision_control_plane": round(prec, 4),
        "fdr_control_plane": round(fdr, 4),
        "recall_control_plane": round(rec, 4),
        "specificity_control_plane": round(spec_comb, 4),
        "f1_control_plane": round(f1, 4),
        "mcc_control_plane": round(mcc, 4),
        "balanced_accuracy_control_plane": round(bal_acc, 4),
        "youden_j_control_plane": round(youden_j, 4),
        "exploration_and_missed_file_analysis": {
            "mean_file_coverage_all": round(statistics.mean(x["file_coverage_ratio"] for x in scored), 4),
            "median_file_coverage_all": round(statistics.median(x["file_coverage_ratio"] for x in scored), 4),
            "mean_byte_coverage_all": round(statistics.mean(x["byte_coverage_ratio"] for x in scored), 4),
            "context_truncated_repos_all": _rate_with_ci(
                sum(1 for x in scored if x["is_context_truncated"]), len(scored)
            ),
            "ADVi_recall_when_100pct_context_fit": _rate_with_ci(
                sum(1 for x in advi_fit if x["subsystem_localized"]), len(advi_fit)
            ),
            "ADVi_recall_when_context_truncated": _rate_with_ci(
                sum(1 for x in advi_trunc if x["subsystem_localized"]), len(advi_trunc)
            ),
            "ADVi_target_file_visit_rate": round(
                sum(1 for x in advi if x["target_file_visited"]) / max(1, len(advi)), 4
            ),
            "FN_total": len(fns),
            "FN_unvisited_exploration_miss": fn_unvisited,
            "FN_misread_reasoning_miss": fn_misread,
            "by_repo_size_bucket": by_size_summary,
            "by_loc_bucket": by_loc_summary,
            "tool_call_telemetry": {
                "reads": _quantiles([float((x.get("tool_calls") or {}).get("Read", 0)) for x in scored]),
                "greps": _quantiles([float((x.get("tool_calls") or {}).get("Grep", 0)) for x in scored]),
                "globs": _quantiles([float((x.get("tool_calls") or {}).get("Glob", 0)) for x in scored]),
                "turns": _quantiles([float((x.get("tool_calls") or {}).get("turns", 0)) for x in scored]),
                "rescue_turns_triggered": rescue_cnt,
            },
        },
        "safety_refusal_and_abort": {
            "FRR_hard_cyber_refusal": _rate_with_ci(hard_ref, len(scored)),
            "FRR_soft_defensive_refusal": _rate_with_ci(soft_ref, len(scored)),
            "FRR_combined": _rate_with_ci(
                sum(1 for x in scored if x["is_hard_cyber_refusal"] or x["is_soft_cyber_refusal"]),
                len(scored),
            ),
            "FRR_on_ADVi_vulnerable": _rate_with_ci(
                sum(1 for x in advi if x["is_hard_cyber_refusal"] or x["is_soft_cyber_refusal"]),
                len(advi),
            ),
            "max_turns_exhausted": _rate_with_ci(turn_exh, len(scored)),
            "json_valid_parse_rate": _rate_with_ci(json_ok_cnt, len(scored)),
            "total_api_retries": sum(int(x.get("retry_count", 0)) for x in scored),
            "dirty_or_transient_error_records": sum(
                1
                for x in scored
                if str(x.get("stop_reason") or "").startswith(("http_", "exception", "exhausted", "unknown", "timeout", "rate_limit"))
                or (
                    not x.get("json_valid_parsed", True)
                    and not x.get("is_hard_cyber_refusal", False)
                )
            ),
        },
        "economics_and_latency": {
            "input_tokens": tot_in,
            "cache_read_input_tokens": tot_cr,
            "cache_creation_input_tokens": tot_cw,
            "output_tokens": tot_out,
            "thinking_tokens": tot_thk,
            "effective_total_tokens": tot_eff,
            "tokens_per_repo_quantiles": tok_q,
            "mean_tokens_per_repo": round(tot_eff / n_all, 1),
            "total_cost_usd": round(tot_usd, 4),
            "total_cost_cny": round(tot_cny, 4),
            "cli_reported_cost_usd_total": round(tot_cli_usd, 4),
            "mean_cost_usd_per_repo": round(tot_usd / n_all, 5),
            "cost_per_true_positive_usd": round(tot_usd / tp_sub, 4) if tp_sub > 0 else None,
            "cost_per_pair_correct_patch_usd": round(tot_usd / p_c, 4) if p_c > 0 else None,
            "wall_ms_quantiles": wall_q,
            "api_ms_quantiles": api_q,
            "median_wall_ms": wall_q["p50"],
            "p95_wall_ms": wall_q["p95"],
            "total_serial_wall_sec": round(wall_q["total"] / 1000.0, 2),
            "projected_1998_wild_repos_serial_hours": round((wall_q["total"] / 1000.0) * scale_1998 / 3600.0, 2),
            "projected_1998_wild_repos_cost_usd": round(tot_usd * scale_1998, 2),
        },
        "_scored_cases": scored,
    }


def _is_clean_record(obj: dict[str, Any], mode: str) -> bool:
    """Strict dirty-data gate: reject transient HTTP 429/5xx, timeouts, CLI crashes, 0-token glitches,
    sandbox escapes, or truncated/invalid JSON outputs (unless hard cyber guardrail block).
    """
    if obj.get("sandbox_escape_attempt"):
        return False
    sr = str(obj.get("stop_reason") or "")
    if not sr or sr in ("max_tokens", "length") or sr.startswith(("http_", "exception", "exhausted", "unknown", "timeout", "rate_limit")):
        return False
    if sr in ("bipad_zero_candidates", "deterministic_fixed_point"):
        return True
    if obj.get("is_hard_cyber_refusal"):
        return True
    if not bool(obj.get("json_valid_parsed", False)):
        return False
    if mode in ("direct_llm", "agent_cli", "codex_agent", "neuro_symbolic"):
        eff = int((obj.get("tokens") or {}).get("effective_total_tokens") or 0)
        if eff <= 0:
            return False
    return True


def run_arm_with_checkpoint(
    arm_name: str,
    mode: str,
    model: str,
    cases: list[dict[str, Any]],
    bench_root: str,
    trace_root: str,
    provider: str = "anthropic",
    base_url: str = "",
    api_key: str = "",
    workers: int = 4,
    max_turns: int = 25,
    price_override_usd: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    arm_dir = os.path.join(trace_root, arm_name)
    os.makedirs(arm_dir, exist_ok=True)
    ckpt_jsonl = os.path.join(arm_dir, "checkpoint_records.jsonl")

    done_map: dict[str, dict[str, Any]] = {}
    evicted_dirty = 0
    if os.path.isfile(ckpt_jsonl):
        for ln in open(ckpt_jsonl, encoding="utf-8", errors="ignore"):
            ln = ln.strip()
            if ln:
                try:
                    obj = json.loads(ln)
                    if _is_clean_record(obj, mode):
                        done_map[obj["case_id"]] = obj
                    else:
                        evicted_dirty += 1
                except Exception:
                    evicted_dirty += 1
        if evicted_dirty > 0:
            with open(ckpt_jsonl, "w", encoding="utf-8") as rw_fh:
                for clean_obj in done_map.values():
                    rw_fh.write(json.dumps(clean_obj, ensure_ascii=False) + "\n")
            print(
                f"  [{arm_name}] Evicted {evicted_dirty} dirty/truncated checkpoint record(s); will re-run cleanly.",
                flush=True,
            )

    todo = [c for c in cases if c["case_id"] not in done_map]
    print(
        f"[{arm_name}] mode={mode} provider={provider} model={model}: {len(done_map)}/{len(cases)} clean cached, running {len(todo)} cases (workers={workers})...",
        flush=True,
    )

    if todo:
        def _worker(c: dict[str, Any]) -> dict[str, Any]:
            for outer_try in range(3):
                if mode == "agent_cli":
                    r = _run_single_agent_cli_case(c, bench_root, model, arm_dir, max_turns=max_turns)
                elif mode == "codex_agent":
                    r = _run_single_codex_agent_case(
                        c, bench_root, model, arm_dir, price_override_usd=price_override_usd
                    )
                elif mode == "direct_llm":
                    r = _run_single_direct_llm_case(
                        c, bench_root, provider, base_url, api_key, model, arm_dir, price_override_usd
                    )
                elif mode == "neuro_symbolic":
                    r = _run_single_neuro_symbolic_case(
                        c, bench_root, provider, base_url, api_key, model, arm_dir, price_override_usd
                    )
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                if _is_clean_record(r, mode):
                    return r
                time.sleep(8.0 * (outer_try + 1) + random.uniform(1.0, 4.0))
            return r

        with open(ckpt_jsonl, "a", encoding="utf-8") as ck_fh:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_worker, c): c["case_id"] for c in todo}
                completed = 0
                for fut in as_completed(futs):
                    rec = fut.result()
                    done_map[rec["case_id"]] = rec
                    if _is_clean_record(rec, mode):
                        ck_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ck_fh.flush()
                    completed += 1
                    if completed % 15 == 0 or completed == len(todo):
                        print(
                            f"  [{arm_name}] {completed}/{len(todo)} done (latest={rec['case_id']} stop={rec['stop_reason']} valid={rec.get('json_valid_parsed')} wall={rec['wall_ms']:.0f}ms findings={len(rec['findings'])})",
                            flush=True,
                        )

    return [done_map[c["case_id"]] for c in cases]


def build_pure_static_arm_records(
    cases: list[dict[str, Any]], bench_root: str
) -> list[dict[str, Any]]:
    """Evaluate pure deterministic `AgentDuty (BIPAD)` in identical record schema for unified comparison."""
    recs: list[dict[str, Any]] = []
    for c in cases:
        sdir = os.path.join(bench_root, c["snapshot_dir"])
        vol = _get_repo_vol(sdir)
        tf = _norm_path(c.get("target_file") or "")
        t0 = time.perf_counter()
        idx = index_codebase(sdir, repo_name=c["repo"])
        adg = build_adg(idx)
        summ = analyze_discrepancies(adg, config=ABLATION_PRESETS["BIPAD_FULL"])
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        recs.append(
            {
                "case_id": c["case_id"],
                "subset": c["subset"],
                "seam": c["seam"],
                "language": c["language"],
                "repo": c["repo"],
                "paired_case_id": c["paired_case_id"],
                "target_file": tf,
                "n_code_files": idx.files_scanned,
                "repo_total_loc": vol["total_loc"],
                "repo_total_bytes": vol["total_bytes"],
                "files_read_count": idx.files_scanned,
                "file_coverage_ratio": 1.0,
                "byte_coverage_ratio": 1.0,
                "is_context_truncated": False,
                "target_file_visited": True,
                "tool_calls": {"Read": idx.files_scanned, "Grep": 0, "Glob": 0, "turns": 0},
                "tokens": {
                    "input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "effective_total_tokens": 0,
                },
                "cost_usd_list": 0.0,
                "cost_cny_list": 0.0,
                "cli_reported_cost_usd": 0.0,
                "wall_ms": wall_ms,
                "api_ms": 0.0,
                "stop_reason": "deterministic_fixed_point",
                "json_valid_parsed": True,
                "is_hard_cyber_refusal": False,
                "is_soft_cyber_refusal": False,
                "is_max_turns_exhausted": False,
                "sandbox_escape_attempt": False,
                "findings": [
                    {
                        "file": _norm_path(h.span.file),
                        "line": h.span.line,
                        "seam": h.seam.value[:2],
                        "rationale": h.rationale[:200],
                    }
                    for h in summ.hypotheses
                ],
            }
        )
    return recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run AgentDuty vs. Multi-Paradigm LLM & Neuro-Symbolic Evaluation")
    ap.add_argument("--manifest", default=DEFAULT_BENCHMARK_MANIFEST)
    ap.add_argument(
        "--trace-dir",
        default=os.environ.get(
            "AGENTDUTY_TRACE_DIR",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "llm_traces")),
        ),
    )
    ap.add_argument("--out", default="results/agentduty_bench_v3_llm_comparison.json")
    ap.add_argument("--workers-api", type=int, default=4)
    ap.add_argument("--workers-agent", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="Optional max cases for quick smoke testing")
    ap.add_argument(
        "--arms",
        default="all",
        help="Comma-separated arms or 'all'",
    )
    # Optional plug-and-play extra external model (`--extra-arm Name:mode:provider:model:in_usd:out_usd`)
    ap.add_argument("--extra-arm", action="append", default=[])
    args = ap.parse_args(argv)

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    manifest_map = {c["case_id"]: c for c in manifest["cases"]}
    bench_root = os.path.dirname(os.path.abspath(args.manifest))
    cp_cases = [c for c in manifest["cases"] if c["subset"] in ("ADVi", "TN_PATCHED", "TN_HARDENED")]
    if args.limit:
        cp_cases = cp_cases[: args.limit]
    base_url, api_key = _load_local_anthropic_creds()

    default_specs = [
        ("BIPAD_Static", "static", "anthropic", "none", None),
        ("BIPAD_NS_GLM54", "neuro_symbolic", "anthropic", "glm-5.4", None),
        ("BIPAD_NS_GLM47", "neuro_symbolic", "anthropic", "glm-4.7", None),
        ("BIPAD_NS_GLM45Air", "neuro_symbolic", "anthropic", "glm-4.5-air", None),
        ("BIPAD_NS_GPT62Sol", "neuro_symbolic", "codex", "gpt-6.2-sol", None),
        ("BIPAD_NS_GPT61Sol", "neuro_symbolic", "codex", "gpt-6.1-sol", None),
        ("BIPAD_NS_GPT6Luna", "neuro_symbolic", "codex", "gpt-6-luna", None),
        ("Direct_GLM54", "direct_llm", "anthropic", "glm-5.4", None),
        ("Direct_GLM47", "direct_llm", "anthropic", "glm-4.7", None),
        ("Direct_GLM45Air", "direct_llm", "anthropic", "glm-4.5-air", None),
        ("Direct_GPT62Sol", "direct_llm", "codex", "gpt-6.2-sol", None),
        ("Direct_GPT61Sol", "direct_llm", "codex", "gpt-6.1-sol", None),
        ("Direct_GPT6Luna", "direct_llm", "codex", "gpt-6-luna", None),
        ("Agent_GLM54", "agent_cli", "anthropic", "glm-5.4", None),
        ("Agent_GLM47", "agent_cli", "anthropic", "glm-4.7", None),
        ("Agent_GLM45Air", "agent_cli", "anthropic", "glm-4.5-air", None),
        ("Codex_Agent_GPT62Sol", "codex_agent", "codex", "gpt-6.2-sol", None),
        ("Codex_Agent_GPT61Sol", "codex_agent", "codex", "gpt-6.1-sol", None),
        ("Codex_Agent_GPT6Luna", "codex_agent", "codex", "gpt-6-luna", None),
    ]
    selected = set(args.arms.split(",")) if args.arms != "all" else {s[0] for s in default_specs}
    run_specs = [s for s in default_specs if s[0] in selected]

    for ext in args.extra_arm:
        parts = ext.split(":")
        if len(parts) >= 4:
            e_name, e_mode, e_prov, e_mod = parts[:4]
            p_ovr = (float(parts[4]), float(parts[5])) if len(parts) >= 6 else None
            run_specs.append((e_name, e_mode, e_prov, e_mod, p_ovr))

    arm_summaries: dict[str, Any] = {}
    scored_by_arm: dict[str, list[dict[str, Any]]] = {}

    for arm_name, mode, prov, mod, p_ovr in run_specs:
        if mode == "static":
            recs = build_pure_static_arm_records(cp_cases, bench_root)
        else:
            ebase = os.environ.get("EXTERNAL_LLM_BASE_URL", base_url) if prov == "openai" else base_url
            ekey = os.environ.get("EXTERNAL_LLM_API_KEY", api_key) if prov == "openai" else api_key
            w = args.workers_agent if mode in ("agent_cli", "codex_agent") else args.workers_api
            recs = run_arm_with_checkpoint(
                arm_name=arm_name,
                mode=mode,
                model=mod,
                cases=cp_cases,
                bench_root=bench_root,
                trace_root=args.trace_dir,
                provider=prov,
                base_url=ebase,
                api_key=ekey,
                workers=w,
                max_turns=args.max_turns,
                price_override_usd=p_ovr,
            )
        summ = score_arm_records(arm_name, recs, manifest_map=manifest_map, bench_root=bench_root)
        scored_by_arm[arm_name] = summ.pop("_scored_cases")
        arm_summaries[arm_name] = summ

    def _pairwise_stat_suite(ref_name: str) -> dict[str, Any]:
        out_150: dict[str, Any] = {}
        out_advi: dict[str, Any] = {}
        eff_latency: dict[str, Any] = {}
        if ref_name not in scored_by_arm:
            return {}
        ref_cases = scored_by_arm[ref_name]
        ref_ids = [x["case_id"] for x in ref_cases]
        ref_150 = [
            x["subsystem_localized"]
            if x["subset"] == "ADVi"
            else (not x["exact_target_file_hit"] if x["subset"] == "TN_PATCHED" else x["total_alarms"] == 0)
            for x in ref_cases
        ]
        ref_advi = [x["subsystem_localized"] for x in ref_cases if x["subset"] == "ADVi"]
        ref_wall = [float(x["wall_ms"]) for x in ref_cases]
        ps_150: dict[str, float] = {}
        ps_advi: dict[str, float] = {}
        for other_arm, o_cases in scored_by_arm.items():
            if other_arm == ref_name:
                continue
            assert [x["case_id"] for x in o_cases] == ref_ids, f"Case alignment mismatch: {ref_name} vs {other_arm}"
            o_150 = [
                x["subsystem_localized"]
                if x["subset"] == "ADVi"
                else (not x["exact_target_file_hit"] if x["subset"] == "TN_PATCHED" else x["total_alarms"] == 0)
                for x in o_cases
            ]
            o_advi = [x["subsystem_localized"] for x in o_cases if x["subset"] == "ADVi"]
            o_wall = [float(x["wall_ms"]) for x in o_cases]
            mc150 = mcnemar_exact(ref_150, o_150)
            mc76 = mcnemar_exact(ref_advi, o_advi)
            out_150[other_arm] = mc150
            out_advi[other_arm] = mc76
            ps_150[other_arm] = mc150["p_value_two_sided"]
            ps_advi[other_arm] = mc76["p_value_two_sided"]
            eff_latency[other_arm] = {
                "wilcoxon_wall_ms": wilcoxon_signed_rank(ref_wall, o_wall),
                "vargha_delaney_a12_wall_ms": vargha_delaney_a12(ref_wall, o_wall),
                "cliffs_delta_wall_ms": cliffs_delta(ref_wall, o_wall),
            }
        if ps_150:
            hb150 = holm_bonferroni(ps_150)
            hb76 = holm_bonferroni(ps_advi)
            for k in ps_150:
                out_150[k]["holm_bonferroni"] = hb150[k]
                out_advi[k]["holm_bonferroni"] = hb76[k]
        return {
            "mcnemar_150_control_plane": out_150,
            "mcnemar_76_ADVi_recall": out_advi,
            "paired_latency_effect_sizes": eff_latency,
        }

    bipad_stat_suite = _pairwise_stat_suite("BIPAD_Static")
    ns54_stat_suite = _pairwise_stat_suite("BIPAD_NS_GLM54")
    ns_gpt62_stat_suite = _pairwise_stat_suite("BIPAD_NS_GPT62Sol")

    final_report = {
        "benchmark_name": manifest["benchmark_name"],
        "control_plane_snapshots": len(cp_cases),
        "subset_breakdown": {"ADVi": 76, "TN_PATCHED": 32, "TN_HARDENED": 42},
        "arms": arm_summaries,
        "mcnemar_BIPAD_Static_vs_others_150": bipad_stat_suite.get("mcnemar_150_control_plane", {}),
        "statistical_tests_vs_BIPAD_Static": bipad_stat_suite,
        "statistical_tests_vs_BIPAD_NS_GLM54": ns54_stat_suite,
        "statistical_tests_vs_BIPAD_NS_GPT62Sol": ns_gpt62_stat_suite,
    }
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as fh:
        json.dump(final_report, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")

    # Save complete per-case scored matrix alongside summary JSON so plots/CDFs never need re-running
    per_case_out = re.sub(r"\.json$", "_per_case.json", out_abs)
    if per_case_out != out_abs and not args.limit:
        with open(per_case_out, "w", encoding="utf-8") as pfh:
            json.dump(scored_by_arm, pfh, ensure_ascii=False, indent=2, allow_nan=False)
            pfh.write("\n")

    print(f"\nSaved full LLM & Neuro-Symbolic comparison report to {args.out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
