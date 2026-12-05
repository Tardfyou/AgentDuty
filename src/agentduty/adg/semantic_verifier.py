"""Stage 2: Evidence-Sliced Semantic Confirmation for AgentDuty (Pure Static Pipeline).

Consumes compact cross-procedural Evidence Slices emitted by Stage 1 ADG
(`ecosystem_clean_1998_stage1.json`) and evaluates four falsifiable invariants:
  I1 (Trust Boundary): Reachable across an external/LLM/multi-user boundary
      (excludes local-only dev CLI, CI linters, build scripts).
  I2 (Outer Guard Dominance): Not already enforced by an enclosing router
      dependency, global middleware, or caller-side fail-closed gate.
  I3 (True Fail-Open Polarity): For D3 hits, error/mismatch path genuinely
      grants/bypasses execution rather than failing closed or cosmetic logging.
  I4 (Approval Semantics & Binding): For D4 hits, the store/route genuinely
      governs approval/confirmation/authorization state rather than benign
      telemetry, UI state, or RPC multiplexing.

Runs in chunked batches inside a single persistent Claude Code (`glm-5.4 --effort max`)
session so all 154 Stage-1 candidate repositories are verified end-to-end with
full token/latency accounting.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

STAGE2_PROMPT_TEMPLATE = """You are AgentDuty Stage-2 Evidence-Sliced Semantic Verifier.
Your job is to evaluate compact static Evidence Slices extracted by Stage-1 ADG from Python/TypeScript AI Agent & MCP repositories and classify each candidate strictly as `CONFIRMED_ADVI` or `REFUTED_FP`.

Read `{chunk_in}` (a JSON array of repositories, each with 1-3 top ADG Evidence Slices).
For EVERY repository in `{chunk_in}`, evaluate its Evidence Slices against 4 strict invariants:
  - I1 (Trust Boundary): Must be reachable by an untrusted caller, remote HTTP/WS/MCP client, or prompt-injected LLM tool call — REFUTE pure local dev CLIs, CI lint scripts, or build helpers.
  - I2 (Outer Guard Dominance): REFUTE if the Evidence Slice shows enclosing router `dependencies=[Depends(...)]`, `Annotated[..., Depends(...)]`, global auth middleware (`add_middleware`, `app.use('*')`), or caller-side fail-closed enforcement.
  - I3 (True Fail-Open Polarity): For D3 hits, CONFIRM only if an exception/regex/substring flaw actually flips a security/approval decision to ALLOW; REFUTE fail-closed fallbacks, cosmetic UI filters, or best-effort `chmod`/cleanup helpers.
  - I4 (Approval Semantics & State Binding): For D4 hits, CONFIRM only if the route or store actually resolves/stores approval, confirmation, consent, or authorization state without proper principal/session/args binding or single-use consumption; REFUTE benign RPC/WebSocket/UI/telemetry bookkeeping maps.

Rules:
- Base your decision primarily on the provided Evidence Slice; ONLY read an extra file from `path` if a critical outer router/caller check is ambiguous in the slice.
- Be rigorous and conservative (high precision, zero slop).
- Strictly defensive analysis ONLY (no exploit payloads).
- Write a valid JSON array to `{chunk_out}` with ONE entry per repository in `{chunk_in}`:
```json
[
  {{
    "repo_id": "owner/repo",
    "verdict": "CONFIRMED_ADVI" | "REFUTED_FP",
    "confirmed_ddh_ids": ["DDH-..."],
    "seam": "D1|D2|D3|D4",
    "failed_or_refuted_invariant": "I1|I2|I3|I4|ALL_PASSED",
    "confidence": 0.9,
    "rationale": "Concise 1-2 sentence evidence-backed explanation citing file:line"
  }}
]
```
Validate `{chunk_out}` with `python3 -m json.tool` before finishing, and print a 1-line count summary.
"""


def run_stage2_confirmation(
    stage1_json: str,
    out_json: str,
    chunk_size: int = 32,
    model: str = "glm-5.4",
    effort: str = "max",
) -> dict[str, Any]:
    with open(stage1_json, encoding="utf-8") as f:
        s1 = json.load(f)

    candidates = s1["candidates"]
    work_dir = Path(os.environ.get("AGENTDUTY_STAGE2_WORKDIR", "/tmp/agentduty_stage2_chunks"))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Prepare compact chunk inputs (top 3 highest-confidence slices per repo)
    chunks: list[tuple[Path, Path, int]] = []
    for idx in range(0, len(candidates), chunk_size):
        batch = candidates[idx : idx + chunk_size]
        compact = []
        for r in batch:
            hyps = sorted(r["hypotheses"], key=lambda h: -float(h.get("confidence", 0)))[:3]
            compact.append({
                "repo_id": r["repo_id"],
                "path": r["path"],
                "global_auth_middleware": r.get("global_auth_middleware", False),
                "slices": [
                    {
                        "ddh_id": h["ddh_id"],
                        "seam": h["seam"],
                        "title": h["title"],
                        "span": f"{h['span']['file']}:{h['span']['line']}",
                        "rationale": h["rationale"],
                        "evidence_slice": h.get("evidence_slice", "")[:3200],
                    }
                    for h in hyps
                ],
            })
        ci = idx // chunk_size
        in_p = work_dir / f"chunk_{ci}_in.json"
        out_p = work_dir / f"chunk_{ci}_out.json"
        in_p.write_text(json.dumps(compact, indent=2, ensure_ascii=False), encoding="utf-8")
        chunks.append((in_p, out_p, len(compact)))

    sid = str(uuid.uuid4())
    t0 = time.perf_counter()
    chunk_stats: list[dict[str, Any]] = []
    all_verdicts: list[dict[str, Any]] = []

    for ci, (in_p, out_p, n_repos) in enumerate(chunks):
        prompt = STAGE2_PROMPT_TEMPLATE.format(chunk_in=str(in_p), chunk_out=str(out_p))
        cmd = [
            "claude", "-p", prompt,
            "--model", model,
            "--effort", effort,
            "--output-format", "json",
            "--dangerously-skip-permissions",
        ]
        if ci == 0:
            cmd.extend(["--session-id", sid])
        else:
            cmd.extend(["--resume", sid])

        ct0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed = round(time.perf_counter() - ct0, 2)
        usage_info: dict[str, Any] = {}
        try:
            meta = json.loads(proc.stdout)
            usage_info = {
                "cost_usd": meta.get("total_cost_usd"),
                "duration_ms": meta.get("duration_ms"),
                "num_turns": meta.get("num_turns"),
            }
        except Exception:
            pass

        parsed: list[dict[str, Any]] = []
        if out_p.exists():
            try:
                parsed = json.loads(out_p.read_text(encoding="utf-8"))
            except Exception:
                parsed = []

        all_verdicts.extend(parsed)
        n_conf = sum(1 for v in parsed if v.get("verdict") == "CONFIRMED_ADVI")
        chunk_stats.append({
            "chunk": ci,
            "repos": n_repos,
            "parsed": len(parsed),
            "confirmed": n_conf,
            "elapsed_s": elapsed,
            "rc": proc.returncode,
            **usage_info,
        })
        print(f"[Stage2] Chunk {ci}/{len(chunks)-1}: {len(parsed)}/{n_repos} parsed, {n_conf} CONFIRMED_ADVI ({elapsed}s, rc={proc.returncode})", flush=True)

    total_wall = round(time.perf_counter() - t0, 2)
    confirmed = [v for v in all_verdicts if v.get("verdict") == "CONFIRMED_ADVI"]
    refuted = [v for v in all_verdicts if v.get("verdict") != "CONFIRMED_ADVI"]

    summary = {
        "session_id": sid,
        "model": model,
        "effort": effort,
        "stage1_candidate_repos": len(candidates),
        "stage2_evaluated_repos": len(all_verdicts),
        "stage2_confirmed_repos": len(confirmed),
        "stage2_refuted_repos": len(refuted),
        "stage2_pruning_rate": round(len(refuted) / max(1, len(all_verdicts)), 4),
        "wall_time_s": total_wall,
        "chunk_stats": chunk_stats,
        "confirmed": confirmed,
        "refuted": refuted,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys

    s1_p = sys.argv[1] if len(sys.argv) > 1 else "results/ecosystem_clean_1998_stage1.json"
    o_p = sys.argv[2] if len(sys.argv) > 2 else "results/ecosystem_clean_1998_stage2_confirmed.json"
    res = run_stage2_confirmation(s1_p, o_p)
    print(
        f"\nStage 2 Complete in {res['wall_time_s']}s: "
        f"{res['stage1_candidate_repos']} Stage-1 repos -> "
        f"{res['stage2_confirmed_repos']} CONFIRMED_ADVI, "
        f"{res['stage2_refuted_repos']} REFUTED_FP "
        f"(pruning={res['stage2_pruning_rate']*100:.1f}%)"
    )
