"""Unified Command-Line Interface for AgentDuty (Polyglot Static ADG Analyzer)."""

from __future__ import annotations

import argparse
import json
import sys

from .adg import analyze_discrepancies, build_adg, index_codebase
from .adg.evidence_slicer import extract_evidence_slice
from .eval import (
    DEFAULT_BENCHMARK_MANIFEST,
    curate_pools,
    run_efficiency_and_onboarding_benchmark,
    run_llm_benchmark_cli,
    run_real_benchmark_evaluation,
    scan_repository_pool,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentduty",
        description="AgentDuty: Polyglot Static Approval Duty Graph (ADG) Auditing for AI Agent Frameworks and MCP Servers",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Extract polyglot ADG and D1-D4 discrepancy hypotheses for a codebase")
    p_an.add_argument("path", help="Path to Python/TypeScript package or repository root")
    p_an.add_argument("--name", default=None, help="Logical repository name")
    p_an.add_argument("--with-slices", action="store_true", help="Attach cross-procedural witness code slices")
    p_an.add_argument("--out", default=None, help="Optional output JSON path")

    p_bm = sub.add_parser("bench", help="Run AgentDuty-Bench head-to-head static evaluation")
    p_bm.add_argument("--manifest", default=DEFAULT_BENCHMARK_MANIFEST, help="Path to benchmark manifest.json")
    p_bm.add_argument("--out", default=None, help="Output JSON path")

    p_llm = sub.add_parser("llm-bench", help="Run blind multi-paradigm LLM & Neuro-Symbolic evaluation")

    p_cur = sub.add_parser("curate-corpus", help="Run deterministic non-circular corpus curation over repository pools")
    p_cur.add_argument("pool_roots", nargs="+", help="One or more pool directories (`[label=]path`)")
    p_cur.add_argument("--out", default=None, help="Output JSON path")

    p_eco = sub.add_parser("scan-pool", help="Run parallel polyglot ADG scan across one or more ecosystem pools")
    p_eco.add_argument("pool_roots", nargs="+", help="One or more pool directories")
    p_eco.add_argument("--limit", type=int, default=None, help="Max repositories to scan")
    p_eco.add_argument("--workers", type=int, default=12, help="Worker processes")
    p_eco.add_argument("--out", default=None, help="Output JSON path")

    p_eff = sub.add_parser("efficiency-bench", help="Run RQ4 stage-latency, memory, and framework-onboarding evaluation")
    p_eff.add_argument("--manifest", default=DEFAULT_BENCHMARK_MANIFEST, help="Path to benchmark manifest.json")
    p_eff.add_argument("--workers", type=int, default=12, help="Worker processes for heap measurement")
    p_eff.add_argument("--out", default=None, help="Output JSON path")

    raw_argv = sys.argv[1:] if argv is None else argv
    if raw_argv and raw_argv[0] == "llm-bench":
        fwd = raw_argv[1:]
        if fwd and fwd[0] == "--":
            fwd = fwd[1:]
        return run_llm_benchmark_cli(fwd)

    args = parser.parse_args(raw_argv)

    if args.cmd == "analyze":
        idx = index_codebase(args.path, repo_name=args.name)
        adg = build_adg(idx)
        summary = analyze_discrepancies(adg)
        payload = summary.to_dict()
        if args.with_slices:
            payload["hypotheses"] = [
                extract_evidence_slice(args.path, h, idx=idx)
                for h in payload["hypotheses"]
            ]
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        print(text)
        return 0

    if args.cmd == "bench":
        res = run_real_benchmark_evaluation(
            manifest_path=args.manifest,
            output_json=args.out,
        )
        print(json.dumps(res["head_to_head_metrics"], ensure_ascii=False, indent=2))
        print("\nMcNemar Exact Tests (AgentDuty vs Baselines on ADVi):")
        print(json.dumps(res["mcnemar_agentduty_vs_baselines_ADVi"], ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "llm-bench":
        fwd = list(args.llm_args)
        if fwd and fwd[0] == "--":
            fwd = fwd[1:]
        return run_llm_benchmark_cli(fwd)

    if args.cmd == "curate-corpus":
        pools: list[tuple[str, str]] = []
        for idx_p, spec in enumerate(args.pool_roots):
            if "=" in spec:
                lbl, pth = spec.split("=", 1)
                pools.append((lbl, pth))
            else:
                pools.append((f"pool_{idx_p + 1}", spec))
        res = curate_pools(pools)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(res, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        print(json.dumps({"raw_discovered": res["raw_discovered"], "funnel_counts": res["funnel_counts"]}, indent=2))
        return 0

    if args.cmd == "scan-pool":
        roots = args.pool_roots[0] if len(args.pool_roots) == 1 else args.pool_roots
        res = scan_repository_pool(
            roots,
            limit=args.limit,
            workers=args.workers,
            output_json=args.out,
        )
        print(json.dumps(res["funnel"], ensure_ascii=False, indent=2))
        print("FN Screening Audit:", json.dumps(res["false_negative_screening_audit"], ensure_ascii=False, indent=2))
        print("Seam distribution:", json.dumps(res["seam_distribution"], ensure_ascii=False))
        return 0

    if args.cmd == "efficiency-bench":
        res = run_efficiency_and_onboarding_benchmark(
            manifest_json=args.manifest,
            output_json=args.out,
            workers=args.workers,
        )
        print(json.dumps(res["stage_breakdown_170"], ensure_ascii=False, indent=2))
        print(json.dumps(res["framework_onboarding_lofo"], ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
