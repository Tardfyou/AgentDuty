"""Real-World Pinned Repository Benchmark Runner (`AgentDuty-Bench v3.0`).

Evaluates `AgentDuty` head-to-head against:
  1. `TaintP2X-Strict` (ICSE'26 `.pysa` LLM-source-to-sink taint analyzer ignoring gates)
  2. `TaintP2X-GateSan` (ICSE'26 `.pysa` taint analyzer trusting approval checks on chain as sanitizers)
  3. `StaticRules-10` (`CLAWAUDIT` / Semgrep-style 10-rule regex & AST anti-pattern baseline)

over commit-pinned, `>= 500★` Python & TypeScript repository snapshots declared in
`benchmark/manifest.json`:
  - `ADVi`: Real vulnerable approval-duty snapshots across `D1`..`D4` (`CVE_GHSA`, `MAINTAINER_PATCHED`, `REPRODUCED_ISSUE`)
  - `TN_PATCHED`: 100%-paired upstream-patched twins of `ADVi` cases
  - `TN_HARDENED`: Stratified high-star hardened Agent SDK & MCP Server negative controls
  - `P2Xi_DATA`: Official `TaintP2X` (ICSE'26) data-plane injection benchmark repositories
"""

from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any

from ..adg import ABLATION_PRESETS, analyze_discrepancies, build_adg, index_codebase
from ..baselines import TaintP2XAnalyzer, run_static_rules_baseline
from .stats import cluster_bootstrap_ci, holm_bonferroni, mcnemar_exact, wilson_ci

DEFAULT_BENCHMARK_MANIFEST = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "benchmark", "manifest.json")
)


def _norm_path(p: str) -> str:
    return p.replace("\\", "/").lstrip("./")


def _same_subsystem(hit_file: str, target_file: str) -> bool:
    """Check whether `hit_file` resides in the same package/subsystem as `target_file`."""
    hf = _norm_path(hit_file)
    tf = _norm_path(target_file)
    if not hf or not tf:
        return False
    if hf == tf or os.path.basename(hf) == os.path.basename(tf):
        return True
    h_dir = os.path.dirname(hf)
    t_dir = os.path.dirname(tf)
    if h_dir == t_dir or h_dir.startswith(t_dir + "/") or t_dir.startswith(h_dir + "/"):
        return True
    # Top-2 package prefix match (e.g., `supabase_mcp/core` vs `supabase_mcp/tools`, `src/agents/*`)
    h_parts = [x for x in hf.split("/") if x]
    t_parts = [x for x in tf.split("/") if x]
    depth = 2 if (t_parts and t_parts[0] in ("src", "packages", "libs", "apps", "extensions", "api")) else 1
    if len(h_parts) >= depth and len(t_parts) >= depth and h_parts[:depth] == t_parts[:depth]:
        return True
    return False


def _same_exact_or_leaf_file(hit_file: str, target_file: str) -> bool:
    """Strict file/leaf-module match against `target_file`."""
    hf = _norm_path(hit_file)
    tf = _norm_path(target_file)
    if not hf or not tf:
        return False
    if hf == tf or os.path.basename(hf) == os.path.basename(tf):
        return True
    return os.path.dirname(hf) == os.path.dirname(tf) and os.path.dirname(tf) != ""


def _rate_with_ci(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n)
    return {
        "hits": k,
        "total": n,
        "rate": round(k / n, 4) if n else 0.0,
        "wilson_95_ci": [lo, hi],
    }


def run_real_benchmark_evaluation(
    manifest_path: str = DEFAULT_BENCHMARK_MANIFEST,
    output_json: str | None = None,
) -> dict[str, Any]:
    """Execute full head-to-head evaluation on `AgentDuty-Bench v2.0`."""
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)

    bench_root = os.path.dirname(os.path.abspath(manifest_path))
    cases: list[dict[str, Any]] = manifest["cases"]

    # Enforce USENIX Security benchmark integrity invariants before scoring
    assert len(cases) == manifest["total_cases"], "manifest total_cases mismatch"
    assert min(c["stars"] for c in cases) >= 500, "benchmark contains <500-star repository"
    assert all(c["provenance_channel"] != "INTERNAL_POC_AUDIT" for c in cases), "unverified provenance channel"
    assert all(
        c["paired_case_id"] is not None for c in cases if c["subset"] == "TN_PATCHED"
    ), "unpaired TN_PATCHED control"

    tp2x = TaintP2XAnalyzer()
    tools = ("AgentDuty", "TaintP2X_Strict", "TaintP2X_GateSan", "StaticRules_10")

    per_case_records: list[dict[str, Any]] = []
    latencies_ms: dict[str, list[float]] = {t: [] for t in tools}
    ablation_per_case: dict[str, list[dict[str, Any]]] = {k: [] for k in ABLATION_PRESETS}
    ivfg_metrics_list: list[dict[str, Any]] = []

    for c in cases:
        cid = c["case_id"]
        sdir = os.path.join(bench_root, c["snapshot_dir"])
        tf = c.get("target_file") or ""
        seam = c["seam"]

        # 1. AgentDuty polyglot IVFG + BIPAD analysis
        t0 = time.perf_counter()
        idx = index_codebase(sdir, repo_name=c["repo"])
        adg = build_adg(idx)
        summ = analyze_discrepancies(adg, config=ABLATION_PRESETS["BIPAD_FULL"])
        t_ad = (time.perf_counter() - t0) * 1000.0
        latencies_ms["AgentDuty"].append(t_ad)
        ivfg_metrics_list.append(summ.ivfg_metrics)

        # Evaluate all 6 BIPAD ablation presets reusing prebuilt `adg`
        for ab_name, ab_cfg in ABLATION_PRESETS.items():
            ab_summ = summ if ab_name == "BIPAD_FULL" else analyze_discrepancies(adg, config=ab_cfg)
            ab_h = ab_summ.hypotheses
            ab_sub = [h for h in ab_h if _same_subsystem(h.span.file, tf)] if tf else list(ab_h)
            ab_fil = [h for h in ab_h if _same_exact_or_leaf_file(h.span.file, tf)] if tf else []
            ab_ex = [h for h in ab_h if tf and _norm_path(h.span.file) == _norm_path(tf)]
            ablation_per_case[ab_name].append(
                {
                    "case_id": cid,
                    "subset": c["subset"],
                    "seam": seam,
                    "paired_case_id": c["paired_case_id"],
                    "total_alarms": len(ab_h),
                    "subsystem_localized": len(ab_sub) > 0,
                    "file_localized": len(ab_fil) > 0,
                    "exact_target_file_hit": len(ab_ex) > 0,
                    "demand_pruned_ratio": ab_summ.ivfg_metrics.get("demand_pruned_ratio", 0.0),
                }
            )

        ad_hyps = summ.hypotheses
        ad_subsys = [h for h in ad_hyps if _same_subsystem(h.span.file, tf)] if tf else list(ad_hyps)
        ad_file = [h for h in ad_hyps if _same_exact_or_leaf_file(h.span.file, tf)] if tf else []
        ad_exact_target_only = [
            h for h in ad_hyps if tf and _norm_path(h.span.file) == _norm_path(tf)
        ]
        ad_seam = [h for h in ad_hyps if seam != "NONE" and h.seam.value.startswith(seam)]

        # 2. TaintP2X (.pysa) Strict & GateSan baselines
        t1 = time.perf_counter()
        tp_res = tp2x.analyze_repo(sdir, repo_name=c["repo"], prebuilt_adg=adg)
        t_p2x = (time.perf_counter() - t1) * 1000.0
        latencies_ms["TaintP2X_Strict"].append(t_p2x)
        latencies_ms["TaintP2X_GateSan"].append(t_p2x)

        p2x_strict_subsys = (
            [p for p in tp_res.pruned_paths_strict if _same_subsystem(p.sink_file, tf)]
            if tf
            else list(tp_res.pruned_paths_strict)
        )
        p2x_strict_file = [
            p for p in tp_res.pruned_paths_strict if tf and _same_exact_or_leaf_file(p.sink_file, tf)
        ]
        p2x_strict_exact = [
            p for p in tp_res.pruned_paths_strict if tf and _norm_path(p.sink_file) == _norm_path(tf)
        ]

        p2x_gate_subsys = (
            [p for p in tp_res.pruned_paths_trusting_gates if _same_subsystem(p.sink_file, tf)]
            if tf
            else list(tp_res.pruned_paths_trusting_gates)
        )
        p2x_gate_file = [
            p for p in tp_res.pruned_paths_trusting_gates if tf and _same_exact_or_leaf_file(p.sink_file, tf)
        ]
        p2x_gate_exact = [
            p for p in tp_res.pruned_paths_trusting_gates if tf and _norm_path(p.sink_file) == _norm_path(tf)
        ]

        # 3. 10-Rule Static Anti-Pattern Baseline
        t2 = time.perf_counter()
        sr_res = run_static_rules_baseline(sdir, max_files=1500)
        t_sr = (time.perf_counter() - t2) * 1000.0
        latencies_ms["StaticRules_10"].append(t_sr)

        sr_all_hits = sr_res["hits"]
        sr_subsys = [h for h in sr_all_hits if _same_subsystem(h["file"], tf)] if tf else list(sr_all_hits)
        sr_file = [h for h in sr_all_hits if tf and _same_exact_or_leaf_file(h["file"], tf)]
        sr_exact = [h for h in sr_all_hits if tf and _norm_path(h["file"]) == _norm_path(tf)]

        per_case_records.append(
            {
                "case_id": cid,
                "subset": c["subset"],
                "seam": seam,
                "language": c["language"],
                "repo": c["repo"],
                "repo_canonical": str(c.get("repo_canonical") or c["repo"]).lower(),
                "stars": c["stars"],
                "paired_case_id": c["paired_case_id"],
                "provenance_channel": c["provenance_channel"],
                "target_file": tf,
                "files_scanned": idx.files_scanned,
                "AgentDuty": {
                    "total_alarms": len(ad_hyps),
                    "subsystem_localized": len(ad_subsys) > 0,
                    "file_localized": len(ad_file) > 0,
                    "exact_target_file_hit": len(ad_exact_target_only) > 0,
                    "seam_matched": len(ad_seam) > 0,
                    "latency_ms": round(t_ad, 2),
                    "top_hypotheses": [
                        {
                            "seam": h.seam.value[:2],
                            "root_cause_key": h.root_cause_key,
                            "file": h.span.file,
                            "line": h.span.line,
                        }
                        for h in ad_hyps[:4]
                    ],
                },
                "TaintP2X_Strict": {
                    "total_alarms": len(tp_res.pruned_paths_strict),
                    "subsystem_localized": len(p2x_strict_subsys) > 0,
                    "file_localized": len(p2x_strict_file) > 0,
                    "exact_target_file_hit": len(p2x_strict_exact) > 0,
                    "latency_ms": round(t_p2x, 2),
                },
                "TaintP2X_GateSan": {
                    "total_alarms": len(tp_res.pruned_paths_trusting_gates),
                    "subsystem_localized": len(p2x_gate_subsys) > 0,
                    "file_localized": len(p2x_gate_file) > 0,
                    "exact_target_file_hit": len(p2x_gate_exact) > 0,
                    "latency_ms": round(t_p2x, 2),
                },
                "StaticRules_10": {
                    "total_alarms": sr_res["hits_count"],
                    "subsystem_localized": len(sr_subsys) > 0,
                    "file_localized": len(sr_file) > 0,
                    "exact_target_file_hit": len(sr_exact) > 0,
                    "latency_ms": round(t_sr, 2),
                },
            }
        )

    by_id = {r["case_id"]: r for r in per_case_records}
    advi_rows = [r for r in per_case_records if r["subset"] == "ADVi"]
    tn_patched_rows = [r for r in per_case_records if r["subset"] == "TN_PATCHED"]
    tn_hardened_rows = [r for r in per_case_records if r["subset"] == "TN_HARDENED"]
    p2x_rows = [r for r in per_case_records if r["subset"] == "P2Xi_DATA"]

    head_to_head: dict[str, Any] = {}
    for t in tools:
        # 1. ADVi recall (subsystem-localized, leaf/dir file-localized, & strict exact relative path)
        tp_sub = sum(1 for r in advi_rows if r[t]["subsystem_localized"])
        tp_fil = sum(1 for r in advi_rows if r[t]["file_localized"])
        tp_exact = sum(1 for r in advi_rows if r[t]["exact_target_file_hit"])
        repo_clusters_sub: dict[str, list[bool]] = {}
        for r in advi_rows:
            repo_clusters_sub.setdefault(r["repo_canonical"], []).append(bool(r[t]["subsystem_localized"]))

        # 2. TN_HARDENED False Positive Rate (strict: ANY alarm anywhere in snapshot = FP!)
        fp_hard = sum(1 for r in tn_hardened_rows if r[t]["total_alarms"] > 0)
        tn_hard = len(tn_hardened_rows) - fp_hard

        # 3. TN_PATCHED pair differential check + PrimeVul (ICSE'25) 4-Way Pairwise Matrix (both standard & strict symmetric exact-path)
        target_cleared = sum(1 for r in tn_patched_rows if not r[t]["exact_target_file_hit"])
        pair_flips = 0
        detected_pairs_denom = 0
        p_c = p_v = p_b = p_n = 0
        p_c_ex = p_v_ex = p_b_ex = p_n_ex = 0
        for r_tn in tn_patched_rows:
            r_adv = by_id.get(r_tn["paired_case_id"])
            vuln_det = bool(r_adv and r_adv[t]["subsystem_localized"])
            vuln_ex = bool(r_adv and r_adv[t]["exact_target_file_hit"])
            patch_flagged = bool(r_tn[t]["exact_target_file_hit"])
            if vuln_det:
                detected_pairs_denom += 1
                if not patch_flagged:
                    pair_flips += 1
                    p_c += 1
                else:
                    p_b += 1
            else:
                if patch_flagged:
                    p_v += 1
                else:
                    p_n += 1
            if vuln_ex and not patch_flagged:
                p_c_ex += 1
            elif vuln_ex and patch_flagged:
                p_b_ex += 1
            elif (not vuln_ex) and patch_flagged:
                p_v_ex += 1
            else:
                p_n_ex += 1
        snap_zero_patched = sum(1 for r in tn_patched_rows if r[t]["total_alarms"] == 0)

        # 4. P2Xi_DATA orthogonality vs data-plane detection
        p2x_flagged = sum(1 for r in p2x_rows if r[t]["total_alarms"] > 0)

        # Combined Precision / Recall / F1 / FDR over control-plane subsets
        fp_combined = fp_hard + (len(tn_patched_rows) - target_cleared)
        prec = tp_sub / (tp_sub + fp_combined) if (tp_sub + fp_combined) > 0 else 0.0
        fdr = fp_combined / (tp_sub + fp_combined) if (tp_sub + fp_combined) > 0 else 0.0
        rec = tp_sub / len(advi_rows) if advi_rows else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        lats = sorted(latencies_ms[t])
        p95_idx = min(len(lats) - 1, int(0.95 * len(lats)))

        entry: dict[str, Any] = {
            "ADVi_recall_subsystem": {
                **_rate_with_ci(tp_sub, len(advi_rows)),
                "repo_cluster_bootstrap_95_ci": cluster_bootstrap_ci(repo_clusters_sub),
            },
            "ADVi_recall_file_localized": _rate_with_ci(tp_fil, len(advi_rows)),
            "ADVi_recall_exact_path": _rate_with_ci(tp_exact, len(advi_rows)),
            "TN_HARDENED_FPR": _rate_with_ci(fp_hard, len(tn_hardened_rows)),
            "TN_HARDENED_specificity": _rate_with_ci(tn_hard, len(tn_hardened_rows)),
            "TN_PATCHED_target_cleared": _rate_with_ci(target_cleared, len(tn_patched_rows)),
            "TN_PATCHED_pair_flip_given_TP": _rate_with_ci(pair_flips, detected_pairs_denom),
            "TN_PATCHED_snapshot_zero_alarms": _rate_with_ci(snap_zero_patched, len(tn_patched_rows)),
            "PrimeVul_pairwise_patch_matrix": {
                "total_pairs": len(tn_patched_rows),
                "P_C_pair_correct": _rate_with_ci(p_c, len(tn_patched_rows)),
                "P_B_both_flagged": p_b,
                "P_V_reversed": p_v,
                "P_N_both_missed": p_n,
                "symmetric_exact_path_P_C": _rate_with_ci(p_c_ex, len(tn_patched_rows)),
                "symmetric_exact_path_P_B": p_b_ex,
                "symmetric_exact_path_P_V": p_v_ex,
                "symmetric_exact_path_P_N": p_n_ex,
            },
            "P2Xi_DATA_flagged_rate": _rate_with_ci(p2x_flagged, len(p2x_rows)),
            "precision_control_plane": round(prec, 4),
            "fdr_control_plane": round(fdr, 4),
            "recall_control_plane": round(rec, 4),
            "f1_control_plane": round(f1, 4),
            "latency": {
                "median_ms": round(statistics.median(lats), 2),
                "p95_ms": round(lats[p95_idx], 2),
                "total_sec": round(sum(lats) / 1000.0, 2),
            },
        }
        if t == "AgentDuty":
            tp_seam = sum(1 for r in advi_rows if r[t]["seam_matched"])
            entry["ADVi_exact_seam_recall"] = _rate_with_ci(tp_seam, len(advi_rows))
        head_to_head[t] = entry

    # Stratified ADVi breakdowns (Seam, Language, Provenance Channel)
    stratified_seam: dict[str, Any] = {}
    for s in ("D1", "D2", "D3", "D4"):
        sub = [r for r in advi_rows if r["seam"] == s]
        stratified_seam[s] = {
            t: _rate_with_ci(sum(1 for r in sub if r[t]["subsystem_localized"]), len(sub))
            for t in tools
        }

    stratified_lang: dict[str, Any] = {}
    for lg in ("Python", "TypeScript"):
        sub = [r for r in advi_rows if r["language"] == lg]
        stratified_lang[lg] = {
            t: _rate_with_ci(sum(1 for r in sub if r[t]["subsystem_localized"]), len(sub))
            for t in tools
        }

    stratified_prov: dict[str, Any] = {}
    for pv in ("CVE_GHSA", "MAINTAINER_PATCHED", "REPRODUCED_ISSUE"):
        sub = [r for r in advi_rows if r["provenance_channel"] == pv]
        stratified_prov[pv] = {
            t: _rate_with_ci(sum(1 for r in sub if r[t]["subsystem_localized"]), len(sub))
            for t in tools
        }

    # McNemar exact tests + Holm-Bonferroni correction on ADVi & full control-plane (ADVi + TN_PATCHED + TN_HARDENED)
    ad_correct_advi = [r["AgentDuty"]["subsystem_localized"] for r in advi_rows]
    ad_correct_cp = (
        [r["AgentDuty"]["subsystem_localized"] for r in advi_rows]
        + [not r["AgentDuty"]["exact_target_file_hit"] for r in tn_patched_rows]
        + [r["AgentDuty"]["total_alarms"] == 0 for r in tn_hardened_rows]
    )

    mcnemar_advi: dict[str, Any] = {}
    mcnemar_cp: dict[str, Any] = {}
    raw_p_advi: dict[str, float] = {}
    raw_p_cp: dict[str, float] = {}

    for b in ("TaintP2X_Strict", "TaintP2X_GateSan", "StaticRules_10"):
        b_advi = [r[b]["subsystem_localized"] for r in advi_rows]
        b_cp = (
            [r[b]["subsystem_localized"] for r in advi_rows]
            + [not r[b]["exact_target_file_hit"] for r in tn_patched_rows]
            + [r[b]["total_alarms"] == 0 for r in tn_hardened_rows]
        )
        m_advi = mcnemar_exact(ad_correct_advi, b_advi)
        m_cp = mcnemar_exact(ad_correct_cp, b_cp)
        mcnemar_advi[b] = m_advi
        mcnemar_cp[b] = m_cp
        raw_p_advi[b] = m_advi["p_value_two_sided"]
        raw_p_cp[b] = m_cp["p_value_two_sided"]

    hb_advi = holm_bonferroni(raw_p_advi)
    hb_cp = holm_bonferroni(raw_p_cp)
    for b in raw_p_advi:
        mcnemar_advi[b]["holm_bonferroni"] = hb_advi[b]
        mcnemar_cp[b]["holm_bonferroni"] = hb_cp[b]

    false_negatives = [
        {
            "case_id": r["case_id"],
            "seam": r["seam"],
            "language": r["language"],
            "repo": r["repo"],
            "target_file": r["target_file"],
        }
        for r in advi_rows
        if not r["AgentDuty"]["subsystem_localized"]
    ]
    false_positives_hardened = [
        {
            "case_id": r["case_id"],
            "language": r["language"],
            "repo": r["repo"],
            "alarms": r["AgentDuty"]["top_hypotheses"],
        }
        for r in tn_hardened_rows
        if r["AgentDuty"]["total_alarms"] > 0
    ]

    # Summarize 6-Preset BIPAD Ablation Study
    bipad_ablation_summary: dict[str, Any] = {}
    for ab_name, rows in ablation_per_case.items():
        ab_by_id = {x["case_id"]: x for x in rows}
        ab_adv = [x for x in rows if x["subset"] == "ADVi"]
        ab_tnp = [x for x in rows if x["subset"] == "TN_PATCHED"]
        ab_tnh = [x for x in rows if x["subset"] == "TN_HARDENED"]
        tp_s = sum(1 for x in ab_adv if x["subsystem_localized"])
        fp_h = sum(1 for x in ab_tnh if x["total_alarms"] > 0)
        t_clr = sum(1 for x in ab_tnp if not x["exact_target_file_hit"])
        pc_cnt = sum(
            1
            for x in ab_tnp
            if ab_by_id.get(x["paired_case_id"], {}).get("subsystem_localized") and not x["exact_target_file_hit"]
        )
        fp_c = fp_h + (len(ab_tnp) - t_clr)
        pr = tp_s / (tp_s + fp_c) if (tp_s + fp_c) > 0 else 0.0
        rc = tp_s / len(ab_adv) if ab_adv else 0.0
        f1_ab = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        by_s = {
            s: _rate_with_ci(
                sum(1 for x in ab_adv if x["seam"] == s and x["subsystem_localized"]),
                sum(1 for x in ab_adv if x["seam"] == s),
            )
            for s in ("D1", "D2", "D3", "D4")
        }
        bipad_ablation_summary[ab_name] = {
            "ADVi_recall": _rate_with_ci(tp_s, len(ab_adv)),
            "TN_HARDENED_FPR": _rate_with_ci(fp_h, len(ab_tnh)),
            "PrimeVul_P_C": _rate_with_ci(pc_cnt, len(ab_tnp)),
            "precision": round(pr, 4),
            "fdr": round(1.0 - pr, 4) if (tp_s + fp_c) > 0 else 0.0,
            "f1": round(f1_ab, 4),
            "total_alarms_across_TN_HARDENED": sum(x["total_alarms"] for x in ab_tnh),
            "mean_demand_pruned_ratio": round(
                statistics.mean(x["demand_pruned_ratio"] for x in rows), 4
            ),
            "by_seam_recall": by_s,
        }

    ivfg_telemetry = {
        "total_ivfg_nodes": sum(m.get("ivfg_nodes", 0) for m in ivfg_metrics_list),
        "total_call_edges": sum(m.get("ivfg_call_edges", 0) for m in ivfg_metrics_list),
        "total_signed_cd_edges": sum(m.get("ivfg_signed_cd_edges", 0) for m in ivfg_metrics_list),
        "total_store_bridge_edges": sum(m.get("ivfg_store_bridge_edges", 0) for m in ivfg_metrics_list),
        "mean_demand_pruned_ratio": round(
            statistics.mean(m.get("demand_pruned_ratio", 0.0) for m in ivfg_metrics_list), 4
        ),
        "median_worklist_iterations": statistics.median(
            m.get("bipad_worklist_iterations", 0) for m in ivfg_metrics_list
        ),
        "max_worklist_iterations": max(
            (m.get("bipad_worklist_iterations", 0) for m in ivfg_metrics_list), default=0
        ),
    }

    report = {
        "benchmark_name": manifest["benchmark_name"],
        "total_snapshots": manifest["total_cases"],
        "unique_repositories": manifest["n_unique_repos"],
        "subset_counts": {
            "ADVi": len(advi_rows),
            "TN_PATCHED": len(tn_patched_rows),
            "TN_HARDENED": len(tn_hardened_rows),
            "P2Xi_DATA": len(p2x_rows),
            "control_plane_total": len(advi_rows) + len(tn_patched_rows) + len(tn_hardened_rows),
        },
        "benchmark_stats": manifest["stats"],
        "ivfg_bipad_telemetry": ivfg_telemetry,
        "head_to_head_metrics": head_to_head,
        "bipad_ablation_study": bipad_ablation_summary,
        "stratified_ADVi_by_seam": stratified_seam,
        "stratified_ADVi_by_language": stratified_lang,
        "stratified_ADVi_by_provenance": stratified_prov,
        "mcnemar_agentduty_vs_baselines_ADVi": mcnemar_advi,
        "mcnemar_agentduty_vs_baselines_control_plane": mcnemar_cp,
        "agentduty_error_analysis": {
            "ADVi_false_negatives": false_negatives,
            "TN_HARDENED_false_positives": false_positives_hardened,
        },
        "per_case_results": per_case_records,
    }

    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as out_fh:
            json.dump(report, out_fh, ensure_ascii=False, indent=2, allow_nan=False)
            out_fh.write("\n")

    return report
