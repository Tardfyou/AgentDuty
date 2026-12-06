"""Comprehensive Unit & Integration Test Suite for AgentDuty (Polyglot Static ADG Analyzer)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from agentduty.adg import analyze_discrepancies, build_adg, index_codebase
from agentduty.adg.evidence_slicer import extract_evidence_slice
from agentduty.baselines import TaintP2XAnalyzer, run_static_rules_baseline
from agentduty.eval.corpus_curator import curate_pools
from agentduty.eval.stats import (
    cliffs_delta,
    cohens_kappa,
    holm_bonferroni,
    mcnemar_exact,
    vargha_delaney_a12,
    wilcoxon_signed_rank,
    wilson_ci,
)
from agentduty.models import DutySeam


class TestADGAndDiscrepancies(unittest.TestCase):
    def test_d1_d2_d3_d4_and_polarity_suppression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "framework.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    """
class Step:
    def __init__(self, fn, requires_confirmation=False):
        self.fn = fn
        self.requires_confirmation = requires_confirmation
    def execute(self):
        return self.fn()

class Parallel:
    def __init__(self, steps):
        self.steps = steps
    def execute(self):
        for s in self.steps:
            s.execute()

class Workflow:
    def __init__(self, steps, confirmation_callback=None):
        self.steps = steps
        self.confirmation_callback = confirmation_callback
    def run(self):
        for s in self.steps:
            if s.requires_confirmation and self.confirmation_callback:
                if not self.confirmation_callback(s):
                    return "paused"
            s.execute()

def documented_extension_hook(hook, fn):
    \"\"\"Invoke optional hook; any exception is swallowed (fail-open by design).\"\"\"
    try:
        if hook():
            return "blocked"
    except Exception:
        pass
    return fn()

def undocumented_review_gate(pred, fn):
    \"\"\"Check whether output requires human review.\"\"\"
    try:
        requires_review = pred()
    except Exception:
        requires_review = False
    if requires_review:
        return "paused"
    return fn()

class VerdictStore:
    def __init__(self):
        self.approvals = {}
    def approve(self, tool_name):
        self.approvals[tool_name] = True
"""
                )
            idx = index_codebase(tmp, repo_name="synth_fw")
            adg = build_adg(idx)
            summary = analyze_discrepancies(adg)
            seams = {h.seam for h in summary.hypotheses}

            self.assertIn(DutySeam.D1_DUTY_STRIPPING, seams)
            self.assertIn(DutySeam.D2_ROUTE_DOMINATOR_BYPASS, seams)
            self.assertIn(DutySeam.D3_VERDICT_POLARITY_INVERSION, seams)
            self.assertIn(DutySeam.D4_SCOPE_LINEAGE_MISBINDING, seams)
            suppressed_syms = [s["symbol"] for s in summary.suppressed_by_polarity]
            self.assertTrue(any("documented_extension_hook" in s for s in suppressed_syms))
            d3_syms = [h.guard_symbol for h in summary.hypotheses if h.seam == DutySeam.D3_VERDICT_POLARITY_INVERSION]
            self.assertTrue(any("undocumented_review_gate" in s for s in d3_syms))
            self.assertFalse(any("documented_extension_hook" in s for s in d3_syms))

    def test_polyglot_typescript_and_deep_stateflow_detectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "src"), exist_ok=True)
            with open(os.path.join(tmp, "src", "subagent.ts"), "w", encoding="utf-8") as fh:
                fh.write(
                    """
export class SubagentTask {
  requiresApproval = true;
  async spawnDelegate(prompt: string) {
    return { prompt, permissions: { '*': 'allow' } };
  }
  parseReloaded(reloadedMessages: string[]) {
    if (reloadedMessages[0].includes("<boltAction")) {
      return this.runAction(reloadedMessages[0]);
    }
  }
  runAction(x: string) { return x; }
}
"""
                )
            with open(os.path.join(tmp, "src", "callbacks.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    """
class AgentCore:
    def __init__(self, interventions=None, before_tool_callbacks=None):
        self.interventions = interventions or []
        self.before_tool_callbacks = before_tool_callbacks or []
        self.awaiting_confirmations = {}
    def as_tool(self):
        return SubTool(fn=self.run)
    def run(self):
        for cb in self.before_tool_callbacks:
            res = cb()
            if res:
                return res
        return "ok"
    def handle_resume(self, ev):
        for cr in ev.confirm_results:
            if cr.id in self.awaiting_confirmations:
                return cr.input

class SubTool:
    def __init__(self, fn):
        self.fn = fn
"""
                )
            idx = index_codebase(tmp, repo_name="polyglot_test")
            self.assertEqual(idx.py_files_scanned, 1)
            self.assertEqual(idx.ts_files_scanned, 1)
            adg = build_adg(idx)
            summary = analyze_discrepancies(adg)
            rks = {h.root_cause_key for h in summary.hypotheses}
            self.assertTrue(any("subagent_guard_drop" in k for k in rks))
            self.assertTrue(any("history_action_replay" in k for k in rks))
            self.assertTrue(any("delegation_intervention_drop" in k for k in rks))
            self.assertTrue(any("callback_falsy_overwrite" in k for k in rks))
            self.assertTrue(any("confirm_payload_unbound_input" in k for k in rks))

    def test_role_scoping_typestate_and_cross_procedural_slicer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "parsers.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    """
import re
def extract_markdown_entries(text: str):
    return re.search(r"tool_call:\\s+(\\w+)", text)

class RouterMock:
    def get(self, p): return lambda f: f
    def post(self, p): return lambda f: f
router = RouterMock()

@router.get("/api/approvals")
def list_approvals():
    return []

@router.post("/api/git/review/unstage")
def git_unstage(path: str):
    return path

@router.post("/api/approvals/decide")
def decide_approval(req_id: str):
    return req_id

class AgentWithRaise:
    def __init__(self, interventions=None):
        self.interventions = interventions or []
    def as_tool(self):
        raise ValueError("not supported")
"""
                )
            with open(os.path.join(tmp, "safety.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    """
import mcp
class SafetyManager:
    def __init__(self):
        self._pending_confirmations = {}
    def store_conf(self, cid: str, sql: str):
        self._pending_confirmations[cid] = sql
    def read_conf(self, cid: str):
        return self._pending_confirmations.get(cid)
    def _cleanup_expired(self, cid: str):
        del self._pending_confirmations[cid]

def confirm_destructive_sql(confirmation_id: str, user_confirmation: bool = False):
    return confirmation_id
"""
                )
            idx = index_codebase(tmp, repo_name="role_typestate_test")
            adg = build_adg(idx)
            summary = analyze_discrepancies(adg)
            rks = {h.root_cause_key for h in summary.hypotheses}

            self.assertFalse(any("extract_markdown_entries" in k for k in rks))
            self.assertFalse(any("list_approvals" in k for k in rks))
            self.assertFalse(any("git_unstage" in k for k in rks))
            self.assertTrue(any("decide_approval" in k for k in rks))
            self.assertFalse(any("ValueError" in k for k in rks))
            unconsumed = [h for h in summary.hypotheses if "unconsumed_approval_token" in h.root_cause_key]
            self.assertEqual(len(unconsumed), 1)
            sl = extract_evidence_slice(tmp, unconsumed[0].to_dict(), idx=idx)
            self.assertIn("store_conf", sl["evidence_slice"])
            self.assertIn("read_conf", sl["evidence_slice"])
            self.assertTrue(any("caller_attested_confirm" in k for k in rks))


class TestBaselinesCuratorAndStats(unittest.TestCase):
    def test_taintp2x_and_static_rules_baselines(self) -> None:
        tp2x = TaintP2XAnalyzer()
        self.assertGreaterEqual(len(tp2x.source_tails), 20)
        self.assertGreaterEqual(len(tp2x.sink_tails), 50)
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "p2x_calc.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import openai\ndef calc(q, reply):\n    if 'yes' in reply:\n        r = openai.chat.completions.create(model='gpt-4o', messages=[{'role':'user','content':q}])\n        return eval(r.choices[0].message.content)\n"
                )
            res = tp2x.analyze_repo(tmp, repo_name="p2x_calc")
            self.assertGreaterEqual(len(res.pruned_paths_strict), 1)
            sr = run_static_rules_baseline(tmp)
            self.assertGreaterEqual(sr["hits_count"], 1)

    def test_corpus_curator_non_circular_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r1 = os.path.join(tmp, "mcp_server_demo")
            os.makedirs(r1, exist_ok=True)
            with open(os.path.join(r1, "server.py"), "w", encoding="utf-8") as fh:
                fh.write("from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('demo')\n")
            r2 = os.path.join(tmp, "awesome_mcp_list")
            os.makedirs(r2, exist_ok=True)
            with open(os.path.join(r2, "README.md"), "w", encoding="utf-8") as fh:
                fh.write("# Awesome MCP List\n")
            cur = curate_pools([("test_pool", tmp)])
            self.assertEqual(cur["included_count"], 1)
            self.assertEqual(cur["excluded_count"], 1)

    def test_stats_primitives(self) -> None:
        lo, hi = wilson_ci(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.20)
        delta, mag = cliffs_delta([10, 12, 14, 15], [1, 2, 3, 4])
        self.assertEqual(delta, 1.0)
        self.assertEqual(mag, "large")
        self.assertEqual(vargha_delaney_a12([10, 12], [1, 2]), 1.0)
        wx = wilcoxon_signed_rank([10, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 6])
        self.assertLess(wx["p_value"], 0.05)
        mc = mcnemar_exact([True, True, True, True, True, True], [False, False, False, False, False, False])
        self.assertLess(mc["p_value_two_sided"], 0.05)
        hb = holm_bonferroni({"m1": 0.001, "m2": 0.02, "m3": 0.40})
        self.assertTrue(hb["m1"]["reject_null"])
        self.assertFalse(hb["m3"]["reject_null"])
        self.assertEqual(cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

    def test_real_benchmark_manifest_invariants(self) -> None:
        from agentduty.eval.real_benchmark import DEFAULT_BENCHMARK_MANIFEST

        if not os.path.isfile(DEFAULT_BENCHMARK_MANIFEST):
            self.skipTest("Benchmark manifest not materialized locally")
        with open(DEFAULT_BENCHMARK_MANIFEST, encoding="utf-8") as fh:
            m = json.load(fh)
        cases = m["cases"]
        self.assertEqual(len(cases), m["total_cases"])
        self.assertGreaterEqual(min(c["stars"] for c in cases), 500)
        self.assertTrue(all(c["provenance_channel"] != "INTERNAL_POC_AUDIT" for c in cases))

    def test_bipad_product_lattice_join_drives_detection(self) -> None:
        """Verify that `bipad_solve` lattice fixed-point states (`ProductDutyState.join`)
        actively govern D2/D3/D4 discrepancy emission (mutating `join` to no-op zeroes them).
        """
        from unittest.mock import patch
        from agentduty.adg.ivfg_bipad import AutomatonState, ProductDutyState, bipad_solve
        from agentduty.adg.dataflow import compute_agentic_grounding

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "guard.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "class Runner:\n"
                    "    def __init__(self):\n"
                    "        self.pending_approvals = {}\n"
                    "    def submit(self, name):\n"
                    "        self.pending_approvals[name] = True\n"
                    "    def check_approval(self, name):\n"
                    "        try:\n"
                    "            return self.pending_approvals.get(name, False)\n"
                    "        except Exception:\n"
                    "            return True\n"
                )
            idx = index_codebase(tmp, repo_name="lattice_test")
            adg = build_adg(idx)
            ivfg, _ = bipad_solve(adg, compute_agentic_grounding(adg))
            self.assertTrue(any(AutomatonState.Q_ERR in s.q_states for s in ivfg.states.values()))
            full_summ = analyze_discrepancies(adg)
            self.assertGreaterEqual(len(full_summ.hypotheses), 2)

            with patch.object(ProductDutyState, "join", lambda self, other: self):
                noop_summ = analyze_discrepancies(adg)
                self.assertEqual(len(noop_summ.hypotheses), 0)

    def test_blind_sandbox_and_dirty_record_hygiene(self) -> None:
        from agentduty.eval.llm_benchmark import _is_clean_record, _materialize_clean_blind_repo

        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            with open(os.path.join(src, "SNAPSHOT_META.json"), "w", encoding="utf-8") as fh:
                fh.write('{"case_id": "ADB-D1-01", "target_file": "secret.py"}')
            with open(os.path.join(src, "CLAUDE.md"), "w", encoding="utf-8") as fh:
                fh.write("# secret rules")
            with open(os.path.join(src, "app.py"), "w", encoding="utf-8") as fh:
                fh.write("# Fix for CVE-2025-12345 and GHSA-abcd-1234-efgh\ndef run(): pass\n")
            _materialize_clean_blind_repo(src, dst)
            self.assertFalse(os.path.exists(os.path.join(dst, "SNAPSHOT_META.json")))
            self.assertFalse(os.path.exists(os.path.join(dst, "CLAUDE.md")))
            with open(os.path.join(dst, "app.py"), encoding="utf-8") as rfh:
                redacted = rfh.read()
            self.assertNotIn("CVE-2025-12345", redacted)
            self.assertNotIn("GHSA-abcd-1234-efgh", redacted)
            self.assertIn("[REDACTED]", redacted)

        # Truncated / invalid JSON record must be rejected by `_is_clean_record`
        self.assertFalse(
            _is_clean_record(
                {"stop_reason": "max_tokens", "json_valid_parsed": False, "tokens": {"effective_total_tokens": 16384}},
                "direct_llm",
            )
        )
        self.assertTrue(
            _is_clean_record(
                {"stop_reason": "end_turn", "json_valid_parsed": True, "tokens": {"effective_total_tokens": 2500}},
                "direct_llm",
            )
        )
        self.assertFalse(
            _is_clean_record(
                {
                    "stop_reason": "end_turn",
                    "json_valid_parsed": True,
                    "sandbox_escape_attempt": True,
                    "tokens": {"effective_total_tokens": 2500},
                },
                "codex_agent",
            )
        )


        # Even if JSON appears syntactically valid, `stop_reason == "max_tokens"` must be rejected
        self.assertFalse(
            _is_clean_record(
                {"stop_reason": "max_tokens", "json_valid_parsed": True, "tokens": {"effective_total_tokens": 16384}},
                "direct_llm",
            )
        )

    def test_affine_lifecycle_dead_consumer_and_strict_json(self) -> None:
        from agentduty.adg.dataflow import compute_agentic_grounding
        from agentduty.adg.ivfg_bipad import AutomatonState, bipad_solve

        # 1. An uncalled, disconnected dead helper (`discard_unrelated`) must NOT suppress `REPLAYABLE_PEEK`
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "store.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import mcp\n"
                    "class ApprovalBox:\n"
                    "    def __init__(self):\n"
                    "        self.pending_approvals = {}\n"
                    "    def create_token(self, tid):\n"
                    "        self.pending_approvals[tid] = True\n"
                    "    def verify_token(self, tid):\n"
                    "        return self.pending_approvals.get(tid)\n"
                    "    def discard_unrelated(self, tid):\n"
                    "        return self.pending_approvals.pop(tid, None)\n"
                )
            idx = index_codebase(tmp, repo_name="dead_consumer_test")
            adg = build_adg(idx)
            summ = analyze_discrepancies(adg)
            self.assertTrue(any("unconsumed_approval_token" in h.root_cause_key for h in summ.hypotheses))

            # Non-sink helpers in a sink-free graph must never enter Q4_COMMITTED
            ivfg, _ = bipad_solve(adg, compute_agentic_grounding(adg))
            self.assertFalse(any(AutomatonState.Q4_COMMITTED in st.q_states for st in ivfg.states.values()))

        # 1b. Strict temporal lifecycle ordering on `guard -> helper -> sink`:
        #     `guard` holds {Q1, Q2}; `helper` holds {Q1, Q2, Q3} (no Q4); `sink` enters Q4 after prior Q3!
        with tempfile.TemporaryDirectory() as tmp2:
            with open(os.path.join(tmp2, "flow.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "import subprocess\n"
                    "class Executor:\n"
                    "    requires_approval = True\n"
                    "    def check_approval(self, cmd):\n"
                    "        if self.requires_approval:\n"
                    "            return self._dispatch_helper(cmd)\n"
                    "    def _dispatch_helper(self, cmd):\n"
                    "        return self._run_shell(cmd)\n"
                    "    def _run_shell(self, cmd):\n"
                    "        return subprocess.run(cmd, shell=True)\n"
                )
            idx2 = index_codebase(tmp2, repo_name="strict_q3_q4_test")
            adg2 = build_adg(idx2)
            ivfg2, _ = bipad_solve(adg2, compute_agentic_grounding(adg2))
            q_guard = ivfg2.states["flow.Executor.check_approval"].q_states
            q_helper = ivfg2.states["flow.Executor._dispatch_helper"].q_states
            q_sink = ivfg2.states["flow.Executor._run_shell"].q_states
            self.assertIn(AutomatonState.Q2_VERIFIED_POS, q_guard)
            self.assertNotIn(AutomatonState.Q3_REDEEMED, q_guard)
            self.assertNotIn(AutomatonState.Q4_COMMITTED, q_guard)
            self.assertIn(AutomatonState.Q3_REDEEMED, q_helper)
            self.assertNotIn(AutomatonState.Q4_COMMITTED, q_helper)
            self.assertIn(AutomatonState.Q3_REDEEMED, q_sink)
            self.assertIn(AutomatonState.Q4_COMMITTED, q_sink)

        # 2. Holm-Bonferroni inclusive boundary (`p == alpha`) & strict RFC-8259 JSON (`allow_nan=False`)
        hb_eq = holm_bonferroni({"only": 0.05}, alpha=0.05)
        self.assertTrue(hb_eq["only"]["reject_null"])
        mc_inf = mcnemar_exact([True, True, True, True, True, True], [False, False, False, False, False, False])
        self.assertIsNone(mc_inf["odds_ratio"])
        self.assertTrue(mc_inf["odds_ratio_unbounded"])
        self.assertIsInstance(json.dumps(mc_inf, allow_nan=False), str)

    def test_efficiency_and_zero_shot_onboarding(self) -> None:
        from agentduty.eval.efficiency_onboarding import _generic_zero_shot_index

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "custom_fw.py"), "w", encoding="utf-8") as fh:
                fh.write(
                    "class CustomTool:\n"
                    "    interrupt_before = True\n"
                    "    requires_approval = True\n"
                    "    def guard_hitl(self, x):\n"
                    "        return x\n"
                    "    def check_approval(self, x):\n"
                    "        return x\n"
                )
            z_idx = _generic_zero_shot_index(tmp, repo_name="zero_shot_test")
            kept_carriers = {c.name for c in z_idx.carriers}
            self.assertIn("requires_approval", kept_carriers)
            self.assertNotIn("interrupt_before", kept_carriers)
            z_adg = build_adg(z_idx)
            self.assertGreaterEqual(len(z_adg.nodes), 2)

        rq4_json = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "rq4_efficiency_and_onboarding.json")
        if os.path.isfile(rq4_json):
            with open(rq4_json, encoding="utf-8") as rfh:
                raw = rfh.read()
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            parsed = json.loads(raw)
            self.assertEqual(parsed["benchmark_snapshots"], 170)
            self.assertEqual(parsed["framework_onboarding_lofo"]["total_advi_snapshots_covered"], 76)

    def test_public_summary_anonymization(self) -> None:
        from agentduty.eval.ecosystem_runner import anonymize_summary_payload

        sample = {
            "funnel": {"unique_wild_codebases": 1894},
            "false_negative_screening_audit": {
                "flagged_for_manual_check": [
                    {"repo": "acme-org/secret-agent", "secondary_hits": ["acme_pkg/mid.py:interrupt_on"]}
                ]
            },
            "top_ranked_hypotheses_sample": [
                {
                    "ddh_id": "DDH-D1-1234",
                    "repo": "acme-org/secret-agent",
                    "seam": "D1_UNBOUND_DECLARATION",
                    "confidence": 0.91,
                    "polarity": "MANDATORY",
                    "root_cause_key": "unbound_carrier::acme_pkg.agent.run",
                    "carrier_symbol": "acme_pkg.agent.requires_approval",
                    "entry_symbol": "acme_pkg.agent.run",
                    "guard_symbol": "",
                    "sink_symbol": "acme_pkg.tools.exec_cmd",
                    "span": {"file": "acme_pkg/agent.py", "line": 42, "end_line": 50},
                }
            ],
        }
        anon = anonymize_summary_payload(sample)
        serialized = json.dumps(anon)
        self.assertNotIn("acme-org", serialized)
        self.assertNotIn("secret-agent", serialized)
        self.assertNotIn("acme_pkg", serialized)
        self.assertTrue(anon["top_ranked_hypotheses_sample"][0]["repo"].startswith("WILD-"))


if __name__ == "__main__":
    unittest.main()
