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


if __name__ == "__main__":
    unittest.main()
