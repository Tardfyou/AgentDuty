"""Inter-Procedural Agentic Grounding, Sink Reachability & Duty State-Flow (`dataflow.py`).

Bridges `TaintP2X`'s source-to-sink view with `AgentDuty`'s control-plane duty model:
  1. Classifies sensitive effect sinks (`RCE_EXEC`, `FS_MUTATION`, `DB_SQL`, `NET_EGRESS`, `TOOL_DISPATCH`)
     and LLM/Agent/MCP orchestration sources to compute `AgenticGroundingProfile`;
  2. Propagates sink-reachability backward across the ADG call graph (`can_reach_effect_sink`);
  3. Detects three deep inter-procedural duty discrepancies missed by local AST patterns:
     - `D2d` Subagent / Delegation Guard Drop (`as_tool`, `spawn_subagent`, `run_task` omitting
       parent `interventions` / `human_review` or shallow-copying sticky `always` bypasses);
     - `D3c` Callback-Chain Verdict Overwrite / Fallback (`before_tool_callback` returning falsy `{}`
       overwritten by `None`, or `abort` falling back to pre-rail `tool_calls`);
     - `D4c` Resume / Confirmation Payload Input-Swap (`confirm_results` / `UserConfirmResultEvent` /
       `<boltAction>` history replay validating `id` only while executing mutated `input`/`args`!).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re

from ..models import ContractPolarity, DutyDiscrepancyHypothesis, DutySeam, SourceSpan
from .graph_builder import ApprovalDutyGraph

AGENTIC_IMPORT_OR_SYMBOL_RE = re.compile(
    r"\b(openai|anthropic|litellm|langchain|langgraph|llama_index|agno|google\.adk|"
    r"agentscope|crewai|autogen|ag2|pydantic_ai|fastmcp|mcp|strands|smolagents|"
    r"dify|openhands|gptme|tool_calls|function_call|ToolApprovalItem|HumanReview|"
    r"ToolConfirmation|BeforeToolCallEvent|McpServer)\b",
    re.I,
)

SENSITIVE_SINK_CALL_RE = re.compile(
    r"^(eval|exec|compile|system|popen|Popen|run|check_output|check_call|"
    r"create_subprocess_exec|create_subprocess_shell|write_text|write_bytes|"
    r"unlink|rmtree|remove|rename|replace|execute|executemany|raw_sql|"
    r"call_tool|on_invoke_tool|_invoke_callable|execSync|spawn|writeFile|rm)$"
)


@dataclass
class AgenticGroundingProfile:
    is_agentic_codebase: bool
    agentic_signals_count: int
    direct_sensitive_sinks: set[str] = field(default_factory=set)
    sink_reachable_nodes: set[str] = field(default_factory=set)


def compute_agentic_grounding(adg: ApprovalDutyGraph) -> AgenticGroundingProfile:
    idx = adg.index
    signals = 0
    for mod_imps in idx.imports_map.values():
        for tgt in mod_imps.values():
            if AGENTIC_IMPORT_OR_SYMBOL_RE.search(tgt):
                signals += 1
    for q in list(idx.classes.keys()) + list(idx.functions.keys()):
        if AGENTIC_IMPORT_OR_SYMBOL_RE.search(q):
            signals += 1
    if idx.carriers:
        signals += len(idx.carriers) * 2

    direct_sinks: set[str] = set()
    for qual, f in idx.functions.items():
        for c in f.calls:
            if SENSITIVE_SINK_CALL_RE.match(c.method):
                direct_sinks.add(qual)
                break
        if re.search(r"(tool|step|action|plugin|command|shell|bash)", qual, re.I) and re.search(
            r"^(run|run_async|execute|aexecute|invoke|on_invoke_tool|install_plugin)$",
            f.name,
            re.I,
        ):
            direct_sinks.add(qual)

    # Backward BFS over `adg.pred` from `direct_sinks`
    sink_reachable = set(direct_sinks)
    q_bfs: deque[str] = deque(direct_sinks)
    while q_bfs:
        cur = q_bfs.popleft()
        for caller in adg.pred.get(cur, ()):
            if caller not in sink_reachable:
                sink_reachable.add(caller)
                q_bfs.append(caller)

    return AgenticGroundingProfile(
        is_agentic_codebase=signals >= 1,
        agentic_signals_count=signals,
        direct_sensitive_sinks=direct_sinks,
        sink_reachable_nodes=sink_reachable,
    )


def detect_deep_stateflow_discrepancies(
    adg: ApprovalDutyGraph,
    grounding: AgenticGroundingProfile,
    make_id_fn: object,
) -> list[DutyDiscrepancyHypothesis]:
    """Run deep inter-procedural D2d, D3c, and D4c detectors over `adg`."""
    idx = adg.index
    extra: list[DutyDiscrepancyHypothesis] = []
    _mk_id = make_id_fn  # type: ignore[assignment]

    # 1. D2d: Subagent / Tool-Conversion Delegation Guard Drop (`as_tool`, `spawn_subagent`, TS `subagent *->allow`)
    for qual, f in idx.functions.items():
        # Check TS/JS explicit subagent wildcard allow
        for wc in f.weak_checks:
            if wc.kind == "subagent_wildcard_allow":
                rk = f"subagent_guard_drop::{qual}"
                extra.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_mk_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                        title=f"Subagent delegation `{f.name}` overrides parent approval policy with wildcard allow",
                        confidence=0.93,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol="subagent_permissions",
                        entry_symbol=qual,
                        guard_symbol="parent_policy",
                        sink_symbol=qual,
                        witness_path=[qual],
                        span=SourceSpan(f.rel_file, wc.line),
                        rationale=wc.detail,
                        evidence={"snippet": wc.snippet},
                    )
                )
            elif wc.kind == "unverified_history_action_replay":
                rk = f"history_action_replay::{qual}"
                extra.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_mk_id(idx.repo_name, DutySeam.D4_SCOPE_LINEAGE_MISBINDING, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                        title=f"History/import parser `{f.name}` materializes executable actions without fresh approval",
                        confidence=0.91,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol=wc.snippet,
                        entry_symbol=qual,
                        guard_symbol="NONE",
                        sink_symbol=qual,
                        witness_path=[qual],
                        span=SourceSpan(f.rel_file, wc.line),
                        rationale=wc.detail,
                        evidence={"marker": wc.snippet},
                    )
                )
            elif wc.kind == "callback_falsy_dict_overwrite":
                rk = f"callback_falsy_overwrite::{qual}"
                extra.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_mk_id(idx.repo_name, DutySeam.D3_VERDICT_POLARITY_INVERSION, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D3_VERDICT_POLARITY_INVERSION,
                        title=f"Callback chain `{f.name}` drops falsy `{{}}` verdict override via truthiness check",
                        confidence=0.89,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol="before_tool_callback",
                        entry_symbol=qual,
                        guard_symbol=qual,
                        sink_symbol=qual,
                        witness_path=[qual],
                        span=SourceSpan(f.rel_file, wc.line),
                        rationale=wc.detail,
                        evidence={"snippet": wc.snippet},
                    )
                )

        # Python `as_tool` / `to_tool` / `spawn_subagent` on an Agent class that carries `interventions` / `human_review`
        if f.name in ("as_tool", "to_tool", "spawn_subagent", "create_subagent") and f.class_name:
            cls = idx.classes.get(f.class_name)
            has_parent_guard_attr = False
            if cls:
                init_q = cls.methods.get("__init__", "")
                init_f = idx.functions.get(init_q)
                all_cls_attrs = set(cls.fields.keys()) | (set(init_f.attrs_written.keys()) if init_f else set())
                has_parent_guard_attr = any(
                    re.search(r"(interventions|human_review|approval|guardrails|tool_rules)", a, re.I)
                    for a in all_cls_attrs
                )
            passes_guard = any(
                any(re.search(r"(interventions|human_review|approval|guard)", kw, re.I) for kw in kw_list)
                for _, kw_list, _ in f.instantiated_classes
            )
            wrapper_cands = [
                cls_c for cls_c, _, _ in f.instantiated_classes
                if re.search(r"(Tool|Agent|Graph|Workflow|Task|Runner|Wrapper|Executor|Step|Sub)", cls_c)
                and not re.search(r"(TypeAdapter|ContextWrapper|Config|Schema|Model|Settings|Context|Options)$", cls_c)
            ]
            if has_parent_guard_attr and wrapper_cands and not passes_guard:
                child_cls = wrapper_cands[0]
                rk = f"delegation_intervention_drop::{qual}->{child_cls}"
                extra.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_mk_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                        title=f"`{cls.name if cls else ''}.{f.name}()` wraps `{child_cls}` without propagating parent HITL interventions",
                        confidence=0.90,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol="interventions / human_review",
                        entry_symbol=qual,
                        guard_symbol=f.class_name,
                        sink_symbol=child_cls,
                        witness_path=[qual, child_cls],
                        span=SourceSpan(f.rel_file, f.line),
                        rationale=(
                            f"Parent `{f.class_name}` manages HITL intervention attributes, but `{f.name}()` constructs "
                            f"`{child_cls}` without forwarding or inheriting parent approval interventions."
                        ),
                        evidence={"parent_class": f.class_name, "delegated_wrapper": child_cls},
                    )
                )

        # 2. D4c: Confirmation/Resume Event Payload checks ID only, never verifies original input/args (`AgentScope GC-39`)
        reads_confirm_results = any(
            re.search(r"confirm_results|awaiting_confirmations", a) for a in f.attrs_read
        )
        if reads_confirm_results:
            checks_input_equality = any(
                re.search(r"(input|arguments|args_digest|original_args)", v, re.I)
                for v in f.verdict_attrs_checked
            )
            if not checks_input_equality:
                rk = f"confirm_payload_unbound_input::{qual}"
                extra.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_mk_id(idx.repo_name, DutySeam.D4_SCOPE_LINEAGE_MISBINDING, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                        title=f"Confirmation resume handler `{f.name}` validates `tool_call.id` without binding `input`/`args`",
                        confidence=0.92,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol="confirm_results[id]",
                        entry_symbol=qual,
                        guard_symbol=qual,
                        sink_symbol=qual,
                        witness_path=[qual],
                        span=SourceSpan(f.rel_file, f.line),
                        rationale=(
                            f"`{qual}` consumes external `confirm_results` matched against `awaiting_confirmations` "
                            f"by ID alone without re-verifying or pinning the approved `input` arguments."
                        ),
                        evidence={"handler": qual},
                    )
                )

    return extra
