"""Graph-theoretic & AST-slice Approval Duty Discrepancy Analyzer (`D1`–`D4`).

Detects four structural seams from the Approval Duty Graph (ADG):
  - D1 (`D1_DUTY_STRIPPING`):
      (a) Unwired callback conjunction (`if requires_confirmation and self.callback:` where `callback`
          has zero non-None default or assignment in constructors);
      (b) Wrapper/schema reconstruction (`ToolDefinition(...)` in `prepare*` omitting a declared
          approval carrier field);
      (c) Docstring mandatory claim (`ALWAYS REQUIRES approval`) with zero guard edge or check.
  - D2 (`D2_ROUTE_DOMINATOR_BYPASS`):
      (a) Container/Composite Dominator Drop: top-level orchestrator checks a step/tool duty carrier
          before invoking sink `execute`/`run`, whereas a sibling container (`Parallel`, `Steps`,
          `Loop`, `Condition`, `Router`, `SubAgent`) dispatches children to the same sink without
          dominating guard mediation;
      (b) Subclass / Dispatcher Dominator Asymmetry: one `BaseTool` subclass checks `confirmed`
          inside `run_async`, while central dispatcher + sibling subclasses lack any dominator
          check (exact `google-adk 2.7.0` -> cleared in `2.11.0` shape!);
      (c) Sync/Async or Multi-Endpoint Twin Asymmetry (`execute` guarded, `aexecute` or REST twin unguarded).
  - D3 (`D3_VERDICT_POLARITY_INVERSION`):
      (a) Undocumented exception fail-open in a guard/review predicate (`except Exception: requires_review = False`),
          while cleanly suppressing `DOCUMENTED_FAIL_OPEN` hooks (e.g., `crewai._invoke_hook`);
      (b) Substring / unanchored-regex verdict parsing (`"yes" in response`, regex missing `$`).
  - D4 (`D4_SCOPE_LINEAGE_MISBINDING`):
      (a) Verdict store keyed by tool/action name or `call_id` without run-lineage / args digest;
      (b) HTTP/WS approval resolution endpoint lacking authentication/principal verification.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from ..models import (
    ADGSummary,
    ContractPolarity,
    DutyDiscrepancyHypothesis,
    DutySeam,
    NodeRole,
    SourceSpan,
)
from .ast_indexer import APPROVAL_STORE_SEMANTIC_RE, CARRIER_IDENT_RE, SINK_FUNC_NAME_RE
from .dataflow import compute_agentic_grounding, detect_deep_stateflow_discrepancies
from .graph_builder import APPROVAL_ROUTE_PATH_RE, ApprovalDutyGraph
from .ivfg_bipad import (
    ALL_KEY_DIMS,
    AutomatonState,
    BIPADConfig,
    ControlPolarity,
    LinearityState,
    bipad_solve,
)


def _make_id(repo: str, seam: DutySeam, root_key: str) -> str:
    digest = hashlib.sha1(f"{repo}|{seam.value}|{root_key}".encode()).hexdigest()[:8]
    return f"DDH-{seam.value[:2]}-{digest}"


def _body_checks_verdict(adg: ApprovalDutyGraph, qual: str, depth: int = 2) -> bool:
    """Check whether `qual` or its immediate helper callees (up to `depth`) verify a duty/verdict."""
    visited = {qual}
    frontier = [qual]
    for _ in range(depth + 1):
        nxt: list[str] = []
        for q in frontier:
            node = adg.nodes.get(q)
            if not node:
                continue
            if NodeRole.GUARD_CHECK in node.roles or node.verdict_checks:
                return True
            f = adg.index.functions.get(q)
            if f and any(c.guarded_in_branch for c in f.calls):
                return True
            for callee in adg.succ.get(q, ()):
                # Do not traverse into child step/tool execution sinks when checking if the caller guards them!
                c_node = adg.nodes.get(callee)
                if c_node and NodeRole.EFFECT_SINK in c_node.roles and callee != qual:
                    continue
                if callee not in visited:
                    visited.add(callee)
                    nxt.append(callee)
        frontier = nxt
    return False


def analyze_discrepancies(
    adg: ApprovalDutyGraph,
    config: BIPADConfig | None = None,
) -> ADGSummary:
    cfg = config or BIPADConfig()
    idx = adg.index
    grounding = compute_agentic_grounding(adg)
    ivfg, bipad_twin_hyps = bipad_solve(adg, grounding, cfg)
    hyps: list[DutyDiscrepancyHypothesis] = []
    suppressed: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def emit(
        seam: DutySeam,
        title: str,
        confidence: float,
        polarity: ContractPolarity,
        root_key: str,
        carrier_sym: str,
        entry_sym: str,
        guard_sym: str,
        sink_sym: str,
        witness_path: list[str],
        span: SourceSpan,
        rationale: str,
        evidence: dict[str, Any],
    ) -> None:
        if cfg.enable_contract_polarity_mask and polarity in (
            ContractPolarity.DOCUMENTED_FAIL_OPEN,
            ContractPolarity.CLIENT_DELEGATED,
        ):
            suppressed.append(
                {
                    "seam": seam.value,
                    "symbol": guard_sym or sink_sym,
                    "polarity": polarity.value,
                    "reason": rationale,
                    "span": span.short(),
                }
            )
            return
        dedup_sig = f"{seam.value}::{root_key}"
        if dedup_sig in seen_keys:
            return
        seen_keys.add(dedup_sig)
        hyps.append(
            DutyDiscrepancyHypothesis(
                ddh_id=_make_id(idx.repo_name, seam, root_key),
                repo=idx.repo_name,
                seam=seam,
                title=title,
                confidence=round(confidence, 3),
                polarity=polarity,
                root_cause_key=root_key,
                carrier_symbol=carrier_sym,
                entry_symbol=entry_sym,
                guard_symbol=guard_sym,
                sink_symbol=sink_sym,
                witness_path=witness_path,
                span=span,
                rationale=rationale,
                evidence=evidence,
            )
        )

    # ------------------------------------------------------------------
    # Seam D1: Unwired Callback Conjunctions, Reconstructed Carrier Drop,
    #          and Unbacked Mandatory Docstring Claims
    # ------------------------------------------------------------------
    carrier_field_by_class: dict[str, set[str]] = {}
    for c in idx.carriers:
        if c.kind in ("class_field", "init_param"):
            cls_owner = c.qualified_owner.rsplit(".__init__", 1)[0]
            short_cls = cls_owner.split(".")[-1]
            carrier_field_by_class.setdefault(short_cls, set()).add(c.name)

    for qual, f in idx.functions.items():
        # D1a: `if requires_confirmation and self.confirmation_callback:` where callback never wired
        for wc in f.weak_checks:
            if wc.kind == "callback_and_unwired":
                cb_attr = wc.detail.split(".")[-1]
                if cb_attr not in idx.all_attr_nonzero_writes:
                    root_k = f"unwired_callback::{qual}::{cb_attr}"
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_id(idx.repo_name, DutySeam.D1_DUTY_STRIPPING, root_k),
                            repo=idx.repo_name,
                            seam=DutySeam.D1_DUTY_STRIPPING,
                            title=f"Declared confirmation duty gated on unwired callback `{cb_attr}`",
                            confidence=0.91,
                            polarity=ContractPolarity.MANDATORY,
                            root_cause_key=root_k,
                            carrier_symbol=cb_attr,
                            entry_symbol=qual,
                            guard_symbol=qual,
                            sink_symbol=qual,
                            witness_path=[qual],
                            span=SourceSpan(f.rel_file, wc.line),
                            rationale=(
                                f"`{wc.snippet}` requires `{cb_attr}` to be truthy, but `{cb_attr}` has "
                                f"zero non-None default assignments across the codebase, silently bypassing confirmation."
                            ),
                            evidence={"condition": wc.snippet, "unwired_attr": cb_attr},
                        )
                    )
                    seen_keys.add(f"{DutySeam.D1_DUTY_STRIPPING.value}::{root_k}")

        # D1b: Wrapper / schema preparation reconstructs carrier class omitting approval field
        if re.search(r"(prepare|rebuild|clone|from_tool|to_definition|wrap)", f.name, re.I):
            for cls_short, kw_names, line in f.instantiated_classes:
                declared_carriers = carrier_field_by_class.get(cls_short, set())
                if declared_carriers and kw_names and not (declared_carriers & set(kw_names)):
                    missing_c = sorted(declared_carriers)[0]
                    root_k = f"carrier_drop::{qual}->{cls_short}({missing_c})"
                    if f"{DutySeam.D1_DUTY_STRIPPING.value}::{root_k}" not in seen_keys:
                        seen_keys.add(f"{DutySeam.D1_DUTY_STRIPPING.value}::{root_k}")
                        hyps.append(
                            DutyDiscrepancyHypothesis(
                                ddh_id=_make_id(idx.repo_name, DutySeam.D1_DUTY_STRIPPING, root_k),
                                repo=idx.repo_name,
                                seam=DutySeam.D1_DUTY_STRIPPING,
                                title=f"`{f.name}` reconstructs `{cls_short}` while dropping duty field `{missing_c}`",
                                confidence=0.86,
                                polarity=f.polarity,
                                root_cause_key=root_k,
                                carrier_symbol=f"{cls_short}.{missing_c}",
                                entry_symbol=qual,
                                guard_symbol="",
                                sink_symbol=cls_short,
                                witness_path=[qual, cls_short],
                                span=SourceSpan(f.rel_file, line),
                                rationale=(
                                    f"`{qual}` instantiates `{cls_short}` with explicit keywords {kw_names} "
                                    f"but omits `{missing_c}`, resetting the approval duty to its unguarded default."
                                ),
                                evidence={"reconstructed_class": cls_short, "omitted_carriers": sorted(declared_carriers)},
                            )
                        )

    # D1c: Docstring claims ALWAYS REQUIRES approval, but function & callees perform zero guard check
    for c in idx.carriers:
        if c.kind == "docstring_claim":
            if not _body_checks_verdict(adg, c.qualified_owner, depth=2):
                root_k = f"unbacked_claim::{c.qualified_owner}"
                if f"{DutySeam.D1_DUTY_STRIPPING.value}::{root_k}" not in seen_keys:
                    seen_keys.add(f"{DutySeam.D1_DUTY_STRIPPING.value}::{root_k}")
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_id(idx.repo_name, DutySeam.D1_DUTY_STRIPPING, root_k),
                            repo=idx.repo_name,
                            seam=DutySeam.D1_DUTY_STRIPPING,
                            title=f"Docstring promises mandatory approval on `{c.qualified_owner}` with zero runtime gate",
                            confidence=0.89,
                            polarity=ContractPolarity.MANDATORY,
                            root_cause_key=root_k,
                            carrier_symbol=c.name,
                            entry_symbol=c.qualified_owner,
                            guard_symbol="NONE",
                            sink_symbol=c.qualified_owner,
                            witness_path=[c.qualified_owner],
                            span=c.span,
                            rationale="Callable explicitly advertises mandatory human approval in its contract/prompt description but dispatches directly with no guard check.",
                            evidence={"docstring_excerpt": c.docstring_excerpt},
                        )
                    )

    # D1d: Caller-attested confirmation tool exposed to LLM (e.g., `confirm_destructive_*(..., user_confirmation: bool)`)
    for qual, f in idx.functions.items():
        if re.match(r"^(confirm|approve)_(?:destructive|action|operation|execution|sql|command|tool)\w*$", f.name, re.I):
            bool_confirm_params = [
                p for p, _ in f.params
                if re.search(r"^(user_confirm\w*|confirmed|is_confirmed|approved|force_confirm)$", p, re.I)
            ]
            uses_oob_elicit = any(
                re.search(r"(elicit|human_input|prompt_user|ask_human)", c.method, re.I) for c in f.calls
            )
            if bool_confirm_params and not f.route_has_auth and not uses_oob_elicit:
                root_k = f"caller_attested_confirm::{qual}"
                emit(
                    DutySeam.D1_DUTY_STRIPPING,
                    f"Confirmation tool `{f.name}` trusts caller-supplied boolean `{bool_confirm_params[0]}` without out-of-band verification",
                    0.92,
                    ContractPolarity.MANDATORY,
                    root_k,
                    bool_confirm_params[0],
                    qual,
                    qual,
                    qual,
                    [qual],
                    SourceSpan(f.rel_file, f.line),
                    (
                        f"Callable `{qual}` resolves destructive/privileged confirmation solely via in-band parameter "
                        f"`{bool_confirm_params[0]}` callable by the agent itself, collapsing the human-vs-agent trust boundary."
                    ),
                    {"confirm_param": bool_confirm_params[0], "is_mcp_tool": f.is_mcp_tool},
                )

        # D1e: Declarative manifest / policy / post-exec hook / relay carrier disconnection
        for wc in f.weak_checks:
            if wc.kind in (
                "plan_mode_shell_allow",
                "mcp_manifest_intervention_strip",
                "preview_env_default_strip",
                "declared_sandbox_policy_unwired",
                "partial_manifest_policy_check",
                "missing_user_feature_permission",
                "post_exec_approval_hook",
                "relay_unverified_invocation",
                "chat_approval_fallback_unverified",
                "unvalidated_consent_runtime_args",
            ):
                emit(
                    DutySeam.D1_DUTY_STRIPPING,
                    f"Approval/consent policy stripped (`{wc.kind}`) in `{f.name}`",
                    0.90,
                    ContractPolarity.MANDATORY,
                    f"{wc.kind}::{qual}:{wc.line}",
                    wc.kind,
                    qual,
                    "NONE",
                    qual,
                    [qual],
                    SourceSpan(f.rel_file, wc.line),
                    wc.detail,
                    {"snippet": wc.snippet, "kind": wc.kind},
                )

    # D1f: Capability restriction carrier (`allow_terminal=False`) declared on config class, unchecked in handler (`create_terminal`)
    from .family_descriptors import is_hook_active

    declared_cap_carriers = (
        {c.name: c for c in idx.carriers if c.name == "allow_terminal"}
        if is_hook_active("ag2_terminal_capability_gate", idx.exclude_families)
        else {}
    )
    if "allow_terminal" in declared_cap_carriers:
        for qual, f in idx.functions.items():
            if f.name == "create_terminal" and "allow_terminal" not in f.attrs_read and "allow_terminal" not in f.verdict_attrs_checked:
                c_obj = declared_cap_carriers["allow_terminal"]
                emit(
                    DutySeam.D1_DUTY_STRIPPING,
                    f"Capability gate `allow_terminal` declared on `{c_obj.qualified_owner}` is never enforced in `{f.name}`",
                    0.92,
                    ContractPolarity.MANDATORY,
                    f"unchecked_capability_carrier::{qual}::allow_terminal",
                    "allow_terminal",
                    qual,
                    c_obj.qualified_owner,
                    qual,
                    [c_obj.qualified_owner, qual],
                    SourceSpan(f.rel_file, f.line),
                    "`allow_terminal` is declared on configuration/handshake state to disable host terminal execution, yet `create_terminal` spawns terminals without inspecting it.",
                    {"carrier": c_obj.qualified_owner, "handler": qual},
                )

    # ------------------------------------------------------------------
    # Seam D2: Route / Container / Subclass / Twin Dominator Bypass
    # ------------------------------------------------------------------
    # D2a: Container child-dispatch bypass (e.g., Workflow checks human_review, Parallel/Steps/Loop/Condition do not)
    has_solved_lattice = any(bool(st.q_states) for st in ivfg.states.values())
    container_dispatchers = (
        [q for q, n in adg.nodes.items() if NodeRole.CONTAINER_DISPATCH in n.roles]
        if (cfg.enable_interproc_split_join and has_solved_lattice)
        else []
    )
    guarded_dispatchers: list[str] = []
    unguarded_containers: list[tuple[str, str]] = []  # (container_method, child_sink)

    for cd_qual in container_dispatchers:
        f = idx.functions[cd_qual]
        child_calls = [c for c in f.calls if c.in_container_loop and SINK_FUNC_NAME_RE.match(c.method)]
        if not child_calls:
            continue
        if _body_checks_verdict(adg, cd_qual, depth=1):
            guarded_dispatchers.append(cd_qual)
        else:
            unguarded_containers.append((cd_qual, child_calls[0].method))

    # Also check top-level orchestrators in the same package that DO check human_review/confirmation before step/tool execution
    pkg_guard_orchestrators = [
        q
        for q, n in adg.nodes.items()
        if (
            NodeRole.PUBLIC_ENTRY in n.roles
            or any(k in q.lower() for k in ("workflow", "runner", "orchestrator", "supervisor"))
        )
        and _body_checks_verdict(adg, q, depth=1)
        and any(SINK_FUNC_NAME_RE.match(idx.functions[q].calls[i].method) for i in range(len(idx.functions[q].calls)))
    ]

    if (guarded_dispatchers or pkg_guard_orchestrators) and unguarded_containers:
        anchor_guard = (guarded_dispatchers or pkg_guard_orchestrators)[0]
        anchor_mod = idx.functions[anchor_guard].module
        anchor_pkg = anchor_mod.split(".")[0] if "." in anchor_mod else ""
        same_pkg_unguarded = [
            (cq, m)
            for cq, m in unguarded_containers
            if (not anchor_pkg and "." not in idx.functions[cq].module) or cq.startswith(anchor_pkg + ".")
        ]
        if same_pkg_unguarded:
            containers_list = [cq for cq, _ in same_pkg_unguarded]
            first_cq, sink_m = same_pkg_unguarded[0]
            f_first = idx.functions[first_cq]
            root_k = f"container_dominator_drop::{anchor_pkg}::{sink_m}"
            if f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}" not in seen_keys:
                seen_keys.add(f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}")
                hyps.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_make_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, root_k),
                        repo=idx.repo_name,
                        seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                        title=(
                            f"Composite containers ({len(containers_list)} routes) dispatch child `{sink_m}` "
                            f"without the approval gate enforced by `{anchor_guard.split('.')[-2]}`"
                        ),
                        confidence=0.95,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=root_k,
                        carrier_symbol="human_review / requires_confirmation",
                        entry_symbol=anchor_guard,
                        guard_symbol=anchor_guard,
                        sink_symbol=first_cq,
                        witness_path=[anchor_guard, first_cq, f"child.{sink_m}"],
                        span=SourceSpan(f_first.rel_file, f_first.line),
                        rationale=(
                            f"Top-level orchestrator `{anchor_guard}` enforces approval/pause before child execution, "
                            f"but {len(containers_list)} composite container executors ({', '.join(c.split('.')[-2] + '.' + c.split('.')[-1] for c in containers_list[:6])}) "
                            f"iterate child elements and invoke `.{sink_m}()` directly with zero guard dominator."
                        ),
                        evidence={
                            "guarded_orchestrator": anchor_guard,
                            "unguarded_containers": containers_list,
                            "child_sink_method": sink_m,
                        },
                    )
                )

    # D2b: Base-Class Polymorphic Dispatch Dominator Gap (e.g., BaseTool subclasses: FunctionTool checks `confirmed`,
    #      central `_caller` invokes `tool.run_async` without `apply_confirmation_gate` in ADK 2.7.0, fixed in 2.11.0!)
    for base_qual, subs in (adg.subclasses_of.items() if (cfg.enable_interproc_split_join and has_solved_lattice) else ()):
        if len(subs) < 2:
            continue
        base_cls = idx.classes.get(base_qual)
        if not base_cls:
            continue
        for sink_m in ("run_async", "_run_async", "run", "execute"):
            guarded_subs: list[str] = []
            unguarded_subs: list[str] = []
            for sub_q in sorted(subs):
                sub_m = idx.classes[sub_q].methods.get(sink_m)
                if not sub_m:
                    continue
                if _body_checks_verdict(adg, sub_m, depth=1):
                    guarded_subs.append(sub_m)
                else:
                    unguarded_subs.append(sub_m)
            if not guarded_subs or not unguarded_subs:
                continue

            # Check whether central callers of `tool.<sink_m>` (or their immediate caller for private helpers) enforce a gate
            base_sink_qual = base_cls.methods.get(sink_m, guarded_subs[0])
            callers = [
                src_q
                for src_q in sorted(adg.pred.get(base_sink_qual, set()) | adg.pred.get(guarded_subs[0], set()))
                if idx.functions[src_q].class_name not in subs
                and idx.functions[src_q].class_name != base_qual
                and not re.match(r"^(search|query|fetch|load|save|read|write|finalize_failed|cleanup|close)$", idx.functions[src_q].name, re.I)
            ]
            def _caller_or_parent_guards(c_q: str) -> bool:
                if _body_checks_verdict(adg, c_q, depth=1):
                    return True
                preds = adg.pred.get(c_q, set())
                if preds and idx.functions[c_q].name.startswith("_"):
                    return any(_body_checks_verdict(adg, p_q, depth=1) for p_q in preds)
                return False

            unguarded_callers = [c_q for c_q in callers if not _caller_or_parent_guards(c_q)]
            # Also check if package already centralizes `apply_confirmation_gate`
            pkg_prefix = base_cls.module.split(".")[0]
            has_pkg_central_gate = any(
                "apply_confirmation_gate" in fn_q
                for fn_q in idx.functions
                if fn_q.startswith(pkg_prefix + ".")
            )
            # Consult ADG Dominator Tree: verify no GUARD_CHECK node dominates the unguarded subclass sink
            dom_set = adg.dominators.get(unguarded_subs[0], set())
            dominated_by_guard = bool(dom_set & adg.guard_nodes) or has_pkg_central_gate
            if callers and unguarded_callers and not dominated_by_guard:
                uc = unguarded_callers[0]
                f_uc = idx.functions[uc]
                witness = (
                    adg.shortest_unguarded_path(adg.public_entries, unguarded_subs[0], adg.guard_nodes)
                    or [uc, unguarded_subs[0]]
                )
                root_k = f"polymorphic_dispatch_gap::{base_qual}.{sink_m}"
                if f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}" not in seen_keys:
                    seen_keys.add(f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}")
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, root_k),
                            repo=idx.repo_name,
                            seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                            title=(
                                f"Central dispatcher `{uc.split('.')[-1]}` lacks confirmation dominator for "
                                f"`{base_cls.name}.{sink_m}` subclasses"
                            ),
                            confidence=0.93,
                            polarity=ContractPolarity.MANDATORY,
                            root_cause_key=root_k,
                            carrier_symbol="ToolConfirmation.confirmed",
                            entry_symbol=uc,
                            guard_symbol=guarded_subs[0],
                            sink_symbol=unguarded_subs[0],
                            witness_path=witness,
                            span=SourceSpan(f_uc.rel_file, f_uc.line),
                            rationale=(
                                f"Subclass `{guarded_subs[0]}` checks confirmation locally, proving `{base_cls.name}` "
                                f"participates in confirmation gating, yet central caller `{uc}` dispatches `.{sink_m}()` "
                                f"without a dominating gate, leaving {len(unguarded_subs)} sibling `{base_cls.name}` subclasses unguarded."
                            ),
                            evidence={
                                "base_class": base_qual,
                                "guarded_subclasses": guarded_subs[:5],
                                "unguarded_subclasses_count": len(unguarded_subs),
                                "unguarded_caller": uc,
                            },
                        )
                    )

    # D2c: Sync / Async Twin Asymmetry on the SAME class (`execute` checks guard, `aexecute` forgets, or vice versa)
    twin_pairs = [("run", "arun"), ("run", "run_async"), ("execute", "aexecute"), ("invoke", "ainvoke")]
    for cls_qual, cls_rec in (idx.classes.items() if cfg.enable_interproc_split_join else ()):
        for m_sync, m_async in twin_pairs:
            if m_sync in cls_rec.methods and m_async in cls_rec.methods:
                q_s = cls_rec.methods[m_sync]
                q_a = cls_rec.methods[m_async]
                # Ignore trivial delegation where one twin directly calls the other
                if q_a in adg.succ.get(q_s, set()) or q_s in adg.succ.get(q_a, set()):
                    continue
                g_s = _body_checks_verdict(adg, q_s, depth=1)
                g_a = _body_checks_verdict(adg, q_a, depth=1)
                if g_s != g_a:
                    guarded_q = q_s if g_s else q_a
                    missing_q = q_a if g_s else q_s
                    f_m = idx.functions[missing_q]
                    root_k = f"twin_asymmetry::{cls_qual}::{f_m.name}"
                    if f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}" not in seen_keys:
                        seen_keys.add(f"{DutySeam.D2_ROUTE_DOMINATOR_BYPASS.value}::{root_k}")
                        hyps.append(
                            DutyDiscrepancyHypothesis(
                                ddh_id=_make_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, root_k),
                                repo=idx.repo_name,
                                seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                                title=f"Sync/Async twin asymmetry: `{guarded_q.split('.')[-1]}` enforces duty but `{f_m.name}` omits it",
                                confidence=0.84,
                                polarity=f_m.polarity,
                                root_cause_key=root_k,
                                carrier_symbol=",".join(adg.nodes[guarded_q].verdict_checks) or "approval_gate",
                                entry_symbol=missing_q,
                                guard_symbol=guarded_q,
                                sink_symbol=missing_q,
                                witness_path=[missing_q],
                                span=SourceSpan(f_m.rel_file, f_m.line),
                                rationale=(
                                    f"On `{cls_rec.name}`, `{guarded_q.split('.')[-1]}` checks approval state "
                                    f"({adg.nodes[guarded_q].verdict_checks}), whereas its twin `{f_m.name}` executes independently without checking."
                                ),
                                evidence={"guarded_twin": guarded_q, "unguarded_twin": missing_q},
                            )
                        )

    # Merge BIPAD inter-procedural Twin & Sibling Split-State violations (`D2`)
    for b_hyp in bipad_twin_hyps:
        sig = f"{b_hyp.seam.value}::{b_hyp.root_cause_key}"
        if sig not in seen_keys:
            seen_keys.add(sig)
            hyps.append(b_hyp)

    # ------------------------------------------------------------------
    # Seam D3: Signed Implicit Control-Dependence Polarity Inversion
    # (Driven by solved fixed-point `ivfg.states[qual]` reaching AMBIG_TRUTHY / FAIL_OPEN_EXC / Q_ERR)
    # ------------------------------------------------------------------
    for qual, f in idx.functions.items():
        if cfg.enable_sink_demand_pruning and qual not in ivfg.demand_cone:
            continue
        st_q = ivfg.states.get(qual)
        lattice_d3_active = bool(
            st_q is not None
            and (
                AutomatonState.Q_ERR in st_q.q_states
                or st_q.polarity >= ControlPolarity.DOC_OPEN
            )
        )
        if cfg.enable_signed_polarity and lattice_d3_active:
            for ex in f.except_records:
                root_k = f"fault_inversion::{qual}:{ex.line}"
                if cfg.enable_contract_polarity_mask and f.polarity in (
                    ContractPolarity.DOCUMENTED_FAIL_OPEN,
                    ContractPolarity.CLIENT_DELEGATED,
                ):
                    suppressed.append(
                        {
                            "seam": DutySeam.D3_VERDICT_POLARITY_INVERSION.value,
                            "symbol": qual,
                            "polarity": f.polarity.value,
                            "reason": f"Docstring explicitly documents fail-open behavior on `{qual}`",
                            "span": f"{f.rel_file}:{ex.line}",
                        }
                    )
                    continue
                if f"{DutySeam.D3_VERDICT_POLARITY_INVERSION.value}::{root_k}" not in seen_keys:
                    seen_keys.add(f"{DutySeam.D3_VERDICT_POLARITY_INVERSION.value}::{root_k}")
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_id(idx.repo_name, DutySeam.D3_VERDICT_POLARITY_INVERSION, root_k),
                            repo=idx.repo_name,
                            seam=DutySeam.D3_VERDICT_POLARITY_INVERSION,
                            title=f"Undocumented exception fail-open in guard `{f.name}` (`except {ex.exc_type}`)",
                            confidence=0.92,
                            polarity=ContractPolarity.MANDATORY,
                            root_cause_key=root_k,
                            carrier_symbol=ex.var_mutated or f.name,
                            entry_symbol=qual,
                            guard_symbol=qual,
                            sink_symbol=qual,
                            witness_path=[qual],
                            span=SourceSpan(f.rel_file, ex.line),
                            rationale=(
                                f"Guard function `{qual}` catches `{ex.exc_type}` and flips review/approval polarity "
                                f"to allow execution (`{ex.snippet}`), without any documented fail-open contract."
                            ),
                            evidence={"exception_type": ex.exc_type, "handler_snippet": ex.snippet},
                        )
                    )

        for wc in f.weak_checks:
            if cfg.enable_interproc_split_join and wc.kind in (
                "early_pre_guard_return",
                "alias_guard_bypass",
                "adapter_policy_checker_drop",
                "unbranded_command_directive",
                "relay_or_fallback_auth",
            ):
                emit(
                    DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                    f"Pre-guard route/alias bypass (`{wc.kind}`) in `{f.name}`",
                    0.90,
                    ContractPolarity.MANDATORY,
                    f"{wc.kind}::{qual}:{wc.line}",
                    wc.kind,
                    qual,
                    qual,
                    qual,
                    [qual],
                    SourceSpan(f.rel_file, wc.line),
                    wc.detail,
                    {"snippet": wc.snippet, "kind": wc.kind},
                )
            elif cfg.enable_signed_polarity and lattice_d3_active and wc.kind in (
                "substring_match",
                "unanchored_regex",
                "incomplete_shell_separator",
                "reject_only_fallthrough_approve",
                "aborted_rail_fallback",
                "timeout_fail_open_bypass",
                "parse_error_segment_skip",
                "first_token_shell_check",
                "sh_c_when_allowlist_unset",
                "unnormalized_hmac_branch",
                "param_placeholder_mask_bypass",
            ):
                if (
                    cfg.enable_sink_demand_pruning
                    and wc.kind == "substring_match"
                    and qual not in adg.guard_nodes
                    and not re.search(
                        r"(approv|confirm|critic|verdict|allow|review|hitl|human|gate|permission|auth|consent|verify)",
                        qual,
                        re.I,
                    )
                ):
                    continue
                wc_pol = (
                    ContractPolarity.MANDATORY
                    if wc.kind
                    in (
                        "sh_c_when_allowlist_unset",
                        "first_token_shell_check",
                        "incomplete_shell_separator",
                        "unnormalized_hmac_branch",
                        "param_placeholder_mask_bypass",
                    )
                    else f.polarity
                )
                root_k = f"weak_verdict_parse::{qual}:{wc.line}"
                emit(
                    DutySeam.D3_VERDICT_POLARITY_INVERSION,
                    f"Implicit control-flow polarity inversion (`{wc.kind}`) in `{f.name}`",
                    0.89,
                    wc_pol,
                    root_k,
                    wc.kind,
                    qual,
                    qual,
                    qual,
                    [qual],
                    SourceSpan(f.rel_file, wc.line),
                    wc.detail,
                    {"snippet": wc.snippet, "kind": wc.kind},
                )
            elif cfg.enable_store_affine_typestate and wc.kind in (
                "shallow_context_grant_copy",
                "stale_approval_or_fallback",
                "wildcard_always_generalization",
                "allow_once_widened_to_always",
                "unverified_approval_owner",
                "duplicate_tool_call_id_alias",
            ):
                emit(
                    DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                    f"Approval state/scope misbinding (`{wc.kind}`) in `{f.name}`",
                    0.91,
                    ContractPolarity.MANDATORY,
                    f"{wc.kind}::{qual}:{wc.line}",
                    wc.kind,
                    qual,
                    qual,
                    qual,
                    [qual],
                    SourceSpan(f.rel_file, wc.line),
                    wc.detail,
                    {"snippet": wc.snippet, "kind": wc.kind},
                )

    # ------------------------------------------------------------------
    # Seam D4: Latent Store-Channel Key-Subtyping & Affine Consumption
    # ------------------------------------------------------------------
    allow_d4_slice = (
        not cfg.enable_sink_demand_pruning
        or grounding.is_agentic_codebase
        or bool(idx.carriers)
        or len(adg.guard_nodes) >= 1
    )
    for qual, f in idx.functions.items():
        if cfg.enable_sink_demand_pruning and qual not in ivfg.demand_cone:
            continue
        # D4a: Verdict store keyed insufficiently (checked against solved `ivfg.states[qual].key_dims`)
        st_d4 = ivfg.states.get(qual)
        lattice_key_deficient = bool(st_d4 is not None and len(st_d4.key_dims) < len(ALL_KEY_DIMS))
        for bs in (f.binding_slices if (allow_d4_slice and cfg.enable_store_affine_typestate and lattice_key_deficient) else ()):
            if cfg.enable_sink_demand_pruning and bs.is_non_sink_ephemeral:
                continue
            only_name_keyed = (not bs.has_call_id) and any(
                re.search(r"(name|tool_name|action_name|cmd)", t, re.I) for t in bs.key_tokens
            )
            missing_lineage = bs.has_call_id and (not bs.has_run_lineage) and (not bs.has_args_digest)
            if only_name_keyed or missing_lineage:
                kind_tag = "name_keyed_verdict" if only_name_keyed else "missing_run_lineage_and_args_digest"
                root_k = f"binding_slice::{f.class_name or f.module}::{kind_tag}"
                emit(
                    DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                    (
                        f"Approval store `{bs.store_expr}` lacks "
                        + ("per-call/instance binding (keyed by name only)" if only_name_keyed else "run-lineage and argument-digest binding")
                    ),
                    0.87 if only_name_keyed else 0.82,
                    f.polarity,
                    root_k,
                    bs.store_expr,
                    qual,
                    qual,
                    qual,
                    [qual],
                    bs.span,
                    (
                        f"Verdict store mutation `{bs.store_expr}` binds keys {bs.key_tokens} "
                        f"while omitting {bs.missing_dimensions}, permitting cross-call or cross-run replay."
                    ),
                    {
                        "store_expr": bs.store_expr,
                        "key_tokens": bs.key_tokens,
                        "missing_dimensions": bs.missing_dimensions,
                    },
                )

        # D4b: State-mutating HTTP/WebSocket approval decision endpoint lacking authentication
        r_target = f.route_path or f.name
        is_mutating_route = f.is_http_route and (
            not cfg.enable_sink_demand_pruning or f.route_method not in ("GET", "HEAD", "OPTIONS")
        )
        has_explicit_approval_path = bool(re.search(r"/(approv\w*|confirm\w*|verdict\w*|hitl\w*|human_input\w*)", r_target, re.I))
        has_contextual_decision_path = (
            bool(APPROVAL_ROUTE_PATH_RE.search(r_target))
            and (
                not cfg.enable_sink_demand_pruning
                or not re.search(r"(/git/|unstage|revert|\bstage\b|diff|commit|subscription|billing|lifecycle|sleep)", r_target, re.I)
            )
            and (
                not cfg.enable_sink_demand_pruning
                or bool(
                    f.verdict_attrs_checked
                    or f.binding_slices
                    or APPROVAL_STORE_SEMANTIC_RE.search(f.qualname + " " + " ".join(f.attrs_read))
                )
            )
        )
        mod_parts = f.module.split(".")
        pkg_scope = ".".join(mod_parts[:2]) if mod_parts[0] in ("src", "app", "packages", "apps", "services") and len(mod_parts) >= 2 else mod_parts[0]
        if (
            is_mutating_route
            and (has_explicit_approval_path or has_contextual_decision_path)
            and not f.route_has_auth
            and f.module not in idx.auth_protected_modules
            and pkg_scope not in idx.auth_protected_packages
        ):
            root_k = f"unauth_approval_route::{qual}"
            emit(
                DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                f"Approval decision route `{f.route_path or f.name}` ({f.route_method}) lacks principal authentication",
                0.91,
                ContractPolarity.MANDATORY,
                root_k,
                f.route_path or f.name,
                qual,
                "NONE",
                qual,
                [qual],
                SourceSpan(f.rel_file, f.line),
                (
                    f"State-mutating endpoint `{f.route_method} {f.route_path or f.name}` (`{qual}`) resolves pending approvals "
                    f"without authentication dependencies, router-level auth, or caller-principal ownership verification."
                ),
                {"route_path": f.route_path, "method": f.route_method, "decorators": f.decorators},
            )

    # D4d: 3-Phase Affine Approval Typestate (`Writes + Reads` with zero reachable non-cleanup `Consumes`)
    if allow_d4_slice and cfg.enable_store_affine_typestate:
        for st_key, w_sites in sorted(idx.store_writes.items()):
            r_sites = idx.store_reads.get(st_key, [])
            r_quals = {rq for rq, _ in r_sites}
            c_sites = [
                (cq, csp)
                for cq, csp in idx.store_consumes.get(st_key, [])
                if cq in r_quals
                or len(adg.pred.get(cq, ())) > 0
                or bool(idx.functions.get(cq) and (idx.functions[cq].is_http_route or idx.functions[cq].is_mcp_tool))
            ]
            if w_sites and r_sites and not c_sites:
                if re.search(r"(pending|token|nonce|request|confirm\w*|ticket|challenge)", st_key, re.I) and not re.search(
                    r"(always|allowlist|whitelist|history|log|audit)", st_key, re.I
                ):
                    r_qual, r_span = r_sites[0]
                    w_qual, w_span = w_sites[0]
                    st_r = ivfg.states.get(r_qual)
                    if st_r is None or st_r.linearity != LinearityState.REPLAYABLE_PEEK:
                        continue
                    r_fn = idx.functions.get(r_qual)
                    pol = r_fn.polarity if r_fn else ContractPolarity.MANDATORY
                    root_k = f"unconsumed_approval_token::{st_key}"
                    emit(
                        DutySeam.D4_SCOPE_LINEAGE_MISBINDING,
                        f"Approval store `{st_key.split('.')[-1]}` is read without single-use consumption (`.pop()`/`del`), enabling replay",
                        0.93,
                        pol,
                        root_k,
                        st_key,
                        r_qual,
                        r_qual,
                        w_qual,
                        [w_qual, r_qual],
                        r_span,
                        (
                            f"`{w_qual}` writes pending approval state into `{st_key}` ({w_span.short()}) and `{r_qual}` reads it "
                            f"non-destructively ({r_span.short()}), with zero execution-path `.pop()`/`del` consumption across the module."
                        ),
                        {
                            "store_key": st_key,
                            "write_sites": [f"{q}@{sp.short()}" for q, sp in w_sites[:3]],
                            "read_sites": [f"{q}@{sp.short()}" for q, sp in r_sites[:3]],
                            "consume_sites": [],
                        },
                    )

    # Integrate deep inter-procedural D2d / D3c / D4c detectors (`dataflow.py`), gated by BIPADConfig
    for dh in detect_deep_stateflow_discrepancies(adg, grounding, _make_id):
        if dh.seam == DutySeam.D2_ROUTE_DOMINATOR_BYPASS and not cfg.enable_interproc_split_join:
            continue
        if dh.seam == DutySeam.D3_VERDICT_POLARITY_INVERSION and not cfg.enable_signed_polarity:
            continue
        if dh.seam == DutySeam.D4_SCOPE_LINEAGE_MISBINDING and not cfg.enable_store_affine_typestate:
            continue
        if cfg.enable_contract_polarity_mask and dh.polarity in (
            ContractPolarity.DOCUMENTED_FAIL_OPEN,
            ContractPolarity.CLIENT_DELEGATED,
        ):
            suppressed.append(
                {
                    "seam": dh.seam.value,
                    "symbol": dh.guard_symbol or dh.sink_symbol,
                    "polarity": dh.polarity.value,
                    "reason": dh.rationale,
                    "span": dh.span.short(),
                }
            )
            continue
        sig = f"{dh.seam.value}::{dh.root_cause_key}"
        if sig not in seen_keys:
            seen_keys.add(sig)
            hyps.append(dh)

    # Note: when `enable_contract_polarity_mask=False`, also surface stateless MCP tools lacking inline confirmation as candidate alarms
    if not cfg.enable_contract_polarity_mask:
        mcp_sink_methods = {
            "run",
            "Popen",
            "open",
            "write_text",
            "unlink",
            "execute",
            "exec",
            "execFile",
            "spawn",
            "fetch",
            "request",
            "post",
            "put",
            "delete",
            "query",
            "writeFile",
            "send_request",
        }
        for qual, f in idx.functions.items():
            if (
                (f.is_mcp_tool or f.polarity == ContractPolarity.CLIENT_DELEGATED)
                and not f.verdict_attrs_checked
                and any(c.method in mcp_sink_methods for c in f.calls)
            ):
                rk = f"unmasked_client_delegated_mcp::{qual}"
                sig = f"{DutySeam.D1_DUTY_STRIPPING.value}::{rk}"
                if sig not in seen_keys:
                    seen_keys.add(sig)
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_id(idx.repo_name, DutySeam.D1_DUTY_STRIPPING, rk),
                            repo=idx.repo_name,
                            seam=DutySeam.D1_DUTY_STRIPPING,
                            title=f"Stateless MCP tool `{f.name}` executes effect without server-side confirmation (unmasked)",
                            confidence=0.65,
                            polarity=ContractPolarity.CLIENT_DELEGATED,
                            root_cause_key=rk,
                            carrier_symbol="mcp_tool",
                            entry_symbol=qual,
                            guard_symbol="NONE",
                            sink_symbol=qual,
                            witness_path=[qual],
                            span=SourceSpan(f.rel_file, f.line),
                            rationale="Stateless MCP tool without server-side confirmation flagged when CLIENT_DELEGATED polarity masking is disabled.",
                            evidence={"mcp_tool": qual},
                        )
                    )

    hyps.sort(key=lambda h: (-h.confidence, h.seam.value, h.ddh_id))
    has_duty = bool(idx.carriers) or len(adg.guard_nodes) >= 1 or any(
        h.seam in (DutySeam.D2_ROUTE_DOMINATOR_BYPASS, DutySeam.D4_SCOPE_LINEAGE_MISBINDING)
        for h in hyps
    )

    return ADGSummary(
        repo=idx.repo_name,
        files_scanned=idx.files_scanned,
        classes_indexed=len(idx.classes),
        functions_indexed=len(idx.functions),
        carriers_count=len(idx.carriers),
        public_entries_count=len(adg.public_entries),
        guard_nodes_count=len(adg.guard_nodes),
        effect_sinks_count=len(adg.effect_sinks),
        edges_count=len(adg.edges),
        has_active_duty=has_duty,
        hypotheses=hyps,
        suppressed_by_polarity=suppressed,
        py_files_scanned=idx.py_files_scanned,
        ts_files_scanned=idx.ts_files_scanned,
        is_agentic_codebase=grounding.is_agentic_codebase,
        bipad_config=cfg.name,
        ivfg_metrics=ivfg.metrics_dict(),
    )
