"""Implicit Verdict-Flow Graph (`IVFG`), Affine Duty Automaton, and `BIPAD` Worklist Solver.

Implements the formal methodology of AgentDuty (§3–§4):
  1. **Parameterized Affine Approval Automaton (`AutomatonState`)**:
       q0_DECLARED -> q1_INTERCEPTED -> q2_VERIFIED_POS -> q3_REDEEMED -> q4_COMMITTED
     with illegal sink transitions projecting exhaustively onto D1, D2, D3, and D4.
  2. **Four-Component Finite Product Lattice (`ProductDutyState`)**:
       L = P(AutomatonState) x ControlPolarity x P(KeyDim)_superset x LinearityState
     with exact finite height H = 16 (6 + 4 + 4 + 2) guaranteeing linear-time monotonic convergence.
  3. **Implicit Verdict-Flow Graph (`ImplicitVerdictFlowGraph`)**:
     Extends inter-procedural call/delegation edges (`E_call`) with:
       - Signed Control-Dependence Edges (`E_cd`: +, -, exc, or_fallback, partial_token)
       - Latent Store-Channel Bridges (`E_chan`: connecting Turn-1 suspend writers M[k_w]
         to Turn-2 resume readers M[k_r] with key-dimension meet and affine consumption).
  4. **`BIPAD` Bi-Directional Worklist Algorithm (`bipad_solve`)**:
       - Step 1: Backward Sink-Demand Cone Pruning (`G_down`)
       - Step 2: Forward Polarity- & Linearity-Aware Worklist Fixed-Point Iteration
       - Step 3: Unified Soundness & Twin-Differential Oracle (`Sound(s)`)
     Supports clean modular ablation via `BIPADConfig` (`ABLATION_PRESETS`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
import hashlib
import re
from typing import Any

from ..models import (
    ContractPolarity,
    DutyDiscrepancyHypothesis,
    DutySeam,
    NodeRole,
    SourceSpan,
)
from .dataflow import AgenticGroundingProfile
from .graph_builder import ApprovalDutyGraph


class AutomatonState(str, Enum):
    """5-state Parameterized Affine Approval Duty Automaton + Error Sink."""

    Q0_DECLARED = "Q0_DECLARED"
    Q1_INTERCEPTED = "Q1_INTERCEPTED"
    Q2_VERIFIED_POS = "Q2_VERIFIED_POS"
    Q3_REDEEMED = "Q3_REDEEMED"
    Q4_COMMITTED = "Q4_COMMITTED"
    Q_ERR = "Q_ERR"


class ControlPolarity(IntEnum):
    """Implicit Control-Dependence Polarity Lattice (ordered from strict to fail-open)."""

    BOT = 0
    STRICT_ALLOW = 1
    DOC_OPEN = 2
    AMBIG_TRUTHY = 3
    FAIL_OPEN_EXC = 4


class KeyDim(str, Enum):
    """Context-binding dimensions carried across latent state-store channels."""

    PRIN = "PRIN"
    SESS = "SESS"
    TOOL = "TOOL"
    ARGS = "ARGS"


ALL_KEY_DIMS: frozenset[KeyDim] = frozenset(
    {KeyDim.PRIN, KeyDim.SESS, KeyDim.TOOL, KeyDim.ARGS}
)


class LinearityState(IntEnum):
    """Affine verdict consumption lattice (at-most-once capability semantics)."""

    UNREAD = 0
    AFFINE_CONSUMED = 1
    REPLAYABLE_PEEK = 2


@dataclass(frozen=True)
class ProductDutyState:
    """Element d_hat = <Q_hat, polarity, key_dims, linearity> of product lattice L."""

    q_states: frozenset[AutomatonState] = frozenset()
    polarity: ControlPolarity = ControlPolarity.BOT
    key_dims: frozenset[KeyDim] = ALL_KEY_DIMS
    linearity: LinearityState = LinearityState.UNREAD

    def join(self, other: ProductDutyState) -> ProductDutyState:
        """Least upper bound (join) in product lattice L."""
        return ProductDutyState(
            q_states=self.q_states | other.q_states,
            polarity=ControlPolarity(max(int(self.polarity), int(other.polarity))),
            key_dims=self.key_dims & other.key_dims,
            linearity=LinearityState(max(int(self.linearity), int(other.linearity))),
        )


@dataclass(frozen=True)
class BIPADConfig:
    """Modular configuration controlling the 5 core pillars of IVFG + BIPAD for ablation."""

    name: str = "BIPAD_FULL"
    enable_sink_demand_pruning: bool = True
    enable_interproc_split_join: bool = True
    enable_signed_polarity: bool = True
    enable_store_affine_typestate: bool = True
    enable_contract_polarity_mask: bool = True


ABLATION_PRESETS: dict[str, BIPADConfig] = {
    "BIPAD_FULL": BIPADConfig(name="BIPAD_FULL"),
    "NO_DEMAND_PRUNE": BIPADConfig(
        name="NO_DEMAND_PRUNE",
        enable_sink_demand_pruning=False,
    ),
    "NO_INTERPROC_SPLIT": BIPADConfig(
        name="NO_INTERPROC_SPLIT",
        enable_interproc_split_join=False,
    ),
    "NO_SIGNED_POLARITY": BIPADConfig(
        name="NO_SIGNED_POLARITY",
        enable_signed_polarity=False,
    ),
    "NO_STORE_AFFINE": BIPADConfig(
        name="NO_STORE_AFFINE",
        enable_store_affine_typestate=False,
    ),
    "NO_POLARITY_MASK": BIPADConfig(
        name="NO_POLARITY_MASK",
        enable_contract_polarity_mask=False,
    ),
}


@dataclass(frozen=True)
class IVFGEdge:
    """Directed edge in the Implicit Verdict-Flow Graph (`IVFG`)."""

    src: str
    dst: str
    edge_type: str  # "call" | "cd_signed" | "store_bridge" | "twin_peer"
    polarity_sign: ControlPolarity = ControlPolarity.STRICT_ALLOW
    channel_key_dims: frozenset[KeyDim] = ALL_KEY_DIMS
    channel_linearity: LinearityState = LinearityState.UNREAD
    label: str = ""


@dataclass
class ImplicitVerdictFlowGraph:
    """Unified Implicit Verdict-Flow Graph G_IVF = (V, E_call U E_cd U E_chan)."""

    adg: ApprovalDutyGraph
    edges: list[IVFGEdge] = field(default_factory=list)
    succ: dict[str, list[IVFGEdge]] = field(default_factory=dict)
    pred_nodes: dict[str, set[str]] = field(default_factory=dict)
    demand_cone: set[str] = field(default_factory=set)
    states: dict[str, ProductDutyState] = field(default_factory=dict)
    n_call_edges: int = 0
    n_signed_cd_edges: int = 0
    n_store_bridge_edges: int = 0
    worklist_iterations: int = 0

    def add_ivf_edge(self, edge: IVFGEdge) -> None:
        self.edges.append(edge)
        self.succ.setdefault(edge.src, []).append(edge)
        self.pred_nodes.setdefault(edge.dst, set()).add(edge.src)

    def metrics_dict(self) -> dict[str, Any]:
        total_v = max(1, len(self.adg.nodes))
        return {
            "ivfg_nodes": len(self.adg.nodes),
            "ivfg_call_edges": self.n_call_edges,
            "ivfg_signed_cd_edges": self.n_signed_cd_edges,
            "ivfg_store_bridge_edges": self.n_store_bridge_edges,
            "demand_cone_nodes": len(self.demand_cone),
            "demand_pruned_ratio": round(1.0 - (len(self.demand_cone) / total_v), 4),
            "bipad_worklist_iterations": self.worklist_iterations,
        }


def _make_ddh_id(repo: str, seam: DutySeam, root_key: str) -> str:
    digest = hashlib.sha1(f"{repo}|{seam.value}|{root_key}".encode()).hexdigest()[:8]
    return f"DDH-{seam.value[:2]}-{digest}"


def _slice_key_dims(bs: Any) -> frozenset[KeyDim]:
    dims: set[KeyDim] = set()
    if bs.has_principal_auth:
        dims.add(KeyDim.PRIN)
    if bs.has_run_lineage or bs.has_call_id:
        dims.add(KeyDim.SESS)
    if bs.has_tool_identity or bs.has_call_id:
        dims.add(KeyDim.TOOL)
    if bs.has_args_digest:
        dims.add(KeyDim.ARGS)
    return frozenset(dims)


def build_ivfg(
    adg: ApprovalDutyGraph,
    grounding: AgenticGroundingProfile,
    config: BIPADConfig,
) -> ImplicitVerdictFlowGraph:
    """Lift `ApprovalDutyGraph` into an `ImplicitVerdictFlowGraph` (`IVFG`)."""
    ivfg = ImplicitVerdictFlowGraph(adg=adg)
    idx = adg.index

    # 1. Lift inter-procedural call / container / polymorphic edges (`E_call`)
    for e in adg.edges:
        pol = ControlPolarity.STRICT_ALLOW if e.guarded_at_callsite else ControlPolarity.BOT
        ivfg.add_ivf_edge(
            IVFGEdge(
                src=e.src,
                dst=e.dst,
                edge_type="call",
                polarity_sign=pol,
                label=e.kind,
            )
        )
        ivfg.n_call_edges += 1

    # 2. Lift intra/inter-procedural Signed Control-Dependence Edges (`E_cd`)
    for qual, f in idx.functions.items():
        if qual not in adg.nodes:
            continue
        has_fail_open_exc = any(
            ex.sets_false_or_allows or ex.returns_allow_or_false for ex in f.except_records
        )
        has_weak_pol = any(
            wc.kind
            in (
                "substring_match",
                "unanchored_regex",
                "incomplete_shell_separator",
                "reject_only_fallthrough_approve",
                "callback_falsy_dict_overwrite",
                "aborted_rail_fallback",
                "post_rail_pre_event_fallback",
                "timeout_fail_open_bypass",
                "parse_error_segment_skip",
                "first_token_shell_check",
                "sh_c_when_allowlist_unset",
                "unnormalized_hmac_branch",
                "param_placeholder_mask_bypass",
            )
            for wc in f.weak_checks
        )
        if has_fail_open_exc or has_weak_pol:
            if config.enable_contract_polarity_mask and f.polarity in (
                ContractPolarity.DOCUMENTED_FAIL_OPEN,
                ContractPolarity.CLIENT_DELEGATED,
            ):
                sign = ControlPolarity.DOC_OPEN
            elif not config.enable_signed_polarity:
                sign = ControlPolarity.STRICT_ALLOW
            else:
                sign = (
                    ControlPolarity.FAIL_OPEN_EXC
                    if has_fail_open_exc
                    else ControlPolarity.AMBIG_TRUTHY
                )
            targets = sorted(set(adg.succ.get(qual, ())) | {qual})
            for dst in targets:
                ivfg.add_ivf_edge(
                    IVFGEdge(
                        src=qual,
                        dst=dst,
                        edge_type="cd_signed",
                        polarity_sign=sign,
                        label="implicit_cd_polarity",
                    )
                )
                ivfg.n_signed_cd_edges += 1

    # 3. Synthesize Latent Store-Channel Bridges (`E_chan`: Turn-1 write -> Turn-2 read & intra-store key slices)
    if config.enable_store_affine_typestate:
        for qual, f in idx.functions.items():
            if qual in adg.nodes and f.binding_slices:
                s_dims = ALL_KEY_DIMS
                for bs in f.binding_slices:
                    if config.enable_sink_demand_pruning and bs.is_non_sink_ephemeral:
                        continue
                    s_dims = s_dims & _slice_key_dims(bs)
                if len(s_dims) < len(ALL_KEY_DIMS):
                    ivfg.add_ivf_edge(
                        IVFGEdge(
                            src=qual,
                            dst=qual,
                            edge_type="store_bridge",
                            polarity_sign=ControlPolarity.STRICT_ALLOW,
                            channel_key_dims=s_dims,
                            channel_linearity=LinearityState.UNREAD,
                            label="slice_key_subtyping",
                        )
                    )
                    ivfg.n_store_bridge_edges += 1
        for st_key, w_sites in sorted(idx.store_writes.items()):
            r_sites = idx.store_reads.get(st_key, [])
            r_quals = {rq for rq, _ in r_sites}
            raw_c_sites = idx.store_consumes.get(st_key, [])
            active_c_sites = [
                (cq, csp)
                for cq, csp in raw_c_sites
                if cq in r_quals
                or len(adg.pred.get(cq, ())) > 0
                or bool(idx.functions.get(cq) and (idx.functions[cq].is_http_route or idx.functions[cq].is_mcp_tool))
            ]
            lin = (
                LinearityState.AFFINE_CONSUMED
                if active_c_sites
                else LinearityState.REPLAYABLE_PEEK
            )
            for w_qual, _ in w_sites:
                if w_qual not in adg.nodes:
                    continue
                w_fn = idx.functions.get(w_qual)
                w_dims = ALL_KEY_DIMS
                if w_fn and w_fn.binding_slices:
                    w_dims = _slice_key_dims(w_fn.binding_slices[0])
                for r_qual, _ in r_sites:
                    if r_qual not in adg.nodes:
                        continue
                    r_fn = idx.functions.get(r_qual)
                    r_dims = ALL_KEY_DIMS
                    if r_fn and r_fn.binding_slices:
                        r_dims = _slice_key_dims(r_fn.binding_slices[0])
                    ivfg.add_ivf_edge(
                        IVFGEdge(
                            src=w_qual,
                            dst=r_qual,
                            edge_type="store_bridge",
                            polarity_sign=ControlPolarity.STRICT_ALLOW,
                            channel_key_dims=w_dims & r_dims,
                            channel_linearity=lin,
                            label=f"chan:{st_key}",
                        )
                    )
                    ivfg.n_store_bridge_edges += 1

    # 4. Step 1 of BIPAD: Backward Sink-Demand Cone Pruning (`G_down`)
    if not config.enable_sink_demand_pruning:
        ivfg.demand_cone = set(adg.nodes.keys())
    else:
        seeds: set[str] = (
            set(grounding.direct_sensitive_sinks)
            | set(adg.effect_sinks)
            | set(adg.guard_nodes)
            | {
                q
                for q, n in adg.nodes.items()
                if NodeRole.STATE_STORE in n.roles or n.is_http_route
            }
            | {
                rq
                for r_list in idx.store_reads.values()
                for rq, _ in r_list
                if rq in adg.nodes
            }
        )
        # Include functions carrying explicit approval/policy exception handlers or weak duty records
        for qual, f in idx.functions.items():
            if f.except_records or any(
                wc.kind != "substring_match"
                or re.search(r"(approv|confirm|critic|verdict|allow|review|hitl|human|gate|permission)", qual, re.I)
                for wc in f.weak_checks
            ):
                seeds.add(qual)
        cone = set(seeds)
        q_back: deque[str] = deque(sorted(seeds))
        while q_back:
            cur = q_back.popleft()
            for p_node in sorted(ivfg.pred_nodes.get(cur, set()) | adg.pred.get(cur, set())):
                if p_node not in cone:
                    cone.add(p_node)
                    q_back.append(p_node)
        # Also include 1-hop forward callees of seeds in active cone
        for s_node in sorted(cone):
            for c_node in sorted(adg.succ.get(s_node, ())):
                cone.add(c_node)
        ivfg.demand_cone = cone

    # Canonicalize outgoing edge lists per node for 100% PYTHONHASHSEED-independent worklist order
    for src_k in list(ivfg.succ.keys()):
        ivfg.succ[src_k].sort(
            key=lambda e: (
                e.dst,
                e.edge_type,
                int(e.polarity_sign),
                tuple(sorted(d.value for d in e.channel_key_dims)),
                int(e.channel_linearity),
                e.label,
            )
        )

    return ivfg


def bipad_solve(
    adg: ApprovalDutyGraph,
    grounding: AgenticGroundingProfile,
    config: BIPADConfig | None = None,
) -> tuple[ImplicitVerdictFlowGraph, list[DutyDiscrepancyHypothesis]]:
    """Execute `BIPAD` forward abstract interpretation & Twin-Differential Oracle."""
    cfg = config or BIPADConfig()
    ivfg = build_ivfg(adg, grounding, cfg)
    idx = adg.index

    # Initialize all nodes in `demand_cone` to lattice bottom, then seed entry/guard/store transitions via `join`
    worklist: deque[str] = deque()
    in_wl: set[str] = set()

    ordered_cone = sorted(ivfg.demand_cone)
    for q in ordered_cone:
        if q in adg.nodes:
            ivfg.states[q] = ProductDutyState()

    for q in ordered_cone:
        node = adg.nodes.get(q)
        if not node:
            continue
        f = idx.functions.get(q)
        init_qs: set[AutomatonState] = set()
        if NodeRole.PUBLIC_ENTRY in node.roles or (f and f.is_public):
            init_qs.add(AutomatonState.Q0_DECLARED)
        if NodeRole.GUARD_CHECK in node.roles or (f and f.verdict_attrs_checked):
            init_qs.add(AutomatonState.Q1_INTERCEPTED)
            init_qs.add(AutomatonState.Q2_VERIFIED_POS)
        if q in ivfg.succ:
            init_qs.add(AutomatonState.Q1_INTERCEPTED)

        init_pol = ControlPolarity.BOT
        if cfg.enable_contract_polarity_mask and node.polarity in (
            ContractPolarity.DOCUMENTED_FAIL_OPEN,
            ContractPolarity.CLIENT_DELEGATED,
        ):
            init_pol = ControlPolarity.DOC_OPEN

        seed_st = ProductDutyState(
            q_states=frozenset(init_qs),
            polarity=init_pol,
            key_dims=ALL_KEY_DIMS,
            linearity=LinearityState.UNREAD,
        )
        joined_seed = ivfg.states[q].join(seed_st)
        if joined_seed != ivfg.states[q]:
            ivfg.states[q] = joined_seed
            worklist.append(q)
            in_wl.add(q)

    # Step 2 of BIPAD: Monotonic Worklist Fixed-Point Iteration (bounded by exact lattice height H = 16)
    max_steps = max(200, len(ivfg.demand_cone) * 17)
    steps = 0
    sink_nodes = set(grounding.direct_sensitive_sinks) | set(adg.effect_sinks)
    while worklist and steps < max_steps:
        steps += 1
        u = worklist.popleft()
        in_wl.discard(u)
        st_u = ivfg.states[u]

        for edge in ivfg.succ.get(u, ()):
            v = edge.dst
            if v not in ivfg.demand_cone or v not in ivfg.states:
                continue
            if not cfg.enable_interproc_split_join and edge.edge_type == "call" and u != v:
                continue

            next_qs = set(st_u.q_states)
            v_node = adg.nodes.get(v)
            is_sink_v = v in sink_nodes
            if edge.polarity_sign == ControlPolarity.STRICT_ALLOW and edge.edge_type == "call":
                if AutomatonState.Q0_DECLARED in next_qs:
                    next_qs.discard(AutomatonState.Q0_DECLARED)
                    next_qs.add(AutomatonState.Q1_INTERCEPTED)
                    next_qs.add(AutomatonState.Q2_VERIFIED_POS)
            if v_node and NodeRole.GUARD_CHECK in v_node.roles:
                next_qs.discard(AutomatonState.Q0_DECLARED)
                next_qs.add(AutomatonState.Q1_INTERCEPTED)
                next_qs.add(AutomatonState.Q2_VERIFIED_POS)
            if edge.edge_type == "store_bridge":
                if AutomatonState.Q2_VERIFIED_POS in next_qs:
                    next_qs.add(AutomatonState.Q3_REDEEMED)

            next_pol = ControlPolarity(max(int(st_u.polarity), int(edge.polarity_sign)))
            next_dims = st_u.key_dims & edge.channel_key_dims
            next_lin = LinearityState(max(int(st_u.linearity), int(edge.channel_linearity)))

            # Automaton error transition into Q_ERR on polarity inversion, missing key binding,
            # non-affine replay, or unverified Q0_DECLARED reaching a sensitive sink.
            # Strict 5-state temporal ordering: Q2_VERIFIED_POS redeems into Q3_REDEEMED across
            # sound outgoing edges, and Q4_COMMITTED is entered strictly at sensitive/effect sinks
            # ONLY when Q3_REDEEMED is already present in the incoming predecessor state `st_u`!
            if (
                next_pol >= ControlPolarity.AMBIG_TRUTHY
                or len(next_dims) < len(ALL_KEY_DIMS)
                or next_lin == LinearityState.REPLAYABLE_PEEK
                or (is_sink_v and AutomatonState.Q0_DECLARED in next_qs)
            ):
                next_qs.add(AutomatonState.Q_ERR)
            elif is_sink_v and AutomatonState.Q3_REDEEMED in st_u.q_states:
                next_qs.add(AutomatonState.Q4_COMMITTED)
            elif AutomatonState.Q2_VERIFIED_POS in next_qs:
                next_qs.add(AutomatonState.Q3_REDEEMED)

            transferred = ProductDutyState(
                q_states=frozenset(next_qs),
                polarity=next_pol,
                key_dims=next_dims,
                linearity=next_lin,
            )
            old_v = ivfg.states[v]
            joined = old_v.join(transferred)
            if joined != old_v:
                ivfg.states[v] = joined
                if v not in in_wl:
                    worklist.append(v)
                    in_wl.add(v)

    ivfg.worklist_iterations = steps

    # Step 3 of BIPAD: Inter-procedural Twin / Sibling Split-State Differential Oracle (D2)
    extra_hyps: list[DutyDiscrepancyHypothesis] = []
    if cfg.enable_interproc_split_join:
        extra_hyps.extend(_detect_twin_and_sibling_split_bypasses(adg, ivfg))

    return ivfg, extra_hyps


def _detect_twin_and_sibling_split_bypasses(
    adg: ApprovalDutyGraph,
    ivfg: ImplicitVerdictFlowGraph,
) -> list[DutyDiscrepancyHypothesis]:
    """Detect D2 Split-State violations where one entry/sibling enforces a policy/decorator
    gate while its streaming/batch/sibling twin reaches the same sink/domain unguarded.
    """
    idx = adg.index
    hyps: list[DutyDiscrepancyHypothesis] = []

    # 1. Sync vs. Stream / Async Twin Entry Split (`run` vs `run_stream`, `execute` vs `execute_stream`)
    by_scope: dict[str, dict[str, str]] = {}
    for qual, f in idx.functions.items():
        if qual not in ivfg.demand_cone:
            continue
        scope = f.class_name or f.module
        by_scope.setdefault(scope, {})[f.name] = qual

    policy_call_re = re.compile(
        r"(_?check_\w*policy|_?verify_\w*policy|check_permission\w*|enforce_\w*policy|"
        r"require_approval|validate_\w*permission|subworkflow_policy_checker)",
        re.I,
    )

    for scope, methods in by_scope.items():
        for base_name, stream_name in (
            ("run", "run_stream"),
            ("run_async", "run_stream"),
            ("execute", "execute_stream"),
            ("invoke", "astream"),
        ):
            if base_name in methods and stream_name in methods:
                q_base = methods[base_name]
                q_stream = methods[stream_name]
                f_base = idx.functions[q_base]
                f_stream = idx.functions[q_stream]
                base_guards = [
                    c.method for c in f_base.calls if policy_call_re.search(c.method)
                ]
                stream_guards = [
                    c.method for c in f_stream.calls if policy_call_re.search(c.method)
                ]
                shared_callees = {c.method for c in f_base.calls} & {
                    c.method for c in f_stream.calls
                }
                exec_shared = [
                    m for m in shared_callees if re.search(r"(execute|run|dispatch|invoke)", m, re.I)
                ]
                if base_guards and not stream_guards and exec_shared:
                    rk = f"twin_entry_policy_drop::{q_stream}"
                    hyps.append(
                        DutyDiscrepancyHypothesis(
                            ddh_id=_make_ddh_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, rk),
                            repo=idx.repo_name,
                            seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                            title=(
                                f"Streaming twin `{stream_name}()` bypasses `{base_guards[0]}()` "
                                f"enforced by `{base_name}()` before `{exec_shared[0]}()`"
                            ),
                            confidence=0.94,
                            polarity=ContractPolarity.MANDATORY,
                            root_cause_key=rk,
                            carrier_symbol=base_guards[0],
                            entry_symbol=q_stream,
                            guard_symbol=f"{q_base}:{base_guards[0]}",
                            sink_symbol=exec_shared[0],
                            witness_path=[q_stream, exec_shared[0]],
                            span=SourceSpan(f_stream.rel_file, f_stream.line),
                            rationale=(
                                f"IVFG Split-State Join: `{q_base}` transitions through `{base_guards[0]}` "
                                f"(Q2_VERIFIED_POS) before `{exec_shared[0]}`, whereas `{q_stream}` invokes "
                                f"`{exec_shared[0]}` directly in state Q0_DECLARED."
                            ),
                            evidence={
                                "guarded_twin": q_base,
                                "unguarded_twin": q_stream,
                                "missing_policy_gate": base_guards[0],
                                "shared_sink": exec_shared[0],
                            },
                        )
                    )

    # 2. Sibling Mutation Tools Decorator Split (`@require_approval` on package write tools, omitted on sibling rewrite/write tool)
    pkg_decorated_mutators: dict[str, list[str]] = {}
    pkg_undecorated_mutators: dict[str, list[str]] = {}
    mutator_fn_re = re.compile(r"(?:^|_)(write|rewrite|edit|delete|remove|patch|modify)(?:_|$)", re.I)
    approval_deco_re = re.compile(r"(require_approval|requires_approval|confirm|human_approval)", re.I)

    for qual, f in idx.functions.items():
        if qual not in ivfg.demand_cone or not f.is_public or f.class_name:
            continue
        if not mutator_fn_re.search(f.name):
            continue
        pkg_dir = "/".join(f.rel_file.split("/")[:-1])
        if not pkg_dir:
            continue
        has_app_deco = any(approval_deco_re.search(d) for d in f.decorators)
        if has_app_deco:
            pkg_decorated_mutators.setdefault(pkg_dir, []).append(qual)
        else:
            # Verify function actually performs a write/subprocess mutation sink
            performs_mutation = any(
                c.method in ("run", "Popen", "write_text", "write_bytes", "open", "unlink", "rmtree", "replace")
                for c in f.calls
            )
            if performs_mutation and not f.verdict_attrs_checked:
                pkg_undecorated_mutators.setdefault(pkg_dir, []).append(qual)

    for pkg_dir, dec_list in pkg_decorated_mutators.items():
        if len(dec_list) >= 2 and pkg_dir in pkg_undecorated_mutators:
            for u_qual in pkg_undecorated_mutators[pkg_dir]:
                f_u = idx.functions[u_qual]
                rk = f"sibling_decorator_split::{u_qual}"
                hyps.append(
                    DutyDiscrepancyHypothesis(
                        ddh_id=_make_ddh_id(idx.repo_name, DutySeam.D2_ROUTE_DOMINATOR_BYPASS, rk),
                        repo=idx.repo_name,
                        seam=DutySeam.D2_ROUTE_DOMINATOR_BYPASS,
                        title=(
                            f"Mutating tool `{f_u.name}` omits `@require_approval` enforced across "
                            f"{len(dec_list)} sibling tools in `{pkg_dir}`"
                        ),
                        confidence=0.92,
                        polarity=ContractPolarity.MANDATORY,
                        root_cause_key=rk,
                        carrier_symbol="@require_approval",
                        entry_symbol=u_qual,
                        guard_symbol=dec_list[0],
                        sink_symbol=u_qual,
                        witness_path=[u_qual],
                        span=SourceSpan(f_u.rel_file, f_u.line),
                        rationale=(
                            f"`{len(dec_list)}` sibling mutation tools in `{pkg_dir}` (e.g., `{dec_list[0]}`) "
                            f"declare `@require_approval`, but `{u_qual}` executes file/process mutations in state Q0_DECLARED."
                        ),
                        evidence={
                            "decorated_siblings": dec_list[:4],
                            "unguarded_mutator": u_qual,
                        },
                    )
                )

    return hyps
