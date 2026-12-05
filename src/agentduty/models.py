"""Core typed schemas and data structures for AgentDuty."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ContractPolarity(str, Enum):
    """Contractual obligation polarity recovered from declarations and docstrings."""

    MANDATORY = "MANDATORY"
    OPT_IN = "OPT_IN"
    DOCUMENTED_FAIL_OPEN = "DOCUMENTED_FAIL_OPEN"
    CLIENT_DELEGATED = "CLIENT_DELEGATED"
    STICKY_GRANT = "STICKY_GRANT"
    UNKNOWN = "UNKNOWN"


class DutySeam(str, Enum):
    """Four structural seams of an Approval Duty Contract."""

    D1_DUTY_STRIPPING = "D1_DUTY_STRIPPING"
    D2_ROUTE_DOMINATOR_BYPASS = "D2_ROUTE_DOMINATOR_BYPASS"
    D3_VERDICT_POLARITY_INVERSION = "D3_VERDICT_POLARITY_INVERSION"
    D4_SCOPE_LINEAGE_MISBINDING = "D4_SCOPE_LINEAGE_MISBINDING"


class NodeRole(str, Enum):
    """Role of a callable or endpoint in the Approval Duty Graph."""

    PUBLIC_ENTRY = "PUBLIC_ENTRY"
    CONTAINER_DISPATCH = "CONTAINER_DISPATCH"
    GUARD_CHECK = "GUARD_CHECK"
    STATE_STORE = "STATE_STORE"
    EFFECT_SINK = "EFFECT_SINK"
    INTERNAL_HELPER = "INTERNAL_HELPER"


@dataclass(frozen=True)
class SourceSpan:
    file: str
    line: int
    end_line: int = 0

    def short(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class DutyCarrier:
    """An attribute, parameter, decorator, or route policy declaring an approval duty."""

    name: str
    qualified_owner: str
    kind: str  # field | init_param | decorator | docstring_claim | route_guard
    default_repr: str
    polarity: ContractPolarity
    span: SourceSpan
    docstring_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BindingKeySlice:
    """Extracted key dimensions used when storing or redeeming an approval verdict."""

    owner_qualname: str
    store_expr: str
    key_tokens: list[str]
    has_call_id: bool
    has_tool_identity: bool
    has_args_digest: bool
    has_run_lineage: bool
    has_principal_auth: bool
    has_expiry_or_consume: bool
    span: SourceSpan
    is_non_sink_ephemeral: bool = False

    @property
    def missing_dimensions(self) -> list[str]:
        missing: list[str] = []
        if not self.has_call_id:
            missing.append("call_id")
        if not self.has_args_digest:
            missing.append("args_digest")
        if not self.has_run_lineage:
            missing.append("run_lineage")
        if not self.has_principal_auth:
            missing.append("principal_auth")
        if not self.has_expiry_or_consume:
            missing.append("single_use_or_ttl")
        return missing


@dataclass
class GraphNode:
    qualname: str
    module: str
    class_name: str | None
    func_name: str
    roles: set[NodeRole] = field(default_factory=set)
    is_public: bool = True
    is_async: bool = False
    is_http_route: bool = False
    route_has_auth: bool = False
    polarity: ContractPolarity = ContractPolarity.UNKNOWN
    carriers_read: set[str] = field(default_factory=set)
    carriers_written: set[str] = field(default_factory=set)
    verdict_checks: list[str] = field(default_factory=list)
    span: SourceSpan = field(default_factory=lambda: SourceSpan("", 0))
    docstring: str = ""


@dataclass(frozen=True)
class GraphEdge:
    src: str
    dst: str
    kind: str  # direct_call | self_call | super_call | container_child | polymorphic_base
    guarded_at_callsite: bool = False


@dataclass
class DutyDiscrepancyHypothesis:
    """A static discrepancy hypothesis (DDH) emitted by ADG analysis."""

    ddh_id: str
    repo: str
    seam: DutySeam
    title: str
    confidence: float
    polarity: ContractPolarity
    root_cause_key: str
    carrier_symbol: str
    entry_symbol: str
    guard_symbol: str
    sink_symbol: str
    witness_path: list[str]
    span: SourceSpan
    rationale: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["seam"] = self.seam.value
        d["polarity"] = self.polarity.value
        return d


@dataclass
class ADGSummary:
    repo: str
    files_scanned: int
    classes_indexed: int
    functions_indexed: int
    carriers_count: int
    public_entries_count: int
    guard_nodes_count: int
    effect_sinks_count: int
    edges_count: int
    has_active_duty: bool
    hypotheses: list[DutyDiscrepancyHypothesis] = field(default_factory=list)
    suppressed_by_polarity: list[dict[str, Any]] = field(default_factory=list)
    py_files_scanned: int = 0
    ts_files_scanned: int = 0
    is_agentic_codebase: bool = False
    bipad_config: str = "BIPAD_FULL"
    ivfg_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "bipad_config": self.bipad_config,
            "files_scanned": self.files_scanned,
            "py_files_scanned": self.py_files_scanned,
            "ts_files_scanned": self.ts_files_scanned,
            "is_agentic_codebase": self.is_agentic_codebase,
            "classes_indexed": self.classes_indexed,
            "functions_indexed": self.functions_indexed,
            "carriers_count": self.carriers_count,
            "public_entries_count": self.public_entries_count,
            "guard_nodes_count": self.guard_nodes_count,
            "effect_sinks_count": self.effect_sinks_count,
            "edges_count": self.edges_count,
            "ivfg_metrics": self.ivfg_metrics,
            "has_active_duty": self.has_active_duty,
            "hypotheses_count": len(self.hypotheses),
            "root_causes_count": len({h.root_cause_key for h in self.hypotheses}),
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "suppressed_by_polarity": self.suppressed_by_polarity,
        }
