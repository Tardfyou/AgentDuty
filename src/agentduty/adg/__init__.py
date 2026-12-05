"""Approval Duty Graph (ADG), Implicit Verdict-Flow Graph (`IVFG`), and `BIPAD` solver."""

from .ast_indexer import CodebaseIndex, index_codebase
from .dataflow import AgenticGroundingProfile, compute_agentic_grounding
from .discrepancy_analyzer import analyze_discrepancies
from .graph_builder import ApprovalDutyGraph, build_adg
from .ivfg_bipad import (
    ABLATION_PRESETS,
    AutomatonState,
    BIPADConfig,
    ControlPolarity,
    ImplicitVerdictFlowGraph,
    KeyDim,
    LinearityState,
    ProductDutyState,
    bipad_solve,
    build_ivfg,
)
from .ts_indexer import index_ts_files_into

__all__ = [
    "CodebaseIndex",
    "index_codebase",
    "index_ts_files_into",
    "AgenticGroundingProfile",
    "compute_agentic_grounding",
    "ApprovalDutyGraph",
    "build_adg",
    "AutomatonState",
    "ControlPolarity",
    "KeyDim",
    "LinearityState",
    "ProductDutyState",
    "BIPADConfig",
    "ABLATION_PRESETS",
    "ImplicitVerdictFlowGraph",
    "build_ivfg",
    "bipad_solve",
    "analyze_discrepancies",
]
