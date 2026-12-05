"""Executable Competing Static Baselines for Head-to-Head Comparison against AgentDuty.

Includes:
  - `TaintP2XAnalyzer`: Loads the official `.pysa` LLM-source & 236-sink specifications from
    ICSE'26 `security-pride/TaintP2X` (`pysa_models/*.pysa`) and runs inter-procedural
    forward-backward taint intersection (`I = S_f ∩ S_b`) + upward return summary / downward
    sink propagation + sanitizer check (`Strict` and `GateSan` variants).
  - `run_static_rules_baseline`: 10-rule Semgrep / `CLAWAUDIT`-style static anti-pattern scanner.
"""

from .static_rules_baseline import run_static_rules_baseline
from .taintp2x_baseline import TaintP2XAnalyzer

__all__ = [
    "TaintP2XAnalyzer",
    "run_static_rules_baseline",
]
