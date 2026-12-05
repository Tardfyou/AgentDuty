"""AgentDuty: Static Approval Duty Graph (ADG) Auditing for Agentic Software & MCP Servers.

Core packages:
  1. `agentduty.adg`: Polyglot (Python + TypeScript/JavaScript) Approval Duty Graph (ADG)
     recovery, contract-polarity suppression, 3-phase typestate analysis, cross-procedural
     witness slicing, and D1-D4 discrepancy analysis.
  2. `agentduty.baselines`: Executable static comparison baselines (`TaintP2X` `.pysa`
     Strict & GateSan analyzers and `StaticRules-10` anti-pattern scanner).
  3. `agentduty.eval`: Real-world pinned repository benchmark runner (`AgentDuty-Bench v3.0`),
     non-circular ecosystem corpus curator, parallel pool scanner, and exact non-parametric
     statistical test suite.
"""

__version__ = "3.0.0"
__all__ = ["__version__"]
