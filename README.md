# AgentDuty: Implicit Verdict-Flow Auditing for AI Agent Frameworks & MCP Servers

`AgentDuty` is a polyglot (Python & TypeScript/JavaScript) static analyzer and optional two-stage neuro-symbolic verifier for auditing **human-in-the-loop (HITL) approval, confirmation, and permission duties** in AI Agent SDKs and Model Context Protocol (MCP) servers.

Unlike data-plane prompt-injection taint analyzers (e.g., `TaintP2X`), which track explicit untrusted string flows from external inputs to `eval`/`exec`/`sql` sinks, `AgentDuty` solves the dual **Implicit Verdict-Soundness Problem**: verifying whether declared approval duties soundly dominate privileged effect sinks across **signed control-dependence branches** ($v \leadsto_{\text{cd}}^{\pm/\text{exc}} s$), **polymorphic/container/streaming dispatch routes**, and **cross-turn state-store channels** ($M[k_w] \leadsto_{\text{store}} M[k_r] \leadsto_{\text{cd}} s$).

---

## Core Methodology (`IVFG` + `BIPAD`)

1. **Implicit Verdict-Flow Graph (`IVFG`)**: Unifies inter-procedural/polymorphic/container call edges (`E_call`), signed intra/inter-procedural control-dependence edges (`E_cd`: `STRICT_ALLOW`, `DOC_OPEN`, `AMBIG_TRUTHY`, `FAIL_OPEN_EXC`), and latent cross-turn state-store bridges (`E_chan`) linking suspend-time writers `M[k_w]` to resume-time readers `M[k_r]`.
2. **Parameterized Affine Approval Automaton ($\mathcal{A}_{\text{duty}}$)**: Enforces a 5-state capability lifecycle (`Q0_DECLARED -> Q1_INTERCEPTED -> Q2_VERIFIED_POS -> Q3_REDEEMED -> Q4_COMMITTED`) whose illegal sink transitions partition host-level approval bugs into four mutually exclusive seams:
   - **`D1` (Duty Stripping / Unwired Gate)**
   - **`D2` (Route / Container / Twin Dominator Bypass)**
   - **`D3` (Signed Implicit Control-Dependence Polarity Inversion)**
   - **`D4` (Scope / Lineage / Principal Misbinding & Non-Affine Replay)**
3. **`BIPAD` Worklist Solver**: Performs backward sink-demand cone pruning (`69.4%` mean node reduction) followed by monotonic forward abstract interpretation over the finite product lattice $\mathcal{L} = \mathcal{P}(Q) \times \mathcal{L}_{\text{pol}} \times \mathcal{L}_{\text{key}} \times \mathcal{L}_{\text{lin}}$ (exact height $H = 16$), plus optional Stage-2 LLM semantic verification over compact (~1.5K-token) cross-procedural witness slices.

---

## Quick Start

Requires Python `>= 3.10` (zero mandatory third-party runtime dependencies for static analysis).

```bash
# Run unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Audit a Python or TypeScript agent/MCP repository (with cross-procedural witness slices)
PYTHONPATH=src python3 -m agentduty.cli analyze /path/to/repo --with-slices --out report.json

# Validate AgentDuty-Bench v3.0 manifest invariants (170 pinned snapshots across 85 >=500-star repos)
python3 benchmark/validate_manifest.py

# Materialize all 170 pinned Git snapshots from upstream GitHub commits and verify blob SHA-1s
python3 benchmark/reproduce_snapshots.py

# Reproduce full 170-snapshot head-to-head static evaluation + 6-row BIPAD ablation study
PYTHONPATH=src python3 -m agentduty.cli bench --out results/agentduty_bench_v3_static.json

# Run multi-paradigm blind LLM & two-stage Neuro-Symbolic evaluation (150 control-plane snapshots)
PYTHONPATH=src python3 -m agentduty.cli llm-bench --arms all --out results/agentduty_bench_v3_llm_comparison.json

# Reproduce RQ4 stage-level latency, memory scaling & LOFO framework-onboarding benchmark
PYTHONPATH=src python3 -m agentduty.cli efficiency-bench --out results/rq4_efficiency_and_onboarding.json
```

### Adding Cross-Family LLM Baselines Without Re-Running Completed Arms

`llm-bench` checkpoints every completed `(arm, case_id)` record and supports plug-and-play OpenAI-compatible or Anthropic-compatible models via `--extra-arm`:

```bash
EXTERNAL_LLM_BASE_URL="https://api.deepseek.com/v1" \
EXTERNAL_LLM_API_KEY="$DEEPSEEK_API_KEY" \
PYTHONPATH=src python3 -m agentduty.cli llm-bench \
  --arms BIPAD_Static \
  --extra-arm "BIPAD_NS_DeepSeekV3:neuro_symbolic:openai:deepseek-chat:0.27:1.10" \
  --extra-arm "Direct_DeepSeekV3:direct_llm:openai:deepseek-chat:0.27:1.10" \
  --out results/agentduty_bench_v3_cross_family.json
```

---

## Repository Layout

- [`src/agentduty/adg/`](src/agentduty/adg/) — Polyglot AST/TS indexers, `IVFG` builder, `BIPAD` product-lattice solver, 5-pillar ablation presets, `D1`–`D4` analyzer, and cross-procedural witness slicer.
- [`src/agentduty/baselines/`](src/agentduty/baselines/) — Head-to-head static baselines (`TaintP2X` faithful adaptation + gate-sanitizer oracle, and `StaticRules-10` syntactic linter).
- [`src/agentduty/eval/`](src/agentduty/eval/) — `AgentDuty-Bench v3.0` static runner, blind multi-paradigm LLM & neuro-symbolic runner (`llm_benchmark.py`), non-circular ecosystem corpus curator, and exact statistical primitives (Wilson 95% CI, exact McNemar, Holm–Bonferroni).
- [`benchmark/`](benchmark/) — `AgentDuty-Bench v3.0` ground-truth [`manifest.json`](benchmark/manifest.json), [`validate_manifest.py`](benchmark/validate_manifest.py), and [`reproduce_snapshots.py`](benchmark/reproduce_snapshots.py).
- [`docs/`](docs/) — [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`CORPUS_CURATION.md`](docs/CORPUS_CURATION.md).
- [`results/`](results/) — Reproducible JSON evaluation outputs.
