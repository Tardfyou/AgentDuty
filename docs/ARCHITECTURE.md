# AgentDuty Architecture (`IVFG` + `BIPAD`)

`AgentDuty` formulates and solves the **Implicit Verdict-Soundness Problem** across Python and TypeScript/JavaScript AI Agent SDKs and Model Context Protocol (MCP) servers: verifying whether declared human-in-the-loop (HITL) approval, confirmation, and permission duties remain sound across signed control-dependence branches, polymorphic/container dispatch routes, and cross-turn state stores.

## 1. Parameterized Affine Approval Automaton ($\mathcal{A}_{\text{duty}}$) & `D1`–`D4` Seams

Every sensitive effect sink $s$ governed by a declared approval duty must traverse the five-state affine capability lifecycle:

`Q0_DECLARED -> Q1_INTERCEPTED -> Q2_VERIFIED_POS -> Q3_REDEEMED -> Q4_COMMITTED`

Illegal transitions into `Q_ERR` partition host-level approval failures exhaustively into four structural seams:

1. **`D1` — Duty Stripping / Unwired Gate (`Q0_DECLARED -> Q_ERR`)**:
   - An approval carrier, manifest policy, or `onToolCall` hook is declared yet stripped during wrapping, invoked *after* tool execution, left unwired, or delegated to an agent-supplied boolean parameter (`user_confirmation=True`).
2. **`D2` — Route / Dominator Bypass (`Q0_DECLARED | Q2_VERIFIED_POS` split-join)**:
   - Primary execution enforces a guard dominator, whereas an alternate entry point, composite container (`Parallel`/`Steps`/`Loop`), streaming/async twin (`run_stream` vs. `run`), sibling mutating tool, or subagent delegation path reaches the sink without traversing a guard dominator.
3. **`D3` — Signed Implicit Control-Dependence Polarity Inversion (`Q1_INTERCEPTED -> Q_ERR`)**:
   - Control flow traverses the guard, yet an exception/timeout handler, truthy/falsy callback chain, or unanchored/first-token shell command check flips a deny/error/compound input into `ALLOW`.
   - *Contract-Polarity Masking*: Explicitly documented fail-open telemetry/extension hooks (`DOCUMENTED_FAIL_OPEN`) and stateless client-delegated MCP handlers (`CLIENT_DELEGATED`) are recognized and suppressed.
4. **`D4` — Latent Store Scope/Lineage Misbinding & Replay (`Q2_VERIFIED_POS -> Q_ERR`)**:
   - Cross-turn approval stores or HTTP/WebSocket resume endpoints omit caller/session ownership checks (`KeyDim` subtyping failure over `{PRIN, SESS, TOOL, ARGS}`), cache `"always"` grants by tool name alone, or read one-shot confirmation tokens via `.get()` without single-use `.pop()`/`del` affine consumption (`LinearityState.REPLAYABLE_PEEK`).

## 2. `IVFG` + `BIPAD` Pipeline (`src/agentduty/adg/`)

| Module | Responsibility |
|---|---|
| `ivfg_bipad.py` | `ImplicitVerdictFlowGraph` (`E_call`, `E_cd`, `E_chan`), 4-component finite product lattice (`ProductDutyState`, exact height $H = 16 = 6 + 4 + 4 + 2$), `BIPAD` bi-directional worklist solver, and 5-pillar ablation switches (`BIPADConfig`). |
| `ast_indexer.py` | Python AST extraction of duty carriers, guard nodes, effect sinks, exception/regex/command polarity records, and 3-phase state-store typestate (`store_writes` / `store_reads` / `store_consumes`). |
| `ts_indexer.py` | TypeScript/JavaScript structural indexer (`class`/`interface`/`implements`, Express/Fastify/Next/WebSocket routes, MCP manifests, subagent permission policies, and shell auto-approval parsers). |
| `graph_builder.py` | Inter-procedural graph construction, polymorphic/container dispatch lifting, dominator-tree computation, and contract-polarity inference. |
| `dataflow.py` | Agentic grounding profiler and deep inter-procedural state-flow reachability detectors. |
| `discrepancy_analyzer.py` | Unified `D1`–`D4` discrepancy hypothesis (`DDH`) emission coupled with `BIPAD` product-lattice states and contract-polarity masking. |
| `evidence_slicer.py` | Compact cross-procedural witness subgraph slicer (`guard` + `entry` + `sink` + 3-phase store windows) for human auditing and Stage-2 neuro-symbolic verification. |
