# Non-Circular Ecosystem Corpus Curation Protocol

To ensure zero selection bias and zero detector-output circularity during large-scale ecosystem measurement, `agentduty.eval.corpus_curator` applies a four-stage deterministic funnel based strictly on repository structure, dependency manifests, and protocol imports:

| Stage | Deterministic Rule | Exclusion Code |
|---|---|---|
| **F0: Raw Pool** | Multi-source Python & TypeScript/JavaScript AI Agent and MCP repository snapshots. | — |
| **F1: Parseability** | Exclude empty, binary-only, or non-Py/TS repositories containing zero parseable `.py`/`.ts`/`.tsx`/`.js`/`.mjs`/`.cjs` files. | `E1_NO_PY_TS_SOURCE` |
| **F2: Deduplication** | Deduplicate mirrors and forks by canonical `owner/repo` and SHA-256 structural file-tree fingerprint. | `E2_DUPLICATE_FORK` |
| **F3: Non-Software Filter** | Exclude curated link lists (`awesome-*`), documentation-only repos (`*-docs`), prompt collections (`*-prompts`), and synthetic CTF/benchmark suites. | `E3_NON_SOFTWARE_ARTIFACT` |
| **F4: Ecosystem Grounding** | Require at least one deterministic grounding signal (scanned up to monorepo depth 3): (i) Agent/LLM/MCP SDK dependency in `pyproject.toml`/`requirements*.txt`/`setup.py`/`package.json` or `mcpName` registry field; (ii) non-test source `import`/`require` of an Agent/MCP SDK; or (iii) direct MCP JSON-RPC (`tools/list`, `tools/call`, `FastMCP`, `McpServer`) or Agent permission-hook (`PreToolUse`, `permissionDecision`) implementation. | `E4_NON_AGENT_REPO` |

Run deterministic curation on any local repository pool via:

```bash
PYTHONPATH=src python3 -m agentduty.cli curate-corpus /path/to/pool --out results/corpus_manifest.json
```
