# AgentDuty-Bench v3.0

`AgentDuty-Bench v3.0` is a curated, git-pinned polyglot benchmark of **170 real-world repository snapshots** drawn from **85 unique open-source AI Agent frameworks and Model Context Protocol (MCP) servers** (100% with `>= 500` GitHub stars: min `626`, median `23,791`, max `212,817`).

## Subset Composition (`N = 170`)

| Subset | Snapshots | Python / TS | Purpose |
|---|---:|---:|---|
| **`ADVi`** | `76` | `44` / `32` | Verified host-level approval-duty vulnerabilities (`D1: 16`, `D2: 18`, `D3: 20`, `D4: 22`) pinned to exact pre-fix commits (`CVE/GHSA: 60`, `MAINTAINER_PATCHED: 4`, `REPRODUCED_ISSUE: 12`; max `8` cases per repository). |
| **`TN_PATCHED`** | `32` | `17` / `15` | Exact maintainer-patched commits bidirectionally paired 1-to-1 with `32` `ADVi` cases (`PrimeVul` pairwise `P-C` / `P-V` / `P-B` / `P-N` differential patch evaluation). |
| **`TN_HARDENED`** | `42` | `23` / `19` | Independently audited high-star agent/MCP repositories with sound approval enforcement or stateless `CLIENT_DELEGATED` MCP tools, measuring ecosystem False Positive Rate (`FPR`) and False Discovery Rate (`FDR`). |
| **`P2Xi_DATA`** | `20` | `20` / `0` | Official `TaintP2X` (ICSE'26) prompt-to-code/SQL/command injection snapshots across all 11 upstream repositories, evaluating data-plane vs. control-plane orthogonality. |

## Reproducing & Verifying Snapshots

1. **Validate manifest schema, star floor, bidirectional pairing, and git blob SHA-1s**:
   ```bash
   python3 benchmark/validate_manifest.py
   ```
2. **Fetch and materialize all 170 pinned repository snapshots from GitHub**:
   ```bash
   python3 benchmark/reproduce_snapshots.py --manifest benchmark/manifest.json --dest benchmark/snapshots
   ```
   Each materialized snapshot is checked out cleanly (with `.git` metadata stripped so blind LLM/Agent baselines cannot inspect commit logs or advisory messages) and verified against the exact `target_blob_sha1` recorded in [`manifest.json`](manifest.json).
