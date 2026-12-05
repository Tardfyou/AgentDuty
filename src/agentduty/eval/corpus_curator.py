"""Deterministic, non-circular corpus curation for AgentDuty (USENIX Security 2027).

Applies a 4-stage Inclusion/Exclusion Funnel independent of any vulnerability
detector output:
  F0: Raw discovered repository pool(s)
  F1: Parseable Py/TS source check (E1) + canonical/fingerprint deduplication (E2)
  F2: Non-software / pure-benchmark / pure-docs exclusion (E3)
  F3: Explicit Agent / LLM / MCP dependency or source-import grounding (E4)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Recognized Python & TypeScript/JS packages in the AI Agent / LLM / MCP ecosystem.
# Kept strictly to concrete SDK/protocol packages (no vague words like "ai" or "auto").
AGENT_MCP_PACKAGES: frozenset[str] = frozenset({
    # MCP protocol & servers
    "mcp",
    "fastmcp",
    "mcp-agent",
    "@modelcontextprotocol/sdk",
    "@modelcontextprotocol/server-everything",
    "mcp-use",
    "arcade-mcp",
    # Agent orchestration frameworks (Python & TS)
    "langchain",
    "langchain-core",
    "langchain-community",
    "langchain-openai",
    "langchain-anthropic",
    "langgraph",
    "@langchain/core",
    "@langchain/langgraph",
    "@langchain/openai",
    "@langchain/anthropic",
    "llama-index",
    "llama-index-core",
    "llamaindex",
    "google-adk",
    "agno",
    "phidata",
    "agentscope",
    "openai-agents",
    "strands-agents",
    "crewai",
    "pyautogen",
    "autogen",
    "autogen-agentchat",
    "autogen-core",
    "pydantic-ai",
    "pydantic-ai-slim",
    "smolagents",
    "claude-code-sdk",
    "claude-agent-sdk",
    "@anthropic-ai/claude-code",
    "@anthropic-ai/claude-agent-sdk",
    "mastra",
    "@mastra/core",
    "voltagent",
    "camel-ai",
    "metagpt",
    "dspy",
    "dspy-ai",
    "haystack-ai",
    "semantic-kernel",
    "swarm",
    "gptme",
    "openhands",
    "aider-chat",
    "composio",
    "composio-core",
    "e2b",
    "e2b-code-interpreter",
    "browser-use",
    "stagehand",
    # Core LLM provider SDKs (used for tool-calling agents)
    "openai",
    "anthropic",
    "@anthropic-ai/sdk",
    "google-genai",
    "google-generativeai",
    "@google/genai",
    "@google/generative-ai",
    "litellm",
    "mistralai",
    "cohere",
    "groq",
    "together",
    "ollama",
    "ai",  # Vercel AI SDK (package.json only — checked carefully in JS/TS)
    "@ai-sdk/openai",
    "@ai-sdk/anthropic",
    "@ai-sdk/google",
    "@openai/agents",
    "bedrock-agentcore",
})

# Source-level Python import prefixes indicating Agent/LLM/MCP software.
PY_IMPORT_RE = re.compile(
    r"(?m)^\s*(?:from|import)\s+("
    r"mcp|fastmcp|mcp_agent|langchain|langgraph|llama_index|"
    r"google\.adk|google\.genai|agno|phi\.agent|agentscope|"
    r"agents(?:\.|\b)|strands|crewai|autogen|autogen_agentchat|"
    r"pydantic_ai|smolagents|claude_code_sdk|claude_agent_sdk|"
    r"openai|anthropic|litellm|dspy|semantic_kernel|camel|"
    r"browser_use|composio|e2b|gptme|openhands|ollama"
    r")(?:\.|\s|$)"
)

# Source-level TS/JS import patterns indicating Agent/LLM/MCP software.
TS_IMPORT_RE = re.compile(
    r"""(?:from\s+['"]|require\(\s*['"])("""
    r"@modelcontextprotocol/|@langchain/|@anthropic-ai/|@openai/|@ai-sdk/|@google/genai|"
    r"@mastra/|openai|anthropic|langchain|langgraph|llamaindex|mastra|fastmcp|mcp-framework"
    r""")"""
)

# Protocol-level MCP JSON-RPC / tool-calling / Agent-Hook implementation markers.
MCP_PROTOCOL_RE = re.compile(
    r"""(?:['"]tools/call['"]|['"]tools/list['"]|McpServer|FastMCP|@mcp\.tool|server\.tool\(|"""
    r"""ListToolsRequestSchema|CallToolRequestSchema|"""
    r"""['"]PreToolUse['"]|['"]permissionDecision['"]|['"]hookEventName['"])"""
)

# Explicit non-software / benchmark / awesome-list repo name patterns.
NON_SOFTWARE_NAME_RE = re.compile(
    r"(?:^|/)(?:awesome[-_]|.*[-_]awesome$|.*[-_]benchmark(?:s)?$|ctf[-_].*|.*[-_]docs$|.*[-_]cheatsheet$|.*[-_]prompts?$)",
    re.IGNORECASE,
)

SKIP_DIRS: frozenset[str] = frozenset({
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
    ".next", ".nuxt", "target", "vendor", ".tox", ".mypy_cache", ".pytest_cache",
})


@dataclass
class RepoCurationRecord:
    repo_id: str
    pool: str
    path: str
    status: str  # "INCLUDED" or exclusion code E1..E4
    reason: str
    py_files: int
    ts_files: int
    md_files: int
    grounding_signals: list[str]
    fingerprint: str


def _canonical_repo_id(rpath: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(rpath), "config", "--get", "remote.origin.url"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if "github.com" in out:
            part = out.split("github.com")[-1].lstrip(":/").removesuffix(".git")
            segs = [s for s in part.split("/") if s]
            if len(segs) >= 2:
                return f"{segs[0]}/{segs[1]}".lower()
    except Exception:
        pass
    name = rpath.name
    if "__" in name:
        return name.replace("__", "/", 1).lower()
    return name.lower()


def _parse_manifest_deps(rpath: Path) -> set[str]:
    found: set[str] = set()
    pkg_files: list[Path] = []
    py_manifests: list[Path] = []

    # Walk up to depth 3 to support monorepos (e.g., packages/*/package.json, apps/*/pyproject.toml)
    root_depth = len(rpath.parts)
    for cur, dirs, files in os.walk(rpath):
        cur_p = Path(cur)
        depth = len(cur_p.parts) - root_depth
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        if depth >= 3:
            dirs[:] = []
        for fn in files:
            if fn == "package.json":
                pkg_files.append(cur_p / fn)
            elif fn in ("pyproject.toml", "setup.py", "setup.cfg") or (
                fn.startswith("requirements") and fn.endswith(".txt")
            ):
                py_manifests.append(cur_p / fn)

    for pj in pkg_files[:40]:
        try:
            data = json.loads(pj.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if isinstance(data, dict) and isinstance(data.get("mcpName"), str) and data["mcpName"].strip():
            found.add("manifest:mcpName")
        for sec in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
            deps = data.get(sec)
            if isinstance(deps, dict):
                for pkg in deps:
                    p = pkg.strip().lower()
                    if p in AGENT_MCP_PACKAGES:
                        found.add(f"pkg:{p}")

    # Avoid matching generic 2-letter "ai" in Python manifests
    py_pkg_set = AGENT_MCP_PACKAGES - {"ai"}
    pkg_token_re = re.compile(r"[A-Za-z0-9_@/-]{2,}")
    for mf in py_manifests[:40]:
        try:
            text = mf.read_text(encoding="utf-8", errors="ignore")[:200_000].lower()
        except Exception:
            continue
        for tok in set(pkg_token_re.findall(text)):
            norm = tok.replace("_", "-")
            if tok in py_pkg_set:
                found.add(f"pkg:{tok}")
            elif norm in py_pkg_set:
                found.add(f"pkg:{norm}")

    return found


def evaluate_repo(rpath: Path, pool: str) -> RepoCurationRecord:
    repo_id = _canonical_repo_id(rpath)
    py_files: list[Path] = []
    ts_files: list[Path] = []
    md_count = 0

    for root, dirs, files in os.walk(rpath):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in files:
            low = fn.lower()
            p = Path(root) / fn
            if low.endswith(".py"):
                py_files.append(p)
            elif low.endswith((".ts", ".tsx", ".js", ".mjs", ".cjs")) and not low.endswith(".d.ts"):
                ts_files.append(p)
            elif low.endswith((".md", ".mdx", ".rst")):
                md_count += 1
        if len(py_files) + len(ts_files) > 2500:
            break

    total_code = len(py_files) + len(ts_files)
    # Build structural fingerprint from top 40 relative code file paths + sizes
    fp_parts: list[str] = []
    for p in sorted(py_files + ts_files, key=lambda x: str(x))[:40]:
        try:
            rel = str(p.relative_to(rpath))
            fp_parts.append(f"{rel}:{p.stat().st_size}")
        except OSError:
            pass
    fingerprint = hashlib.sha256("\n".join(fp_parts).encode("utf-8")).hexdigest()[:16] if fp_parts else ""

    if total_code == 0:
        return RepoCurationRecord(
            repo_id=repo_id, pool=pool, path=str(rpath),
            status="E1_NO_PY_TS_SOURCE",
            reason="Zero parseable Python or TypeScript/JavaScript source files",
            py_files=0, ts_files=0, md_files=md_count,
            grounding_signals=[], fingerprint="",
        )

    # F2: Non-software / benchmark / pure-docs exclusion
    if NON_SOFTWARE_NAME_RE.search(repo_id):
        return RepoCurationRecord(
            repo_id=repo_id, pool=pool, path=str(rpath),
            status="E3_NON_SOFTWARE_ARTIFACT",
            reason=f"Repository name matches benchmark/docs/awesome/CTF exclusion pattern: {repo_id}",
            py_files=len(py_files), ts_files=len(ts_files), md_files=md_count,
            grounding_signals=[], fingerprint=fingerprint,
        )

    non_test_py = [p for p in py_files if "test" not in p.name.lower() and "/tests/" not in str(p).lower()]
    non_test_ts = [p for p in ts_files if ".test." not in p.name.lower() and ".spec." not in p.name.lower()]
    non_test_code = len(non_test_py) + len(non_test_ts)

    # F3: Explicit Agent / LLM / MCP dependency or source-import grounding
    signals: set[str] = _parse_manifest_deps(rpath)

    # Scan up to 120 non-test code files for explicit SDK imports or MCP/Hook protocol markers
    scan_files = (non_test_py[:80] + non_test_ts[:80])[:120]
    for fpath in scan_files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")[:64_000]
        except Exception:
            continue
        if fpath.suffix == ".py":
            for m in PY_IMPORT_RE.finditer(text):
                signals.add(f"py_import:{m.group(1)}")
        else:
            for m in TS_IMPORT_RE.finditer(text):
                signals.add(f"ts_import:{m.group(1)}")
        if MCP_PROTOCOL_RE.search(text):
            signals.add("protocol:mcp_or_hook")
        if len(signals) >= 5:
            break

    # Docs/skill-markdown-only repo with no manifest/protocol grounding
    if non_test_code < 2 and md_count >= 5 and not signals:
        return RepoCurationRecord(
            repo_id=repo_id, pool=pool, path=str(rpath),
            status="E3_NON_SOFTWARE_ARTIFACT",
            reason=f"Documentation/skill-markdown repository ({non_test_code} non-test code files, {md_count} markdown files, no Agent/MCP package)",
            py_files=len(py_files), ts_files=len(ts_files), md_files=md_count,
            grounding_signals=[], fingerprint=fingerprint,
        )

    if not signals:
        return RepoCurationRecord(
            repo_id=repo_id, pool=pool, path=str(rpath),
            status="E4_NON_AGENT_REPO",
            reason="No recognized Agent/LLM/MCP package dependency, SDK import, or MCP protocol implementation",
            py_files=len(py_files), ts_files=len(ts_files), md_files=md_count,
            grounding_signals=[], fingerprint=fingerprint,
        )

    return RepoCurationRecord(
        repo_id=repo_id, pool=pool, path=str(rpath),
        status="INCLUDED",
        reason="Verified Agent/LLM/MCP software repository",
        py_files=len(py_files), ts_files=len(ts_files), md_files=md_count,
        grounding_signals=sorted(signals)[:8],
        fingerprint=fingerprint,
    )


def discover_pool_repos(pool_roots: list[tuple[str, str]]) -> list[tuple[str, Path]]:
    """Discover repositories directly under flat pool directories (O(N), no deep walk)."""
    discovered: list[tuple[str, Path]] = []
    container_subdirs = {"repos", "downloads", "wave1", "wave2", "wave3", "wave4"}
    for pool_name, root_str in pool_roots:
        root_p = Path(root_str)
        if not root_p.exists():
            continue
        for child in sorted(root_p.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name in container_subdirs:
                for sub in sorted(child.iterdir()):
                    if sub.is_dir() and not sub.name.startswith("."):
                        discovered.append((f"{pool_name}/{child.name}", sub))
            else:
                discovered.append((pool_name, child))
    return discovered


def curate_pools(pool_roots: list[tuple[str, str]]) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    raw_repos = discover_pool_repos(pool_roots)
    records: list[RepoCurationRecord] = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(evaluate_repo, rpath, pool) for pool, rpath in raw_repos]
        for fut in as_completed(futs):
            records.append(fut.result())

    # Deterministic sort so deduplication always keeps fresh_repos over older pool if identical
    records.sort(key=lambda r: (0 if r.pool == "fresh_repos" else 1, r.repo_id, r.path))

    seen_ids: set[str] = set()
    seen_fps: set[str] = set()
    final_records: list[RepoCurationRecord] = []

    for rec in records:
        if rec.status == "INCLUDED":
            if rec.repo_id in seen_ids or (rec.fingerprint and rec.fingerprint in seen_fps):
                rec = RepoCurationRecord(
                    repo_id=rec.repo_id, pool=rec.pool, path=rec.path,
                    status="E2_DUPLICATE_FORK",
                    reason=f"Duplicate canonical repo_id or structural fingerprint of already-included repo",
                    py_files=rec.py_files, ts_files=rec.ts_files, md_files=rec.md_files,
                    grounding_signals=rec.grounding_signals, fingerprint=rec.fingerprint,
                )
            else:
                seen_ids.add(rec.repo_id)
                if rec.fingerprint:
                    seen_fps.add(rec.fingerprint)
        final_records.append(rec)

    counts = Counter(r.status for r in final_records)
    included = [asdict(r) for r in final_records if r.status == "INCLUDED"]
    excluded = [asdict(r) for r in final_records if r.status != "INCLUDED"]

    return {
        "raw_discovered": len(final_records),
        "funnel_counts": dict(counts),
        "included_count": len(included),
        "excluded_count": len(excluded),
        "included": included,
        "excluded": excluded,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 -m agentduty.eval.corpus_curator <pool_dir1> [<pool_dir2> ...] [--out out.json]")
        sys.exit(1)
    args_list = [a for a in sys.argv[1:] if a != "--out"]
    out_path = "/tmp/corpus_curation_dryrun.json"
    if "--out" in sys.argv:
        idx_o = sys.argv.index("--out")
        if idx_o + 1 < len(sys.argv):
            out_path = sys.argv[idx_o + 1]
            args_list = sys.argv[1:idx_o]
    res = curate_pools([(f"pool_{i+1}", p) for i, p in enumerate(args_list)])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Raw discovered: {res['raw_discovered']}")
    print("Funnel counts:", json.dumps(res["funnel_counts"], indent=2))
    print(f"Included: {res['included_count']} | Excluded: {res['excluded_count']}")
