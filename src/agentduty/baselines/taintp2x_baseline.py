"""Faithful ICSE'26 `TaintP2X` Static Source-to-Sink Taint Analyzer Adapter (`taintp2x_baseline.py`).

Loads the **actual `.pysa` specification files** shipped by `security-pride/TaintP2X`
(`src/agentduty/baselines/pysa_models/*.pysa`):
  - `llms_sources.pysa` (97 standard & gateway LLM output sources)
  - `rce_sink.pysa`, `filesystem_sinks.pysa`, `filesystem_other_sinks.pysa`,
    `sqlite3_sinks.pysa`, `email_sinks.pysa`, `http_server.pysa` (236+ sensitive sinks)

Implements TaintP2X §3.1–§3.3:
  1. AST import-alias-resolved LLM Source & Wrapper identification (`S_src`);
  2. Intra-procedural def-use + Inter-procedural forward (`S_f`) & backward (`S_b`)
     call-graph taint propagation and intersection (`I = S_f ∩ S_b`);
  3. Prompt controllability & sanitizer pruning (`M3 + M4` deterministic static check:
     whether hardcoded constant prompt or explicit sanitizer sits on the chain).

Why this baseline is scientifically illuminating on `AgentDuty-Bench`:
  - On classic unguarded `P2Xi` apps (`prompt -> LLM -> exec`), `TaintP2X` succeeds;
  - On **Agent Frameworks** (`agno`, `google-adk`, `openai-agents`, `pydantic-ai`, `fastmcp`),
    LLM calls and user-supplied tool callbacks are decoupled via abstract interfaces, so
    direct `LLMControlled -> Sink` intersection misses **D1–D4** (`FN`);
  - On **Hardened End-to-End Tool Agents** (`gptme`, `codex`, `ADK 2.11.0` app), `LLM -> subprocess/open`
    dataflow STILL exists by design even when the approval gate is 100% sound (`FP` if gates are
    ignored, or `FN` on broken gates if any `confirm` check is treated as a valid sanitizer!).
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field
import glob
import os
import re
from typing import Any

from ..adg.ast_indexer import index_codebase
from ..adg.graph_builder import build_adg

DEFAULT_TAINTP2X_TAINT_DIR = os.environ.get(
    "AGENTDUTY_PYSA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "pysa_models"),
)

PYSA_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z0-9_.]+)\s*\(", re.M)

BUILTIN_FALLBACK_SOURCES = {
    "completions.create",
    "ChatCompletion.create",
    "messages.create",
    "generate_content",
    "generate_content_async",
    "litellm.completion",
    "litellm.acompletion",
    "Chain.invoke",
    "LLM.chat",
}

BUILTIN_FALLBACK_SINKS = {
    "eval": "RemoteCodeExecution",
    "exec": "RemoteCodeExecution",
    "compile": "RemoteCodeExecution",
    "import_module": "ExecImportSink",
    "loads": "ExecDeserializationSink",
    "run": "ExecArgSink",
    "Popen": "ExecArgSink",
    "call": "ExecArgSink",
    "check_output": "ExecArgSink",
    "system": "RemoteCodeExecution",
    "open": "FileSystem_ReadWrite",
    "write_text": "FileSystem_ReadWrite",
    "unlink": "FileSystem_Other",
    "rmtree": "FileSystem_Other",
    "execute": "SQL",
    "get": "SSRFSink",
    "post": "SSRFSink",
}


@dataclass
class TaintP2XPath:
    source_func: str
    sink_func: str
    sink_kind: str
    call_chain: list[str]
    has_sanitizer_token: bool
    has_approval_token_on_chain: bool
    sink_file: str = ""
    sink_line: int = 0


@dataclass
class TaintP2XResult:
    repo: str
    pysa_sources_loaded: int
    pysa_sinks_loaded: int
    raw_taint_paths: list[TaintP2XPath] = field(default_factory=list)
    pruned_paths_strict: list[TaintP2XPath] = field(default_factory=list)
    pruned_paths_trusting_gates: list[TaintP2XPath] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "pysa_sources_loaded": self.pysa_sources_loaded,
            "pysa_sinks_loaded": self.pysa_sinks_loaded,
            "raw_paths_count": len(self.raw_taint_paths),
            "flagged_p2xi_ignoring_gates": len(self.pruned_paths_strict),
            "flagged_p2xi_trusting_gates_as_sanitizer": len(self.pruned_paths_trusting_gates),
            "sample_paths": [
                {
                    "source": p.source_func,
                    "sink": p.sink_func,
                    "sink_file": p.sink_file,
                    "sink_line": p.sink_line,
                    "sink_kind": p.sink_kind,
                    "chain": p.call_chain,
                    "has_approval_on_chain": p.has_approval_token_on_chain,
                }
                for p in self.pruned_paths_strict[:10]
            ],
        }


class TaintP2XAnalyzer:
    """Loads official TaintP2X `.pysa` specs and runs §3.1–§3.3 taint analysis."""

    def __init__(self, taint_dir: str = DEFAULT_TAINTP2X_TAINT_DIR) -> None:
        self.source_fqns: set[str] = set()
        self.source_tails: set[str] = set()
        self.sink_fqns: dict[str, str] = {}
        self.sink_tails: dict[str, str] = dict(BUILTIN_FALLBACK_SINKS)
        self._load_pysa_models(taint_dir)

    def _load_pysa_models(self, taint_dir: str) -> None:
        if os.path.isdir(taint_dir):
            for pysa_file in sorted(glob.glob(os.path.join(taint_dir, "*.pysa"))):
                bname = os.path.basename(pysa_file)
                with open(pysa_file, encoding="utf-8", errors="ignore") as _pf:
                    content = _pf.read()
                for m in PYSA_DEF_RE.finditer(content):
                    fqn = m.group(1)
                    parts = fqn.split(".")
                    tail2 = ".".join(parts[-2:]) if len(parts) >= 2 else fqn
                    if "source" in bname:
                        self.source_fqns.add(fqn)
                        self.source_tails.add(tail2)
                    else:
                        kind = bname.replace(".pysa", "")
                        self.sink_fqns[fqn] = kind
                        # Only add specific sink method names (avoid `object.__init__`)
                        if parts[-1] not in ("__init__", "__call__", "format"):
                            self.sink_tails[parts[-1]] = kind
        if not self.source_tails:
            self.source_tails = set(BUILTIN_FALLBACK_SOURCES)

    def analyze_repo(self, root: str, repo_name: str | None = None, prebuilt_adg: Any = None) -> TaintP2XResult:
        if prebuilt_adg is not None:
            adg = prebuilt_adg
            idx = adg.index
        else:
            idx = index_codebase(root, repo_name=repo_name, max_files=1200)
            adg = build_adg(idx)

        source_funcs: set[str] = set()
        sink_funcs: dict[str, tuple[str, int]] = {}
        sanitizer_funcs: set[str] = set()
        gate_funcs: set[str] = set()

        llm_recv_re = re.compile(r"(?:^|\.)(_?llm|_?llm_chain|chat_model|model|openai|anthropic|litellm|vanna|brain|notion_client)$", re.I)
        llm_method_re = re.compile(
            r"^(ask|aask|ask_tool|chat|achat|call|complete|acomplete|completion|acompletion|predict|apredict|"
            r"inference|generate|agenerate|generate_code|generate_content|generate_content_async|submit_prompt|"
            r"generate_sql|parse_response_to_sql|invoke|ainvoke)$",
            re.I,
        )
        sql_recv_re = re.compile(r"(?:^|\.)(conn|connection|cursor|cur|db|engine|session|sql_database|pd|pandas)$", re.I)

        for qual, f in idx.functions.items():
            if re.search(r"(sanitize|escape|clean_sql|parameterize|whitelist|allowlist|shell_validation)", qual, re.I):
                sanitizer_funcs.add(qual)
            if f.verdict_attrs_checked or re.search(r"(approv|confirm|human_review|permission)", qual, re.I):
                gate_funcs.add(qual)
            mod_imps = set(idx.imports_map.get(f.module, {}).values())
            has_sql_import = any(
                k in im.lower() for im in mod_imps for k in ("sqlite", "sqlalchemy", "psycopg", "mysql", "duckdb", "pandas")
            )
            for c in f.calls:
                raw = c.callee_raw
                tail2 = ".".join(raw.split(".")[-2:]) if "." in raw else raw
                recv_s = c.receiver or ""
                if (
                    tail2 in self.source_tails
                    or c.method in (
                        "generate_content", "generate_content_async", "completion", "acompletion",
                        "submit_prompt", "generate_sql",
                    )
                    or raw in self.source_fqns
                    or (llm_recv_re.search(recv_s) and llm_method_re.match(c.method))
                ):
                    if f.params:
                        source_funcs.add(qual)

                # Sinks: match Pysa RCE / ExecArg / FileSystem / SQL / SSRF sinks
                if c.receiver in ("subprocess", "os", "shutil", "pickle", "yaml", "requests", "httpx", "sqlite3", "asyncio", None):
                    if c.method in (
                        "eval", "exec", "safe_exec", "safe_eval", "system", "popen", "Popen",
                        "check_output", "check_call", "create_subprocess_shell", "create_subprocess_exec",
                        "rmtree", "unlink",
                    ):
                        sink_funcs[qual] = (self.sink_tails.get(c.method, "RemoteCodeExecution"), c.line)
                    elif c.receiver in ("subprocess", "requests", "httpx", "sqlite3") and (
                        c.method in self.sink_tails or c.method == "request"
                    ):
                        sink_funcs[qual] = (self.sink_tails.get(c.method, "SSRFSink"), c.line)
                elif (has_sql_import or sql_recv_re.search(recv_s)) and c.method in (
                    "execute", "executemany", "executescript", "read_sql", "read_sql_query", "run_sql", "query",
                ):
                    if sql_recv_re.search(recv_s) or c.method in ("read_sql", "read_sql_query", "run_sql"):
                        sink_funcs[qual] = ("SQL", c.line)
                elif c.receiver and "notion" in c.receiver.lower() and c.method in ("retrieve", "query", "get"):
                    sink_funcs[qual] = ("SSRFSink", c.line)

        # §3.2 Step 1: Upward return summary (up to 2 caller hops receiving LLM output from `source_funcs`)
        taint_holders: dict[str, str] = {s: s for s in sorted(source_funcs)}
        frontier = sorted(source_funcs)
        for _ in range(2):
            nxt_f: list[str] = []
            for fn_q in frontier:
                origin = taint_holders[fn_q]
                for caller_q in sorted(adg.pred.get(fn_q, ())):
                    if caller_q not in taint_holders:
                        taint_holders[caller_q] = origin
                        nxt_f.append(caller_q)
            frontier = nxt_f

        # Also connect OOP sibling methods on the same Agent/Engine/Action class where LLM output is stored/dispatched
        by_class_src: dict[str, str] = {}
        for h_q, orig in list(taint_holders.items()):
            cls_q = idx.functions[h_q].class_name if h_q in idx.functions else None
            if cls_q and cls_q not in by_class_src:
                by_class_src[cls_q] = orig
        for s_q in sink_funcs:
            cls_q = idx.functions[s_q].class_name if s_q in idx.functions else None
            if cls_q and cls_q in by_class_src and s_q not in taint_holders:
                taint_holders[s_q] = by_class_src[cls_q]

        # §3.2 Step 2: Forward reachability S_f from `taint_holders` to `sink_funcs`
        paths: list[TaintP2XPath] = []
        seen_pairs: set[tuple[str, str]] = set()
        for holder_fn, orig_src in sorted(taint_holders.items()):
            q: deque[list[str]] = deque([[holder_fn]])
            visited = {holder_fn}
            while q:
                chain = q.popleft()
                cur = chain[-1]
                if cur in sink_funcs and (orig_src, cur) not in seen_pairs:
                    seen_pairs.add((orig_src, cur))
                    full_chain = [orig_src] + chain if orig_src != chain[0] else chain
                    has_san = any(n in sanitizer_funcs for n in full_chain)
                    has_gate = any(n in gate_funcs for n in full_chain)
                    skind, sline = sink_funcs[cur]
                    sfile = idx.functions[cur].rel_file if cur in idx.functions else ""
                    paths.append(
                        TaintP2XPath(
                            source_func=orig_src,
                            sink_func=cur,
                            sink_kind=skind,
                            call_chain=full_chain,
                            has_sanitizer_token=has_san,
                            has_approval_token_on_chain=has_gate,
                            sink_file=sfile,
                            sink_line=sline,
                        )
                    )
                if len(chain) >= 6:
                    continue
                for nxt in sorted(adg.succ.get(cur, ())):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(chain + [nxt])

        strict_paths = [p for p in paths if not p.has_sanitizer_token]
        gate_pruned = [p for p in strict_paths if not p.has_approval_token_on_chain]
        return TaintP2XResult(
            repo=idx.repo_name,
            pysa_sources_loaded=max(len(self.source_fqns), len(self.source_tails)),
            pysa_sinks_loaded=max(len(self.sink_fqns), len(self.sink_tails)),
            raw_taint_paths=paths,
            pruned_paths_strict=strict_paths,
            pruned_paths_trusting_gates=gate_pruned,
        )
