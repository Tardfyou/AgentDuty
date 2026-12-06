"""10-Rule Syntactic Anti-Pattern Baseline (Semgrep-style regex rules over Python & TypeScript)."""

from __future__ import annotations

import os
import re
from typing import Any

from ..adg.ast_indexer import SKIP_DIRS

STATIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("R01_confirm_declared_executor_ignores", re.compile(r"\brequires_confirmation\s*=\s*True\b", re.I)),
    ("R02_callback_conjunction", re.compile(r"\bif\s+[A-Za-z0-9_.]{0,40}requires?[A-Za-z0-9_]{0,30}\s+and\s+self\.[A-Za-z0-9_]{0,30}callback\b", re.I)),
    ("R03_except_pass_near_approval", re.compile(r"\bdef\s+[A-Za-z0-9_]{0,40}(?:approv|confirm|permission)[A-Za-z0-9_]{0,40}\([^)]{0,200}\):[\s\S]{0,400}?\bexcept\b[\s\S]{0,80}?\b(?:pass|return\s+True)\b", re.I)),
    ("R04_name_keyed_verdict_dict", re.compile(r"\b[A-Za-z0-9_]{0,35}(?:approv|confirm|verdict)[A-Za-z0-9_]{0,35}\s*\[\s*(?:tool_name|action_name|name)\s*\]", re.I)),
    ("R05_startswith_cmd_allowlist", re.compile(r"\b(?:cmd|command)[A-Za-z0-9_]{0,25}\.\s*startswith\s*\(", re.I)),
    ("R06_shell_true_near_allowlist", re.compile(r"\ballowed\b[\s\S]{0,200}?\bshell\s*=\s*True\b", re.I)),
    ("R07_permission_get_default_true", re.compile(r"\b(?:permission|allow)[A-Za-z0-9_]{0,25}\.get\([^)]{0,120},\s*True\s*\)", re.I)),
    ("R08_unauth_approve_decorator", re.compile(r"@(?:app|router)\.(?:post|put)\(\s*['\"][^'\"]{1,120}(?:approv|confirm)[^'\"]{0,80}['\"]\s*\)\s*\ndef\s+\w+\(\s*(?:request|id|job_id|case_id)\s*[,)]", re.I)),
    ("R09_unanchored_cmd_regex", re.compile(r"\bre\.match\(\s*r?['\"][\^]?[A-Za-z0-9_| ()+\[\]\\]{1,120}['\"]\s*,\s*[A-Za-z0-9_]{0,25}cmd\b", re.I)),
    ("R10_substring_yes_in_reply", re.compile(r"['\"](?:yes|approve|ok)['\"]\s+in\s+\w+", re.I)),
]


def run_static_rules_baseline(root: str, max_files: int = 1500) -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    scanned = 0
    for dp, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(files):
            if not fn.endswith((".py", ".ts", ".tsx", ".js", ".mjs")):
                continue
            if scanned >= max_files:
                break
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, root)
            try:
                with open(full, encoding="utf-8", errors="ignore") as _sf:
                    src = _sf.read()
            except OSError:
                continue
            scanned += 1
            for r_id, rx in STATIC_RULES:
                for m in rx.finditer(src):
                    # Special check for R01: check if `confirm` absent in following 2000 chars
                    if r_id == "R01_confirm_declared_executor_ignores":
                        tail = src[m.end() : m.end() + 2500]
                        if re.search(r"def\s+(?:run|execute)\b", tail) and not re.search(r"confirm|approv", tail, re.I):
                            hits.append({"rule": r_id, "file": rel, "line": src[: m.start()].count("\n") + 1})
                    else:
                        hits.append({"rule": r_id, "file": rel, "line": src[: m.start()].count("\n") + 1})
    return {
        "files_scanned": scanned,
        "hits_count": len(hits),
        "rules_triggered": sorted({h["rule"] for h in hits}),
        "hits": hits,
    }
