"""Cross-Procedural ADG Witness-Subgraph Slicer (`evidence_slicer.py`).

Given a repository root, a Stage-1 `DutyDiscrepancyHypothesis` (DDH), and the
`CodebaseIndex` (`idx`), slices the minimal **Cross-Procedural Witness Subgraph**:
  1. Primary Suspect Node (`span.file:span.line` function body);
  2. Reference Guard / Entry / Sink Nodes (`guard_symbol`, `entry_symbol`, `sink_symbol`
     from `witness_path` when located in distinct functions or files — e.g., slicing
     `Workflow` gate alongside `Parallel.execute` for `D2`);
  3. 3-Phase Approval State Trio (`Write`, `Read`, and `Consume` sites across files
     for `D4` state-lifecycle & binding discrepancies);
  4. Enclosing Router / Middleware / Auth-Alias Header for HTTP approval endpoints.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ast_indexer import CodebaseIndex

AUTH_CTX_LINE_RE = re.compile(
    r"(APIRouter|include_router|add_middleware|before_request|app\.use|Depends\(|Security\(|"
    r"Annotated\[|get_current_user|require_auth|install_\w*auth|JWT|Bearer|allowExternalAccess)",
    re.I,
)


def _read_lines_window(fpath: Path, start_line: int, end_line: int | None = None, highlight_line: int = 0, label: str = "") -> str:
    if not fpath.is_file():
        return ""
    try:
        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    s = max(1, start_line)
    e = min(len(lines), end_line if end_line and end_line >= s else s + 34)
    if e - s > 48:
        e = s + 48
    hdr = f"--- {label or fpath.name} ({fpath.name}:L{s}-L{e}) ---"
    out = [hdr]
    for i in range(s, e + 1):
        marker = ">>" if i == highlight_line else "  "
        out.append(f"{marker} {i:5d}: {lines[i - 1]}")
    return "\n".join(out)


def _extract_auth_header_lines(fpath: Path, max_lines: int = 16) -> str:
    if not fpath.is_file():
        return ""
    try:
        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    hits: list[str] = []
    for i, ln in enumerate(lines[:350], start=1):
        if AUTH_CTX_LINE_RE.search(ln):
            hits.append(f"   {i:5d}: {ln[:160]}")
            if len(hits) >= max_lines:
                break
    if not hits:
        return ""
    return f"--- Auth/Router Context ({fpath.name}) ---\n" + "\n".join(hits)


def extract_evidence_slice(
    repo_root: str,
    ddh: dict[str, Any],
    idx: "CodebaseIndex | None" = None,
    max_chars: int = 6500,
) -> dict[str, Any]:
    """Extract a multi-function, cross-file ADG Witness-Subgraph Slice."""
    root = Path(repo_root)
    span = ddh.get("span") or {}
    if isinstance(span, str):
        parts = span.rsplit(":", 1)
        rel_file = parts[0]
        line = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 1
    else:
        rel_file = span.get("file", "")
        line = int(span.get("line", 1) or 1)

    sections: list[str] = []
    seen_spans: set[tuple[str, int]] = set()
    files_touched: set[str] = set()

    target_path = root / rel_file if rel_file else Path("")
    if rel_file:
        auth_hdr = _extract_auth_header_lines(target_path)
        if auth_hdr:
            sections.append(auth_hdr)
        prim = _read_lines_window(
            target_path,
            max(1, line - 14),
            line + 24,
            highlight_line=line,
            label=f"Primary Suspect [{rel_file}:{line}]",
        )
        if prim:
            sections.append(prim)
            seen_spans.add((rel_file, line // 20))
            files_touched.add(rel_file)

    # Cross-procedural witness nodes from ADG (`entry_symbol`, `guard_symbol`, `sink_symbol`, `witness_path`)
    if idx is not None:
        witness_syms: list[tuple[str, str]] = []
        for role_lbl, key in (
            ("Reference Guard", "guard_symbol"),
            ("Entry / Caller", "entry_symbol"),
            ("Target Sink", "sink_symbol"),
        ):
            sym = str(ddh.get(key) or "")
            if sym and sym != "NONE" and sym in idx.functions:
                witness_syms.append((role_lbl, sym))
        for wp in ddh.get("witness_path") or []:
            if isinstance(wp, str) and wp in idx.functions and all(wp != s for _, s in witness_syms):
                witness_syms.append(("Witness Step", wp))

        for role_lbl, sym in witness_syms[:4]:
            f_rec = idx.functions[sym]
            bucket = (f_rec.rel_file, f_rec.line // 20)
            if bucket in seen_spans:
                continue
            seen_spans.add(bucket)
            files_touched.add(f_rec.rel_file)
            snip = _read_lines_window(
                root / f_rec.rel_file,
                f_rec.line,
                f_rec.end_line,
                highlight_line=f_rec.line,
                label=f"{role_lbl}: {sym}",
            )
            if snip:
                sections.append(snip)

        # For 3-phase State-Store hypotheses, include both Write and Read/Consume sites across methods/files
        carrier = str(ddh.get("carrier_symbol") or "")
        if carrier in idx.store_writes:
            for op_lbl, site_list in (
                ("State Write", idx.store_writes.get(carrier, [])[:1]),
                ("State Read", idx.store_reads.get(carrier, [])[:1]),
                ("State Consume", idx.store_consumes.get(carrier, [])[:1]),
            ):
                for q_fn, sp in site_list:
                    bucket = (sp.file, sp.line // 20)
                    if bucket in seen_spans:
                        continue
                    seen_spans.add(bucket)
                    files_touched.add(sp.file)
                    snip = _read_lines_window(
                        root / sp.file,
                        max(1, sp.line - 8),
                        sp.line + 16,
                        highlight_line=sp.line,
                        label=f"{op_lbl} ({q_fn})",
                    )
                    if snip:
                        sections.append(snip)

    # Enclosing app/server middleware context for HTTP approval route candidates
    if str(ddh.get("seam", "")).startswith("D4") and "route" in str(ddh.get("title", "")).lower():
        for cand_name in ("main.py", "app.py", "server.py", "index.ts", "server.ts", "app.ts"):
            for p in root.rglob(cand_name):
                if any(s in p.parts for s in (".git", "node_modules", ".venv", "tests", "test")):
                    continue
                rel_p = str(p.relative_to(root))
                if rel_p in files_touched:
                    continue
                hdr = _extract_auth_header_lines(p, max_lines=8)
                if hdr:
                    sections.append(f"[{rel_p}]\n{hdr}")
                    files_touched.add(rel_p)
                if len(files_touched) >= 4:
                    break
            if len(files_touched) >= 4:
                break

    combined = "\n\n".join(sections)[:max_chars]
    return {
        "ddh_id": ddh.get("ddh_id", ""),
        "seam": ddh.get("seam", ""),
        "title": ddh.get("title", ""),
        "span": f"{rel_file}:{line}",
        "files_in_slice": sorted(files_touched),
        "cross_file": len(files_touched) > 1,
        "evidence_slice": combined,
        "slice_chars": len(combined),
    }
