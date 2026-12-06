"""Inter-procedural Approval Duty Graph (ADG) builder & Dominator Tree solver.

Constructs a directed inter-procedural graph over indexed callables:
  - Classifies `PUBLIC_ENTRY`, `CONTAINER_DISPATCH`, `GUARD_CHECK`, `STATE_STORE`, `EFFECT_SINK`
  - Resolves `self.m()`, `super().m()`, imported function calls, MRO base/subclass polymorphism,
    and composite container dispatch (`for step in self.steps: step.execute(...)`)
  - Computes classical graph dominators Dom(v) from virtual `__SUPER_ENTRY__` over all
    supported public entry points, plus shortest unguarded witness paths!
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

from ..models import GraphEdge, GraphNode, NodeRole, SourceSpan
from .ast_indexer import (
    GUARD_FUNC_NAME_RE,
    PUBLIC_ENTRY_NAME_RE,
    SINK_FUNC_NAME_RE,
    ClassRecord,
    CodebaseIndex,
    FunctionRecord,
)

SUPER_ENTRY = "__SUPER_ENTRY__"

APPROVAL_ROUTE_PATH_RE = re.compile(
    r"/(approv\w*|confirm\w*|decision\w*|verdict\w*|hitl\w*|review\w*|resume\w*)",
    re.I,
)


@dataclass
class ApprovalDutyGraph:
    index: CodebaseIndex
    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: set[GraphEdge] = field(default_factory=set)
    succ: dict[str, set[str]] = field(default_factory=dict)
    pred: dict[str, set[str]] = field(default_factory=dict)
    subclasses_of: dict[str, set[str]] = field(default_factory=dict)  # base_qual -> set[sub_qual]
    mro_of: dict[str, list[str]] = field(default_factory=dict)
    dominators: dict[str, set[str]] = field(default_factory=dict)

    def add_edge(self, src: str, dst: str, kind: str, guarded: bool = False) -> None:
        if src == dst or src not in self.nodes or dst not in self.nodes:
            return
        self.edges.add(GraphEdge(src=src, dst=dst, kind=kind, guarded_at_callsite=guarded))
        self.succ.setdefault(src, set()).add(dst)
        self.pred.setdefault(dst, set()).add(src)

    @property
    def public_entries(self) -> list[str]:
        return sorted(q for q, n in self.nodes.items() if NodeRole.PUBLIC_ENTRY in n.roles)

    @property
    def guard_nodes(self) -> set[str]:
        return {q for q, n in self.nodes.items() if NodeRole.GUARD_CHECK in n.roles}

    @property
    def effect_sinks(self) -> list[str]:
        return sorted(q for q, n in self.nodes.items() if NodeRole.EFFECT_SINK in n.roles)

    def shortest_unguarded_path(
        self,
        entries: list[str],
        target: str,
        guard_set: set[str],
        avoid_guarded_edges: bool = True,
    ) -> list[str] | None:
        """Find a shortest path from any `e in entries` to `target` avoiding `guard_set`
        and (optionally) edges guarded at their callsite (`if confirmed: call()`).
        """
        edge_guarded_lookup = {
            (e.src, e.dst): e.guarded_at_callsite for e in self.edges
        }
        # If multiple edges exist between src and dst, an unguarded edge makes the transition unguarded
        for e in self.edges:
            if not e.guarded_at_callsite:
                edge_guarded_lookup[(e.src, e.dst)] = False

        queue: deque[list[str]] = deque()
        visited: set[str] = set()
        for e in entries:
            if e in guard_set or e not in self.nodes:
                continue
            if e == target:
                return [e]
            queue.append([e])
            visited.add(e)

        while queue:
            path = queue.popleft()
            u = path[-1]
            for v in sorted(self.succ.get(u, ())):
                if v in visited or v in guard_set:
                    continue
                if avoid_guarded_edges and edge_guarded_lookup.get((u, v), False):
                    continue
                next_path = path + [v]
                if v == target:
                    return next_path
                visited.add(v)
                if len(next_path) <= 10:
                    queue.append(next_path)
        return None


def _resolve_class_ref(raw_base: str, mod_name: str, idx: CodebaseIndex) -> str | None:
    short = raw_base.split("[")[0].split(".")[-1].strip()
    if not short:
        return None
    imp = idx.imports_map.get(mod_name, {}).get(short)
    if imp:
        for cand in idx.classes:
            if cand.endswith(imp) or imp.endswith(cand):
                return cand
    cands = idx.short_class_lookup.get(short, [])
    if len(cands) == 1:
        return cands[0]
    same_pkg = [c for c in cands if c.split(".")[0] == mod_name.split(".")[0]]
    return same_pkg[0] if same_pkg else (cands[0] if cands else None)


def _compute_mros(idx: CodebaseIndex) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    direct_bases: dict[str, list[str]] = {}
    subclasses_of: dict[str, set[str]] = {}
    for c_qual, c_rec in idx.classes.items():
        resolved: list[str] = []
        for b in c_rec.bases:
            rb = _resolve_class_ref(b, c_rec.module, idx)
            if rb and rb != c_qual:
                resolved.append(rb)
                subclasses_of.setdefault(rb, set()).add(c_qual)
        direct_bases[c_qual] = resolved

    mro_of: dict[str, list[str]] = {}
    for c_qual in idx.classes:
        order: list[str] = []
        q = deque([c_qual])
        seen = {c_qual}
        while q:
            cur = q.popleft()
            order.append(cur)
            for b in direct_bases.get(cur, []):
                if b not in seen:
                    seen.add(b)
                    q.append(b)
        mro_of[c_qual] = order
    return mro_of, subclasses_of


def _classify_roles(f: FunctionRecord, cls: ClassRecord | None) -> set[NodeRole]:
    roles: set[NodeRole] = set()
    if f.is_http_route:
        roles.add(NodeRole.PUBLIC_ENTRY)
        if APPROVAL_ROUTE_PATH_RE.search(f.route_path or f.name):
            roles.add(NodeRole.STATE_STORE)

    if f.is_public and PUBLIC_ENTRY_NAME_RE.match(f.name):
        roles.add(NodeRole.PUBLIC_ENTRY)

    if cls and cls.container_fields and SINK_FUNC_NAME_RE.match(f.name):
        roles.add(NodeRole.CONTAINER_DISPATCH)

    if GUARD_FUNC_NAME_RE.search(f.name) or (
        f.verdict_attrs_checked and not SINK_FUNC_NAME_RE.match(f.name)
    ):
        roles.add(NodeRole.GUARD_CHECK)

    if f.binding_slices or re.search(r"^(approve|reject|confirm|record_decision|grant)$", f.name, re.I):
        roles.add(NodeRole.STATE_STORE)

    if SINK_FUNC_NAME_RE.match(f.name):
        roles.add(NodeRole.EFFECT_SINK)

    if not roles:
        roles.add(NodeRole.INTERNAL_HELPER)
    return roles


def _compute_dominators(adg: ApprovalDutyGraph) -> dict[str, set[str]]:
    """Standard iterative dataflow dominator computation rooted at `SUPER_ENTRY`."""
    entries = adg.public_entries
    if not entries:
        return {}

    all_nodes = set(adg.nodes.keys()) | {SUPER_ENTRY}
    pred: dict[str, set[str]] = {n: set(adg.pred.get(n, set())) for n in adg.nodes}
    pred[SUPER_ENTRY] = set()
    for e in entries:
        pred[e].add(SUPER_ENTRY)

    # Restrict to nodes reachable from SUPER_ENTRY
    reachable: set[str] = {SUPER_ENTRY}
    q: deque[str] = deque(entries)
    reachable.update(entries)
    while q:
        u = q.popleft()
        for v in adg.succ.get(u, ()):
            if v not in reachable:
                reachable.add(v)
                q.append(v)

    dom: dict[str, set[str]] = {SUPER_ENTRY: {SUPER_ENTRY}}
    r_list = sorted(reachable - {SUPER_ENTRY})
    if len(r_list) > 350:
        # Restrict dominator fixpoint to backward cone of sinks + guards for linear scalability on huge monorepos
        sinks_and_guards = sorted(set(adg.effect_sinks) | set(adg.guard_nodes))
        cone = set(sinks_and_guards) | set(entries)
        bq: deque[str] = deque(sinks_and_guards)
        while bq:
            cur = bq.popleft()
            for pr in sorted(adg.pred.get(cur, ())):
                if pr in reachable and pr not in cone:
                    cone.add(pr)
                    bq.append(pr)
        reachable = cone | {SUPER_ENTRY}
        r_list = sorted(reachable - {SUPER_ENTRY})
    for n in r_list:
        dom[n] = set(reachable)

    changed = True
    iters = 0
    while changed and iters < 60:
        changed = False
        iters += 1
        for n in r_list:
            ps = [p for p in pred.get(n, ()) if p in reachable]
            if not ps:
                continue
            inter = set(dom[ps[0]])
            for p in ps[1:]:
                inter &= dom[p]
            new_dom = {n} | inter
            if new_dom != dom[n]:
                dom[n] = new_dom
                changed = True
    return dom


def build_adg(idx: CodebaseIndex) -> ApprovalDutyGraph:
    """Build the inter-procedural Approval Duty Graph and solve dominator sets."""
    mro_of, subclasses_of = _compute_mros(idx)
    adg = ApprovalDutyGraph(index=idx, subclasses_of=subclasses_of, mro_of=mro_of)

    for qual, f in idx.functions.items():
        cls = idx.classes.get(f.class_name) if f.class_name else None
        roles = _classify_roles(f, cls)
        adg.nodes[qual] = GraphNode(
            qualname=qual,
            module=f.module,
            class_name=f.class_name,
            func_name=f.name,
            roles=roles,
            is_public=f.is_public,
            is_async=f.is_async,
            is_http_route=f.is_http_route,
            route_has_auth=f.route_has_auth,
            polarity=f.polarity,
            carriers_read=set(f.attrs_read),
            carriers_written=set(f.attrs_written.keys()),
            verdict_checks=sorted(f.verdict_attrs_checked),
            span=SourceSpan(f.rel_file, f.line, f.end_line),
            docstring=f.docstring,
        )

    # Resolve call edges
    for qual, f in idx.functions.items():
        mod_imp = idx.imports_map.get(f.module, {})
        for call in f.calls:
            guarded = call.guarded_in_branch

            # Case 1: self.method(...) -> resolve along MRO of current class
            if call.receiver == "self" and f.class_name:
                for anc in mro_of.get(f.class_name, [f.class_name]):
                    anc_cls = idx.classes.get(anc)
                    if anc_cls and call.method in anc_cls.methods:
                        adg.add_edge(qual, anc_cls.methods[call.method], "self_call", guarded)
                        break
                continue

            # Case 2: super().method(...)
            if call.receiver == "super" and f.class_name:
                for anc in mro_of.get(f.class_name, [])[1:]:
                    anc_cls = idx.classes.get(anc)
                    if anc_cls and call.method in anc_cls.methods:
                        adg.add_edge(qual, anc_cls.methods[call.method], "super_call", guarded)
                        break
                continue

            # Case 3: Container child loop (`for step in self.steps: step.execute(...)`)
            if call.in_container_loop:
                cands = idx.short_func_lookup.get(call.method, [])
                pkg_prefix = f.module.split(".")[0]
                scoped = [c for c in cands if c.startswith(pkg_prefix)] or cands
                for dst in scoped[:12]:
                    adg.add_edge(qual, dst, "container_child", guarded)
                continue

            # Case 4: Imported or module-local function call
            if call.receiver is None:
                imp_target = mod_imp.get(call.method)
                matched = False
                if imp_target:
                    for cand in idx.short_func_lookup.get(call.method, []):
                        if cand.endswith(imp_target) or imp_target.endswith(cand.split(".")[-1]):
                            adg.add_edge(qual, cand, "direct_call", guarded)
                            matched = True
                if not matched:
                    local_cand = f"{f.module}.{call.method}"
                    if local_cand in adg.nodes:
                        adg.add_edge(qual, local_cand, "direct_call", guarded)
                continue

            # Case 5: Receiver is a class name or typed variable (`step.execute()`, `tool.run_async()`)
            recv_tail = call.receiver.split(".")[-1]
            # Exclude DB/SQL/HTTP cursors & sessions (`conn.execute`, `cursor.execute`, `db.execute`)
            if re.match(r"^(conn|connection|cur|cursor|db|session|tx|engine|stmt|query|sql|http|client)$", recv_tail, re.I):
                continue
            if recv_tail in idx.short_class_lookup:
                for c_qual in idx.short_class_lookup[recv_tail]:
                    c_rec = idx.classes[c_qual]
                    if call.method in c_rec.methods:
                        adg.add_edge(qual, c_rec.methods[call.method], "direct_call", guarded)
            elif SINK_FUNC_NAME_RE.match(call.method) or GUARD_FUNC_NAME_RE.search(call.method):
                mod_parts = f.module.split(".")
                pkg_prefix = ".".join(mod_parts[:2]) if mod_parts[0] in ("src", "app", "packages", "apps", "libs") and len(mod_parts) >= 2 else mod_parts[0]
                cands = [
                    c
                    for c in idx.short_func_lookup.get(call.method, [])
                    if c.startswith(pkg_prefix)
                ]
                for dst in cands[:10]:
                    # Also propagate to direct subclasses of abstract/base tools (polymorphic dispatch)
                    adg.add_edge(qual, dst, "polymorphic_base", guarded)
                    dst_cls = idx.functions[dst].class_name
                    if dst_cls:
                        for sub_q in sorted(subclasses_of.get(dst_cls, ())):
                            sub_m = idx.classes[sub_q].methods.get(call.method)
                            if sub_m:
                                adg.add_edge(qual, sub_m, "polymorphic_base", guarded)

    adg.dominators = _compute_dominators(adg)
    return adg
