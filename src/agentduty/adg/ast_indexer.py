"""Multi-file Python AST indexer for Approval Duty Graph (ADG) construction.

Recovers:
  - Classes, base classes (MRO candidates), field declarations, constructor defaults
  - Functions/methods, public/private visibility, async/sync twins, HTTP/WS route decorators
  - Duty carriers (`requires_confirmation`, `needs_approval`, `human_review`, `interrupt`, etc.)
  - Docstring contract polarity (`MANDATORY`, `OPT_IN`, `DOCUMENTED_FAIL_OPEN`, `CLIENT_DELEGATED`)
  - Structured call edges (`self.m()`, `super().m()`, `ClassName.m()`, container loops `for s in self.steps: s.execute()`)
  - Exception handlers inside guard functions (`except ...: return False` / `requires_review = False`)
  - String-matching predicates (`"yes" in resp`, `cmd.startswith(...)`, unanchored `re.match`)
  - Verdict-store subscript/lookup key slices (`_approvals[tool_name]`, `confirmations[call_id]`)
"""

from __future__ import annotations

import ast
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Iterable

from ..models import BindingKeySlice, ContractPolarity, DutyCarrier, SourceSpan
from .family_descriptors import build_active_surface_regexes, is_hook_active

SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "site-packages",
    "dist",
    "build",
    "tests",
    "test",
    "testing",
    "examples",
    "samples",
    "docs",
    "benchmarks",
}

CARRIER_IDENT_RE = re.compile(
    r"(requires?_confirm\w*|require_confirm\w*|needs?_approv\w*|requires?_approv\w*|"
    r"human_review|human_input|tool_confirmation|confirmation_callback|approval_func|"
    r"approval_callback|interrupt_before|interrupt_on|permission_mode|auto_approve|"
    r"always_approve|enable_trust|check_require_confirmation|apply_confirmation_gate|"
    r"requires_output_review|confirm_results|awaiting_confirmations|allow_terminal)",
    re.I,
)

GUARD_FUNC_NAME_RE = re.compile(
    r"(^|_)(check|verify|validate|enforce|apply|resolve|parse|is|should|require|invoke)s?_"
    r"\w*(approv|confirm|permission|output_review|human_review|consent|authoriz|hitl|allowlist|pre_tool_hook|before_tool)\w*|"
    r"^(approv\w*|confirm\w*|authorize\w*|gate_execute)$",
    re.I,
)

SINK_FUNC_NAME_RE = re.compile(
    r"^(run|_run|arun|_arun|run_async|_run_async|execute|_execute|aexecute|_aexecute|"
    r"dispatch|_dispatch|invoke|_invoke|on_invoke_tool|_call_tool|call_tool)$",
    re.I,
)

PUBLIC_ENTRY_NAME_RE = re.compile(
    r"^(run|arun|run_async|run_sync|run_streamed|invoke|ainvoke|execute|aexecute|"
    r"kickoff|akickoff|step|chat|resume|continue_run|handle_\w+|serve)$",
    re.I,
)

CONTAINER_ATTR_RE = re.compile(
    r"^(steps|sub_steps|branches|children|tasks|agents|subagents|members|nodes|tools|items)$",
    re.I,
)

HTTP_ROUTE_DECORATOR_RE = re.compile(
    r"(?:^|\.)(get|post|put|delete|patch|websocket|api_route|route)$",
    re.I,
)

AUTH_TOKEN_RE = re.compile(
    r"\b(Depends|Security|current_user|require_auth|login_required|check_api_key|"
    r"verify_token|api_key|bearer|jwt|authenticated|permission_classes|has_permission|"
    r"require_permission|get_admin|Current\w*User|VerifiedUser|AdminUser|AuthUser|"
    r"owner|user_id|session_user)\b",
    re.I,
)

GLOBAL_AUTH_MIDDLEWARE_RE = re.compile(
    r"(?:add_middleware\s*\([^)]*(?:Auth|JWT|Bearer|Token|Security|Session)\w*|"
    r"install_\w*auth\s*\(|"
    r"@app\.before_request[\s\S]{0,400}?(?:Authorization|Bearer|api_key|jwt|token|401))",
    re.I,
)

NON_APPROVAL_PENDING_STORE_RE = re.compile(
    r"(pending_requests|pending_acks|pending_calls|pending_sessions|pending_writes|"
    r"pending_removals|pending_tools|pending_msgs|pending_queries|pending_sells|"
    r"bridge_?pending|linucb_pending|tool_calls_pending|pending_tasks|pending_futures|"
    r"pending_responses|pending_events|pending_jobs|pending_orders)",
    re.I,
)

APPROVAL_STORE_SEMANTIC_RE = re.compile(
    r"(approv|confirm|verdict|decision|grant|permit|consent|hitl|human_review|authorization)",
    re.I,
)

RPC_FUTURE_RHS_RE = re.compile(
    r"(Future\s*\(|create_future|new\s+Promise|asyncio\.Event|Deferred|time\.monotonic|resolve\s*,)",
    re.I,
)

DOC_FAIL_OPEN_RE = re.compile(
    r"(fail[-_\s]?open|exception[s]?\s+(?:is|are)\s+(?:swallowed|ignored|caught\s+and\s+ignored)|"
    r"never\s+block[s]?\s+execution\s+on\s+error|advisory\s+only|best[-_\s]?effort)",
    re.I,
)

DOC_CLIENT_DELEGATED_RE = re.compile(
    r"(client\s+(?:is\s+responsible|must\s+confirm|handles?\s+confirmation|prompts?\s+the\s+user)|"
    r"host\s+application\s+(?:must|should)\s+(?:confirm|approve|prompt)|"
    r"caller\s+is\s+expected\s+to\s+obtain\s+(?:consent|approval))",
    re.I,
)

DOC_MANDATORY_CLAIM_RE = re.compile(
    r"(always\s+requires?\s+(?:human\s+)?(?:approval|confirmation)|"
    r"must\s+not\s+execute\s+(?:until|without)\s+(?:human\s+)?(?:confirmed|approved)|"
    r"blocks?\s+execution\s+until\s+(?:approved|confirmed))",
    re.I,
)

DOC_STICKY_OPTIN_RE = re.compile(
    r"(always_approve|sticky\s+approval|auto[-_\s]?approve\s+subsequent|"
    r"applies\s+to\s+future\s+calls|bypass\s+subsequent\s+prompts|enable_trust)",
    re.I,
)


def classify_docstring_polarity(doc: str, default_repr: str = "") -> ContractPolarity:
    """Infer contract polarity from docstring text and parameter default value."""
    if doc:
        if DOC_FAIL_OPEN_RE.search(doc):
            return ContractPolarity.DOCUMENTED_FAIL_OPEN
        if DOC_CLIENT_DELEGATED_RE.search(doc):
            return ContractPolarity.CLIENT_DELEGATED
        if DOC_MANDATORY_CLAIM_RE.search(doc):
            return ContractPolarity.MANDATORY
        if DOC_STICKY_OPTIN_RE.search(doc) and default_repr in ("False", "None"):
            return ContractPolarity.STICKY_GRANT
    if default_repr in ("True",):
        return ContractPolarity.MANDATORY
    if default_repr in ("False", "None"):
        return ContractPolarity.OPT_IN
    return ContractPolarity.UNKNOWN


def _unparse_safe(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


@dataclass
class CallRecord:
    callee_raw: str
    receiver: str | None  # "self", "super", var name, or imported/class name
    method: str
    line: int
    in_container_loop: str | None = None  # e.g., "self.steps" if iterating container children
    guarded_in_branch: bool = False
    kwargs_names: list[str] = field(default_factory=list)


@dataclass
class ExceptPolarityRecord:
    line: int
    exc_type: str
    sets_false_or_allows: bool
    returns_allow_or_false: bool
    var_mutated: str = ""
    snippet: str = ""


@dataclass
class WeakVerdictCheckRecord:
    kind: str  # substring_match | truthy_non_bool | unanchored_regex | callback_and_unwired | reconstructed_drop
    line: int
    snippet: str
    detail: str


@dataclass
class FunctionRecord:
    qualname: str
    module: str
    rel_file: str
    class_name: str | None
    name: str
    line: int
    end_line: int
    is_async: bool
    is_public: bool
    params: list[tuple[str, str]]  # (param_name, default_repr)
    decorators: list[str]
    is_http_route: bool
    route_path: str
    route_has_auth: bool
    docstring: str
    polarity: ContractPolarity
    route_method: str = "POST"
    is_mcp_tool: bool = False
    attrs_read: set[str] = field(default_factory=set)
    attrs_written: dict[str, list[str]] = field(default_factory=dict)  # attr -> rhs reprs
    verdict_attrs_checked: set[str] = field(default_factory=set)
    calls: list[CallRecord] = field(default_factory=list)
    except_records: list[ExceptPolarityRecord] = field(default_factory=list)
    weak_checks: list[WeakVerdictCheckRecord] = field(default_factory=list)
    binding_slices: list[BindingKeySlice] = field(default_factory=list)
    instantiated_classes: list[tuple[str, list[str], int]] = field(default_factory=list)


@dataclass
class ClassRecord:
    qualname: str
    module: str
    rel_file: str
    name: str
    bases: list[str]
    line: int
    docstring: str
    fields: dict[str, str] = field(default_factory=dict)  # field_name -> default_repr
    methods: dict[str, str] = field(default_factory=dict)  # method_name -> func_qualname
    container_fields: set[str] = field(default_factory=set)


@dataclass
class CodebaseIndex:
    root: str
    repo_name: str
    files_scanned: int = 0
    py_files_scanned: int = 0
    ts_files_scanned: int = 0
    classes: dict[str, ClassRecord] = field(default_factory=dict)
    functions: dict[str, FunctionRecord] = field(default_factory=dict)
    carriers: list[DutyCarrier] = field(default_factory=list)
    imports_map: dict[str, dict[str, str]] = field(default_factory=dict)  # module -> local: target
    short_class_lookup: dict[str, list[str]] = field(default_factory=dict)
    short_func_lookup: dict[str, list[str]] = field(default_factory=dict)
    all_attr_nonzero_writes: set[str] = field(default_factory=set)
    global_auth_middleware: bool = False
    auth_protected_modules: set[str] = field(default_factory=set)
    auth_protected_packages: set[str] = field(default_factory=set)
    # 3-phase Approval State Typestate tracking: store_id -> [(func_qual, SourceSpan)]
    store_writes: dict[str, list[tuple[str, SourceSpan]]] = field(default_factory=dict)
    store_reads: dict[str, list[tuple[str, SourceSpan]]] = field(default_factory=dict)
    store_consumes: dict[str, list[tuple[str, SourceSpan]]] = field(default_factory=dict)
    exclude_families: frozenset[str] = field(default_factory=frozenset)


class _FuncBodyVisitor(ast.NodeVisitor):
    """AST visitor extracting fine-grained control, call, exception, and key-slice facts."""

    def __init__(
        self,
        rel_file: str,
        qualname: str,
        param_names: set[str],
        exclude_families: frozenset[str] = frozenset(),
    ) -> None:
        self.rel_file = rel_file
        self.qualname = qualname
        self.param_names = param_names
        self.exclude_families = exclude_families
        self.attrs_read: set[str] = set()
        self.attrs_written: dict[str, list[str]] = {}
        self.verdict_attrs_checked: set[str] = set()
        self.calls: list[CallRecord] = []
        self.except_records: list[ExceptPolarityRecord] = []
        self.weak_checks: list[WeakVerdictCheckRecord] = []
        self.binding_slices: list[BindingKeySlice] = []
        self.instantiated_classes: list[tuple[str, list[str], int]] = []
        self.store_writes_local: list[tuple[str, int]] = []
        self.store_reads_local: list[tuple[str, int]] = []
        self.store_consumes_local: list[tuple[str, int]] = []

        self._loop_container_vars: dict[str, str] = {}  # loop_var -> container_attr
        self._guard_branch_depth: int = 0
        self._in_raise_depth: int = 0

    def _extract_attr_chain(self, node: ast.AST) -> str | None:
        parts: list[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        if (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Name)
            and cur.func.id == "super"
        ):
            parts.append("super")
            return ".".join(reversed(parts))
        return None

    def visit_For(self, node: ast.For) -> None:
        iter_chain = self._extract_attr_chain(node.iter)
        bound_var: str | None = None
        if iter_chain and isinstance(node.target, ast.Name):
            tail = iter_chain.split(".")[-1]
            if CONTAINER_ATTR_RE.match(tail):
                bound_var = node.target.id
                self._loop_container_vars[bound_var] = iter_chain
            # Detect callback-chain falsy `{}` verdict drop (GC-04 shape: `for cb in before_tool_callbacks: res = cb(...); if res: return res`)
            if re.search(r"(before_tool|pre_tool|tool_callback|approval_callback|confirm_callback)", iter_chain, re.I):
                assigned_vars: set[str] = set()
                for st in node.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        assigned_vars.add(st.targets[0].id)
                    elif isinstance(st, ast.If) and isinstance(st.test, ast.Name) and st.test.id in assigned_vars:
                        self.weak_checks.append(
                            WeakVerdictCheckRecord(
                                kind="callback_falsy_dict_overwrite",
                                line=st.lineno,
                                snippet=f"for {node.target.id} in {iter_chain}: ... if {st.test.id}:",
                                detail=(
                                    f"Truthiness test `if {st.test.id}:` inside `{iter_chain}` loop treats empty dict `{{}}` "
                                    f"verdict override as falsy and overwrites it on subsequent iterations (use `is not None`)."
                                ),
                            )
                        )
        self.generic_visit(node)
        if bound_var:
            self._loop_container_vars.pop(bound_var, None)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)  # type: ignore[arg-type]

    def visit_ListComp(self, node: ast.ListComp) -> None:
        added: list[str] = []
        for gen in node.generators:
            iter_chain = self._extract_attr_chain(gen.iter)
            if iter_chain and isinstance(gen.target, ast.Name):
                tail = iter_chain.split(".")[-1]
                if CONTAINER_ATTR_RE.match(tail):
                    self._loop_container_vars[gen.target.id] = iter_chain
                    added.append(gen.target.id)
        self.generic_visit(node)
        for v in added:
            self._loop_container_vars.pop(v, None)

    def visit_If(self, node: ast.If) -> None:
        test_str = _unparse_safe(node.test)
        is_guard_cond = False
        if re.search(
            r"(approv|confirm|human_review|requires_confirmation|needs_approval|"
            r"permission|should_pause|paused|allowed|verdict|apply_confirmation_gate)",
            test_str,
            re.I,
        ):
            is_guard_cond = True
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", test_str):
                if re.search(
                    r"(confirmed|approved|requires_confirmation|needs_approval|"
                    r"human_review|should_pause|verdict|allowed|permission)",
                    tok,
                    re.I,
                ):
                    self.verdict_attrs_checked.add(tok)

        # Detect `if req_confirm and self.confirmation_callback:` unwired conjunction
        if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
            terms = [_unparse_safe(v) for v in node.test.values]
            has_req = any(
                re.search(r"requires?_(?:confirm|approv)|needs_approv", t, re.I)
                for t in terms
            )
            cb_terms = [
                t
                for t in terms
                if re.search(r"(callback|handler|hook|approver|prompt_fn)$", t, re.I)
            ]
            if has_req and cb_terms:
                self.weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="callback_and_unwired",
                        line=node.lineno,
                        snippet=test_str[:120],
                        detail=cb_terms[0],
                    )
                )

        # Detect `if action == "reject":` without validating `action == "approve"` before fallthrough approval
        if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
            lhs_eq = _unparse_safe(node.test.left)
            rhs_eq = _unparse_safe(node.test.comparators[0]) if node.test.comparators else ""
            if (
                re.fullmatch(r"(action|decision|verdict|status)", lhs_eq, re.I)
                and re.fullmatch(r"['\"](reject|rejected|deny|denied|decline)['\"]", rhs_eq, re.I)
                and not node.orelse
            ):
                self.weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="reject_only_fallthrough_approve",
                        line=node.lineno,
                        snippet=test_str[:120],
                        detail=f"Guard checks `{test_str}` without positive `approve` branch; if followed by unconditional APPROVED assignment, arbitrary verbs fail open",
                    )
                )

        # Detect incomplete shell compound-operator list inside read-only / allowlist checks (e.g. `for op in ["&&", "||", ";", "|"]`)
        if re.search(r"(&&|\|\|)", test_str) and ("in " in test_str) and ("\\n" not in test_str):
            has_single_amp = bool(re.search(r"['\"]&['\"]", test_str))
            if not has_single_amp or "\\n" not in test_str:
                self.weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="incomplete_shell_separator",
                        line=node.lineno,
                        snippet=test_str[:120],
                        detail="Compound shell-command guard checks `&&`/`||`/`;`/`|` without newline (`\\n`) or background `&` separator, auto-approving multi-line/background chained commands",
                    )
                )

        # Detect post-rail tool-call event check with `elif` fallback to raw pre-guard `BotToolCalls`
        if (
            is_hook_active("nemo_aborted_rail_fallback", self.exclude_families)
            and "StartToolCall" in test_str
            and node.orelse
        ):
            orelse_s = "\n".join(_unparse_safe(s) for s in node.orelse)
            if "BotToolCalls" in orelse_s:
                self.weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="aborted_rail_fallback",
                        line=node.lineno,
                        snippet=test_str[:120],
                        detail="Post-guard `StartToolCall*` check falls back via `elif` to pre-guard `BotToolCalls` when guardrail aborts execution",
                    )
                )

        # Detect substring approval check like `"yes" in response.lower()` or `"approve" in user_reply`
        for cmp_node in ast.walk(node.test):
            if isinstance(cmp_node, ast.Compare) and any(
                isinstance(op, ast.In) for op in cmp_node.ops
            ):
                left_s = _unparse_safe(cmp_node.left)
                right_s = _unparse_safe(cmp_node.comparators[0]) if cmp_node.comparators else ""
                if (
                    re.search(r"^['\"](yes|approve|approved|confirm|confirmed)['\"]$", left_s, re.I)
                    and re.search(r"(\.lower\(\)|\.upper\(\)|reply|resp|text|msg|message|input|answer|user|content|output)", right_s, re.I)
                    and not re.search(r"\.(split|strip)\(\)$|^\[|^\{|^\(", right_s)
                ):
                    self.weak_checks.append(
                        WeakVerdictCheckRecord(
                            kind="substring_match",
                            line=node.lineno,
                            snippet=test_str[:120],
                            detail=f"Substring membership {left_s} in {right_s} matches embedded tokens (e.g., 'no, yesterday')",
                        )
                    )

        self.visit(node.test)
        if is_guard_cond:
            self._guard_branch_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        if is_guard_cond:
            self._guard_branch_depth -= 1

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = self._extract_attr_chain(node)
        if isinstance(node.ctx, ast.Load):
            if chain and chain.startswith("self."):
                attr = chain.split(".", 1)[1]
                self.attrs_read.add(attr)
            elif CARRIER_IDENT_RE.search(node.attr):
                self.attrs_read.add(node.attr)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs = _unparse_safe(node.value)
        for tgt in node.targets:
            chain = self._extract_attr_chain(tgt)
            if chain and chain.startswith("self."):
                attr = chain.split(".", 1)[1].split(".")[0]
                self.attrs_written.setdefault(attr, []).append(rhs[:80])
            if isinstance(tgt, ast.Subscript):
                self._check_subscript_store(tgt, node.lineno, rhs)
                st_key = self._approval_store_key(tgt.value)
                if st_key and not RPC_FUTURE_RHS_RE.search(rhs):
                    self.store_writes_local.append((st_key, node.lineno))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        self._in_raise_depth += 1
        self.generic_visit(node)
        self._in_raise_depth -= 1

    def visit_Delete(self, node: ast.Delete) -> None:
        fn_short = self.qualname.split(".")[-1]
        is_cleanup = bool(re.search(r"(cleanup|expire|clear|reset|prune|evict|gc)", fn_short, re.I))
        if not is_cleanup:
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript):
                    st_key = self._approval_store_key(tgt.value)
                    if st_key:
                        self.store_consumes_local.append((st_key, node.lineno))
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            st_key = self._approval_store_key(node.value)
            if st_key:
                self.store_reads_local.append((st_key, node.lineno))
        self.generic_visit(node)

    def _approval_store_key(self, base_node: ast.AST) -> str | None:
        base_s = _unparse_safe(base_node)
        if not APPROVAL_STORE_SEMANTIC_RE.search(base_s):
            return None
        if NON_APPROVAL_PENDING_STORE_RE.search(base_s):
            return None
        attr = base_s.split(".")[-1]
        owner_prefix = self.qualname.rsplit(".", 1)[0]
        return f"{owner_prefix}.{attr}"

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        rhs = _unparse_safe(node.value) if node.value else "None"
        chain = self._extract_attr_chain(node.target)
        if chain and chain.startswith("self."):
            attr = chain.split(".", 1)[1].split(".")[0]
            self.attrs_written.setdefault(attr, []).append(rhs[:80])
        self.generic_visit(node)

    def _check_subscript_store(self, sub: ast.Subscript, line: int, rhs: str = "") -> None:
        base_s = _unparse_safe(sub.value)
        if not re.search(r"(approv|confirm|verdict|decision|grant|permit|pending)", base_s, re.I):
            return
        # Tag non-approval RPC/WebSocket/Promise/tool-call multiplexing maps as non-sink ephemeral
        # so BIPAD Pillar 1 (`enable_sink_demand_pruning`) prunes them cleanly.
        is_ephemeral = False
        if NON_APPROVAL_PENDING_STORE_RE.search(base_s) or RPC_FUTURE_RHS_RE.search(rhs):
            is_ephemeral = True
        elif not APPROVAL_STORE_SEMANTIC_RE.search(base_s):
            if not APPROVAL_STORE_SEMANTIC_RE.search(self.qualname + " " + rhs):
                is_ephemeral = True
        slice_s = _unparse_safe(sub.slice)
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", slice_s + " " + " ".join(self.param_names))
        slice_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", slice_s)
        joined = " ".join(slice_tokens).lower()
        full_ctx = (" ".join(tokens) + " " + base_s).lower()
        self.binding_slices.append(
            BindingKeySlice(
                owner_qualname=self.qualname,
                store_expr=f"{base_s}[{slice_s}]",
                key_tokens=slice_tokens,
                has_call_id=bool(re.search(r"(call_id|item_id|invocation_id|tool_call_id|request_id|id\b)", joined)),
                has_tool_identity=bool(re.search(r"(tool_id|instance_id|func_id|id\(tool\))", joined)),
                has_args_digest=bool(re.search(r"(args|arguments|digest|hash|payload|canonical|params)", joined)),
                has_run_lineage=bool(re.search(r"(run_id|session_id|trace_id|thread_id|workflow_run_id|lineage)", joined)),
                has_principal_auth=bool(re.search(r"(user_id|principal|owner|actor|tenant|subject)", full_ctx)),
                has_expiry_or_consume=bool(re.search(r"(expir|ttl|consum|used|nonce|once)", full_ctx)),
                span=SourceSpan(self.rel_file, line),
                is_non_sink_ephemeral=is_ephemeral,
            )
        )

    def visit_Try(self, node: ast.Try) -> None:
        try_s = "\n".join(_unparse_safe(s) for s in node.body)
        fn_short = self.qualname.split(".")[-1]
        is_registry_crud = bool(re.match(r"^_?(register|unregister|add|remove|clear|delete|list)_", fn_short, re.I))
        is_posix_chmod = bool(re.search(r"\b(?:os\.chmod|chmod\(|st_mode)\b", try_s))
        touches_guard = (not is_registry_crud) and (not is_posix_chmod) and bool(
            re.search(
                r"(approv\w*|confirm\w*|permission\w*|human_review|output_review|"
                r"requires_review|consent|hitl|authoriz\w*|pre_tool_hook|before_tool|extension_hook)",
                try_s + " " + fn_short,
                re.I,
            )
        )
        if touches_guard:
            for h in node.handlers:
                exc_t = _unparse_safe(h.type) or "BaseException"
                sets_false = False
                rets_allow = False
                mut_var = ""
                h_lines: list[str] = []
                for st in h.body:
                    u = _unparse_safe(st)
                    h_lines.append(u)
                    if isinstance(st, ast.Assign):
                        val_s = _unparse_safe(st.value)
                        for t in st.targets:
                            ts = _unparse_safe(t)
                            if re.search(r"(requires?_review|human_review|should_pause|blocked|denied)", ts, re.I) and val_s in ("False", "None"):
                                sets_false = True
                                mut_var = ts
                            elif re.search(r"(approved|confirmed|permitted|is_allowed|allowed)", ts, re.I) and val_s == "True":
                                sets_false = True
                                mut_var = ts
                    elif isinstance(st, ast.Return):
                        rv = _unparse_safe(st.value)
                        fn_lower = fn_short.lower()
                        if rv == "True" and re.search(r"(allow|approv|permit|permission|authorize|cancel)", fn_lower):
                            rets_allow = True
                        elif rv in ("False", "None", "") and re.search(
                            r"(require\w*_(?:approv|confirm|review)|output_review|human_review|should_pause|pre_tool|before_tool|extension_hook)",
                            fn_lower,
                        ):
                            rets_allow = True
                    elif isinstance(st, ast.Pass):
                        if re.search(
                            r"(approv|confirm|permission|human_review|output_review|hitl|pre_tool|before_tool|extension_hook)",
                            fn_short,
                            re.I,
                        ):
                            sets_false = True
                            mut_var = "pass"
                if sets_false or rets_allow:
                    self.except_records.append(
                        ExceptPolarityRecord(
                            line=h.lineno,
                            exc_type=exc_t,
                            sets_false_or_allows=sets_false,
                            returns_allow_or_false=rets_allow,
                            var_mutated=mut_var,
                            snippet="; ".join(h_lines)[:140],
                        )
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee_raw = _unparse_safe(node.func)
        kw_names = [kw.arg for kw in node.keywords if kw.arg]

        # Track constructor / dataclass reconstruction calls (excluding exceptions & raises!)
        if self._in_raise_depth == 0:
            cls_cand = ""
            if isinstance(node.func, ast.Name) and node.func.id[:1].isupper():
                cls_cand = node.func.id
            elif isinstance(node.func, ast.Attribute) and node.func.attr[:1].isupper():
                cls_cand = node.func.attr
            if cls_cand and not re.search(r"(Error|Exception|Warning|Fault)$", cls_cand):
                self.instantiated_classes.append((cls_cand, kw_names, node.lineno))

        # Track .get(...) vs .pop(...) vs .setdefault(...) on approval/signal stores
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop", "setdefault"):
            st_key = self._approval_store_key(node.func.value)
            if st_key and node.func.attr in ("get", "pop"):
                if node.func.attr == "get":
                    self.store_reads_local.append((st_key, node.lineno))
                else:
                    fn_short = self.qualname.split(".")[-1]
                    if not re.search(r"(cleanup|expire|clear|reset|prune|evict|gc)", fn_short, re.I):
                        self.store_consumes_local.append((st_key, node.lineno))
            elif node.func.attr == "setdefault" and node.args:
                base_s = _unparse_safe(node.func.value)
                if re.search(r"(approv|confirm|verdict|decision|grant|permit|pending_signal|signal)", base_s, re.I):
                    key_s = _unparse_safe(node.args[0])
                    slice_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", key_s)
                    joined = " ".join(slice_tokens).lower()
                    self.binding_slices.append(
                        BindingKeySlice(
                            owner_qualname=self.qualname,
                            store_expr=f"{base_s}.setdefault({key_s})",
                            key_tokens=slice_tokens,
                            has_call_id=bool(re.search(r"(call_id|item_id|invocation_id|tool_call_id|request_id|unique_name|\bid\b)", joined)),
                            has_tool_identity=bool(re.search(r"(tool_id|instance_id|func_id)", joined)),
                            has_args_digest=bool(re.search(r"(args|arguments|digest|hash|payload)", joined)),
                            has_run_lineage=bool(re.search(r"(run_id|session_id|trace_id|thread_id|workflow_id)", joined)),
                            has_principal_auth=False,
                            has_expiry_or_consume=False,
                            span=SourceSpan(self.rel_file, node.lineno),
                        )
                    )

        # Detect shallow copy of parent context variables carrying sticky approval grants (`variables=parent_context.variables.copy()`)
        for kw in node.keywords:
            if kw.arg == "variables":
                kw_val = _unparse_safe(kw.value)
                if kw_val.endswith(".variables.copy()"):
                    self.weak_checks.append(
                        WeakVerdictCheckRecord(
                            kind="shallow_context_grant_copy",
                            line=node.lineno,
                            snippet=f"variables={kw_val}"[:120],
                            detail="Shallow `.variables.copy()` shares nested tool-approval bypass dictionary by reference across parent and subtask scopes",
                        )
                    )

        # Detect `approve_tool(current_item or caller_item)` stale fallback when pending lookup returns None
        if re.search(r"approve(?:_tool)?$", callee_raw.split(".")[-1], re.I) and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.BoolOp) and isinstance(arg0.op, ast.Or) and len(arg0.values) >= 2:
                self.weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="stale_approval_or_fallback",
                        line=node.lineno,
                        snippet=_unparse_safe(node)[:120],
                        detail=f"`{_unparse_safe(arg0)}` falls back to caller-supplied approval item when current-run pending lookup returns None",
                    )
                )

        # Check unanchored regex ONLY inside guard/allowlist/policy functions (Role-Scoped!)
        fn_short_name = self.qualname.split(".")[-1]
        is_guard_scoped_fn = bool(
            GUARD_FUNC_NAME_RE.search(fn_short_name)
            or re.search(r"(allow|approv|confirm|permit|permission|policy|guard|safe|check_cmd|validate_cmd)", fn_short_name, re.I)
        )
        if is_guard_scoped_fn and callee_raw in ("re.match", "re.search") and node.args:
            pat_s = _unparse_safe(node.args[0])
            is_prefix_check = callee_raw == "re.match" or ("^" in pat_s)
            if is_prefix_check and pat_s.startswith(("'", '"', "r'", 'r"')) and ("$" not in pat_s):
                if re.search(r"(cmd|command|bash|shell|allow|approv|tool)", _unparse_safe(node), re.I):
                    self.weak_checks.append(
                        WeakVerdictCheckRecord(
                            kind="unanchored_regex",
                            line=node.lineno,
                            snippet=_unparse_safe(node)[:120],
                            detail="Guard prefix regex lacks end-of-string anchor ($), allowing command chaining suffix bypass",
                        )
                    )

        receiver: str | None = None
        method = callee_raw
        in_loop: str | None = None
        chain = self._extract_attr_chain(node.func)
        if chain and "." in chain:
            parts = chain.split(".")
            receiver = ".".join(parts[:-1])
            method = parts[-1]
            root_var = parts[0]
            if root_var in self._loop_container_vars:
                in_loop = self._loop_container_vars[root_var]
        elif isinstance(node.func, ast.Name):
            method = node.func.id
            if method in self._loop_container_vars:
                in_loop = self._loop_container_vars[method]

        if method:
            self.calls.append(
                CallRecord(
                    callee_raw=callee_raw,
                    receiver=receiver,
                    method=method,
                    line=node.lineno,
                    in_container_loop=in_loop,
                    guarded_in_branch=self._guard_branch_depth > 0,
                    kwargs_names=kw_names,
                )
            )

        if CARRIER_IDENT_RE.search(method) or GUARD_FUNC_NAME_RE.search(method):
            self.verdict_attrs_checked.add(method)

        self.generic_visit(node)


def _iter_python_files(root: str) -> Iterable[tuple[str, str]]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in SKIP_DIRS and not d.startswith(".")
        ]
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root)
                yield full, rel


def _module_name_from_rel(rel: str) -> str:
    no_ext = rel[:-3] if rel.endswith(".py") else rel
    parts = no_ext.replace(os.sep, ".").split(".")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(p for p in parts if p) or "__root__"


def _index_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    mod_name: str,
    rel_file: str,
    cls_rec: ClassRecord | None,
    idx: CodebaseIndex,
    auth_type_aliases: set[str] | None = None,
    module_has_router_auth: bool = False,
    class_route_path: str = "",
) -> FunctionRecord:
    qual = f"{cls_rec.qualname}.{node.name}" if cls_rec else f"{mod_name}.{node.name}"
    doc = ast.get_docstring(node) or ""
    decos = [_unparse_safe(d) for d in node.decorator_list]

    # Extract params with aligned defaults AND type annotations (captures FastAPI Annotated[..., Depends(...)])
    args = node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    n_def = len(args.defaults)
    pad = [None] * (len(pos_args) - n_def) + list(args.defaults)
    params: list[tuple[str, str]] = []
    param_annots: list[str] = []
    for a, d in zip(pos_args, pad):
        params.append((a.arg, _unparse_safe(d) if d is not None else ""))
        if a.annotation is not None:
            param_annots.append(_unparse_safe(a.annotation))
    for kw_a, kw_d in zip(args.kwonlyargs, args.kw_defaults):
        params.append((kw_a.arg, _unparse_safe(kw_d) if kw_d is not None else ""))
        if kw_a.annotation is not None:
            param_annots.append(_unparse_safe(kw_a.annotation))

    is_route = False
    route_path = ""
    route_method = "POST"
    is_mcp_tool = False
    if class_route_path and node.name.lower() in ("get", "post", "put", "delete", "patch"):
        is_route = True
        route_path = class_route_path
        route_method = node.name.upper()
    for raw_d, ast_d in zip(decos, node.decorator_list):
        callee_d = ast_d.func if isinstance(ast_d, ast.Call) else ast_d
        callee_s = _unparse_safe(callee_d)
        m_rt = HTTP_ROUTE_DECORATOR_RE.search(callee_s)
        if m_rt:
            is_route = True
            verb = m_rt.group(1).upper()
            route_method = "WS" if verb == "WEBSOCKET" else verb
            if isinstance(ast_d, ast.Call):
                if ast_d.args:
                    route_path = _unparse_safe(ast_d.args[0]).strip("'\"")
                for kw in ast_d.keywords:
                    if kw.arg == "methods":
                        ms = _unparse_safe(kw.value).upper()
                        if "POST" in ms or "PUT" in ms or "PATCH" in ms or "DELETE" in ms:
                            route_method = "POST"
                        elif "GET" in ms:
                            route_method = "GET"
        if re.search(r"(?:^|\.)(tool|mcp_tool)$", callee_s, re.I):
            is_mcp_tool = True

    param_blob = " ".join(f"{p}={d}" for p, d in params) + " " + " ".join(param_annots)
    deco_blob = " ".join(decos)
    body_head = _unparse_safe(ast.Module(body=node.body[:8], type_ignores=[]))[:600]
    alias_hit = bool(auth_type_aliases) and any(
        tok in auth_type_aliases
        for ann in param_annots
        for tok in re.findall(r"[A-Za-z_]\w*", ann)
    )
    route_has_auth = (
        module_has_router_auth
        or alias_hit
        or bool(AUTH_TOKEN_RE.search(param_blob + " " + deco_blob + " " + body_head))
    )

    pol = classify_docstring_polarity(doc)
    if pol == ContractPolarity.UNKNOWN and cls_rec:
        pol = classify_docstring_polarity(cls_rec.docstring)

    # Check parameters that declare approval duty carriers
    for p_name, p_def in params:
        if p_name == "self":
            continue
        if CARRIER_IDENT_RE.fullmatch(p_name):
            c_pol = classify_docstring_polarity(doc, p_def)
            idx.carriers.append(
                DutyCarrier(
                    name=p_name,
                    qualified_owner=qual,
                    kind="init_param" if node.name == "__init__" else "func_param",
                    default_repr=p_def,
                    polarity=c_pol,
                    span=SourceSpan(rel_file, node.lineno, getattr(node, "end_lineno", node.lineno)),
                    docstring_excerpt=doc[:160],
                )
            )

    if DOC_MANDATORY_CLAIM_RE.search(doc):
        idx.carriers.append(
            DutyCarrier(
                name="docstring_approval_claim",
                qualified_owner=qual,
                kind="docstring_claim",
                default_repr="ALWAYS",
                polarity=ContractPolarity.MANDATORY,
                span=SourceSpan(rel_file, node.lineno, getattr(node, "end_lineno", node.lineno)),
                docstring_excerpt=doc[:160],
            )
        )

    is_public = not node.name.startswith("_") or node.name == "__call__" or is_route
    if cls_rec and cls_rec.name.startswith("_") and not is_route:
        is_public = False

    visitor = _FuncBodyVisitor(rel_file, qual, {p for p, _ in params}, idx.exclude_families)
    for stmt in node.body:
        visitor.visit(stmt)

    # Structural AST checks over function body statements
    full_body_s = _unparse_safe(ast.Module(body=node.body, type_ignores=[]))
    excl = idx.exclude_families
    # 1. Permission generalization emitting executable-level wildcard `({executable}:**)` / `(*)` or missing sibling alias
    if re.search(r"generalize|always|allowlist|permission", node.name, re.I):
        if ":**)" in full_body_s or re.search(r"\{command_name\}\(\*\)", full_body_s):
            visitor.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="wildcard_always_generalization",
                    line=node.lineno,
                    snippet="f'{command_name}({executable}:**)'",
                    detail="Single-call 'Always' approval is generalized into an executable-wide `**` wildcard pattern, permanently authorizing arbitrary arguments",
                )
            )
        if '"write_to_file"' in full_body_s and '"write_file"' not in full_body_s:
            visitor.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="alias_guard_bypass",
                    line=node.lineno,
                    snippet="if command_name in ('read_file', 'write_to_file', ...)",
                    detail="Workspace path restriction checks legacy `write_to_file` name while omitting `write_file` alias, falling through to unrestricted wildcard grant",
                )
            )
    # 3. Permission option resolver widening one-time `"ask"` affirmative to `"allow_always"`
    if (
        is_hook_active("ag2_allow_kinds_escalation", excl)
        and "_ALLOW_KINDS" in full_body_s
        and 'policy == "ask"' in full_body_s
        and "_ONCE" not in full_body_s
    ):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="allow_once_widened_to_always",
                line=node.lineno,
                snippet="allow_id = _option_id_of_kind(options, _ALLOW_KINDS)",
                detail="Under `policy == 'ask'`, human's one-time affirmative reply selects from `('allow_once', 'allow_always')` indiscriminately, escalating one-shot consent to permanent `allow_always`",
            )
        )
    # 4. Reject-only branch verified to fall through into `.APPROVED` assignment
    if any(w.kind == "reject_only_fallthrough_approve" for w in visitor.weak_checks):
        if not re.search(r"\.APPROVED\b", full_body_s) or re.search(r"==\s*['\"]approv", full_body_s, re.I):
            visitor.weak_checks = [w for w in visitor.weak_checks if w.kind != "reject_only_fallthrough_approve"]
    # 5. Intra-procedural pre-guard bypass return (`bg ` / post-transform `get_tool` / hashed lookup / `jump_to` / unresolved symlink path)
    is_delegating_hash_proxy = bool(
        re.search(r"return\s+await\s+self\.server\.get_tool_by_hash\(", full_body_s)
    )
    if (
        (
            is_hook_active("gptme_bg_command_hook", excl)
            and "execute_with_confirmation(" in full_body_s
            and "execute_bg_command(" in full_body_s
        )
        or (
            is_hook_active("fastmcp_session_transform_gate", excl)
            and node.name == "get_tool"
            and "apply_session_transforms(" in full_body_s
            and "is_enabled(" in full_body_s
            and "_component_auth_allows" not in full_body_s
        )
        or (
            is_hook_active("fastmcp_session_transform_gate", excl)
            and "get_tool_by_hash(" in full_body_s
            and not is_delegating_hash_proxy
            and "is_enabled(" not in full_body_s
            and "_is_component_enabled" not in full_body_s
        )
        or (
            is_hook_active("langchain_jump_to", excl)
            and re.search(r"state\.get\(\s*['\"]jump_to['\"]\s*\)", full_body_s)
            and "_resolve_jump(" in full_body_s
            and "pending_tool_calls" not in full_body_s.split("_resolve_jump")[0]
        )
        or (
            is_hook_active("deepagents_fs_interrupt", excl)
            and "_check_fs_permission(" in full_body_s
            and "validate_path(" in full_body_s
            and "interrupt" in full_body_s
            and "_resolve_real_path" not in full_body_s
            and "backend" not in {p for p, _ in params}
        )
    ):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="early_pre_guard_return",
                line=node.lineno,
                snippet=f"early dispatch return in {node.name}",
                detail=f"`{node.name}` dispatches or evaluates interrupt path via an unverified branch before consulting the confirmation, component-auth, or resolved-path gate",
            )
        )

    # 6. General IVFG Carrier Disconnection (D1):
    #    (a) Subprocess sandbox reads `security_policy` yet invokes `create_subprocess_exec` / `Popen` without checking `allow_subprocess` / `blocked_commands`
    if "security_policy" in full_body_s and re.search(r"create_subprocess_exec|Popen\(", full_body_s):
        if "allow_subprocess" not in full_body_s and "blocked_commands" not in full_body_s and "_check_policy" not in full_body_s and "_validate_command" not in full_body_s:
            visitor.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="declared_sandbox_policy_unwired",
                    line=node.lineno,
                    snippet="self.config.security_policy accessed before subprocess spawn without allow_subprocess/blocked_commands gate",
                    detail="Subprocess executor references `security_policy` (e.g. `max_output_size`) while leaving `allow_subprocess` and `blocked_commands` unenforced",
                )
            )
    #    (b) Tool policy validator inspects manifest `get_required_tools()` against `DEFAULT_DENIED_TOOLS` without collecting workflow/step tools
    if (
        is_hook_active("praison_recipe_manifest", excl)
        and "DEFAULT_DENIED_TOOLS" in full_body_s
        and "get_required_tools(" in full_body_s
        and "_collect_workflow_declared_tools" not in full_body_s
        and "workflow" not in full_body_s
    ):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="partial_manifest_policy_check",
                line=node.lineno,
                snippet="for tool in recipe_config.get_required_tools(): if tool in DEFAULT_DENIED_TOOLS ...",
                detail="Dangerous-tool policy checks only top-level `get_required_tools()` while omitting step-level workflow tool declarations",
            )
        )
    #    (c) Code-execution HTTP POST route checks global enable flag only, omitting per-user `has_permission`
    if (
        is_hook_active("openwebui_code_exec_route", excl)
        and is_route
        and route_method == "POST"
        and re.search(r"/code/execute\b", route_path or "")
    ):
        if "execute_code" in full_body_s and "has_permission" not in full_body_s and "admin" not in " ".join(decos).lower():
            visitor.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="missing_user_feature_permission",
                    line=node.lineno,
                    snippet=f"POST {route_path} -> execute_code without has_permission(...)",
                    detail="Code execution endpoint verifies only the global feature toggle while omitting per-user `has_permission` authorization enforced on chat tool execution",
                )
            )

    # 7. General IVFG Signed Control-Dependence Polarity Inversions (D3):
    #    (a) Timeout exception handler returning `None` (allow) while sibling handler returns error (`ModerationError` / `PermissionError`)
    if re.search(r"except\s+[\w.]*TimeoutError\s*:\s*(?:[\w.]+\([^)]*\)\s*)*return\s+None\b", full_body_s) and re.search(r"ModerationError|PermissionError|ApprovalError", full_body_s):
        if "fail_open" not in full_body_s:
            visitor.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="timeout_fail_open_bypass",
                    line=node.lineno,
                    snippet="except TimeoutError: return None  # bypasses fail_open=False",
                    detail="Timeout handler unconditionally returns `None` (allow), inverting `fail_open=False` polarity while non-timeout exceptions fail closed",
                )
            )
    #    (b) Auto-approval command-segment parser swallowing `(ValueError, IndexError)` via `continue`
    if re.search(r"\b(?:tokens\s*\[\s*0\s*\]|shlex\.split)\b", full_body_s) and re.search(r"except\s*\(\s*ValueError\s*,\s*IndexError\s*\)\s*:\s*continue", full_body_s):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="parse_error_segment_skip",
                line=node.lineno,
                snippet="except (ValueError, IndexError): continue",
                detail="Shell auto-approval extractor skips unparseable command segments via `continue`, letting malformed segments ride an allowlisted prefix without confirmation",
            )
        )
    #    (c) First-token shell command check omitting `-exec` / dangerous flag inspection, or denylist falling back to `['sh', '-c', command]`
    if "Path(parts[0]).name" in full_body_s and "blocked_commands" in full_body_s and "-exec" not in full_body_s:
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="first_token_shell_check",
                line=node.lineno,
                snippet="cmd_name = Path(parts[0]).name; if cmd_name in self.policy.blocked_commands",
                detail="Shell command validator inspects only `parts[0]` and literal metacharacter substrings without screening argument-level execution flags (`find -exec`)",
            )
        )
    if "['sh', '-c', command]" in full_body_s and re.search(r"self\._?(?:allowed\w*|allowlist)\s+is\s+None", full_body_s):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="sh_c_when_allowlist_unset",
                line=node.lineno,
                snippet="if self._allowed is None: return ['sh', '-c', command]",
                detail="Sandbox shell adapter disables argv restriction whenever `_allowed` is unset, routing `_blocked`/`_ignore` configurations through `sh -c` shell expansion",
            )
        )

    # 8. General IVFG Client-Supplied Session Binding without Ownership Verification (D4):
    if (
        is_hook_active("bisheng_ws_chat_bind", excl)
        and re.search(r"self\.chat_id\s*=\s*message\.get\(\s*['\"]chat_id['\"]", full_body_s)
        and "session_subject" not in full_body_s
        and "require_business_action" not in full_body_s
    ):
        visitor.weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unverified_approval_owner",
                line=node.lineno,
                snippet="self.chat_id = message.get('chat_id', '')",
                detail="Interactive workflow WebSocket session binds `self.chat_id` directly from client payload without verifying caller session ownership",
            )
        )

    null_default_params = {
        p for p, d in params if d in ("None", "False", "[]", "{}", "set()")
    }
    for attr, rhs_list in visitor.attrs_written.items():
        for rhs in rhs_list:
            if (
                rhs
                and rhs not in ("None", "False", "[]", "{}", "set()")
                and rhs not in null_default_params
            ):
                idx.all_attr_nonzero_writes.add(attr)
        if cls_rec and CONTAINER_ATTR_RE.match(attr):
            cls_rec.container_fields.add(attr)

    for st_k, ln in visitor.store_writes_local:
        idx.store_writes.setdefault(st_k, []).append((qual, SourceSpan(rel_file, ln)))
    for st_k, ln in visitor.store_reads_local:
        idx.store_reads.setdefault(st_k, []).append((qual, SourceSpan(rel_file, ln)))
    for st_k, ln in visitor.store_consumes_local:
        idx.store_consumes.setdefault(st_k, []).append((qual, SourceSpan(rel_file, ln)))

    f_rec = FunctionRecord(
        qualname=qual,
        module=mod_name,
        rel_file=rel_file,
        class_name=cls_rec.qualname if cls_rec else None,
        name=node.name,
        line=node.lineno,
        end_line=getattr(node, "end_lineno", node.lineno),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        is_public=is_public,
        params=params,
        decorators=decos,
        is_http_route=is_route,
        route_path=route_path,
        route_has_auth=route_has_auth,
        docstring=doc,
        polarity=pol,
        route_method=route_method,
        is_mcp_tool=is_mcp_tool,
        attrs_read=visitor.attrs_read,
        attrs_written=visitor.attrs_written,
        verdict_attrs_checked=visitor.verdict_attrs_checked,
        calls=visitor.calls,
        except_records=visitor.except_records,
        weak_checks=visitor.weak_checks,
        binding_slices=visitor.binding_slices,
        instantiated_classes=visitor.instantiated_classes,
    )
    idx.functions[qual] = f_rec
    idx.short_func_lookup.setdefault(node.name, []).append(qual)
    return f_rec


def index_codebase(
    root: str,
    repo_name: str | None = None,
    max_files: int = 2500,
    enable_ts: bool = True,
    exclude_families: Iterable[str] | None = None,
) -> CodebaseIndex:
    """Parse up to `max_files` Python and TypeScript/JS modules under `root` into a unified `CodebaseIndex`."""
    global CARRIER_IDENT_RE, GUARD_FUNC_NAME_RE
    excl = frozenset(exclude_families or ())
    orig_py_re, orig_guard_re = CARRIER_IDENT_RE, GUARD_FUNC_NAME_RE
    orig_ts_re = None
    if excl:
        CARRIER_IDENT_RE, GUARD_FUNC_NAME_RE, active_ts_re = build_active_surface_regexes(excl)
        if enable_ts:
            from . import ts_indexer as _tsi

            orig_ts_re = (_tsi.TS_CARRIER_RE, _tsi.CARRIER_IDENT_RE)
            _tsi.TS_CARRIER_RE = active_ts_re
            _tsi.CARRIER_IDENT_RE = CARRIER_IDENT_RE
    try:
        return _index_codebase_impl(root, repo_name, max_files, enable_ts, excl)
    finally:
        if excl:
            CARRIER_IDENT_RE, GUARD_FUNC_NAME_RE = orig_py_re, orig_guard_re
            if orig_ts_re is not None:
                from . import ts_indexer as _tsi

                _tsi.TS_CARRIER_RE, _tsi.CARRIER_IDENT_RE = orig_ts_re


def _index_codebase_impl(
    root: str,
    repo_name: str | None,
    max_files: int,
    enable_ts: bool,
    excl: frozenset[str],
) -> CodebaseIndex:
    abs_root = os.path.abspath(root)
    idx = CodebaseIndex(
        root=abs_root,
        repo_name=repo_name or os.path.basename(abs_root),
        exclude_families=excl,
    )

    for full_path, rel_path in _iter_python_files(abs_root):
        if idx.files_scanned >= max_files:
            break
        try:
            if os.path.getsize(full_path) > 1_500_000:
                continue
            with open(full_path, encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src, filename=rel_path)
        except (SyntaxError, OSError, ValueError):
            continue

        idx.files_scanned += 1
        idx.py_files_scanned += 1
        mod_name = _module_name_from_rel(rel_path)
        mod_imports: dict[str, str] = {}

        # Detect module-level auth type aliases (e.g. `CurrentUser = Annotated[User, Depends(get_current_user)]`)
        # and router/app-level authentication middleware.
        auth_type_aliases: set[str] = set()
        module_has_router_auth = bool(GLOBAL_AUTH_MIDDLEWARE_RE.search(src))
        pkg_scope = ".".join(mod_name.split(".")[:2]) if mod_name.startswith(("src.", "app.", "packages.", "apps.", "services.")) else mod_name.split(".")[0]
        if module_has_router_auth:
            idx.global_auth_middleware = True
            idx.auth_protected_modules.add(mod_name)
            idx.auth_protected_packages.add(pkg_scope)
        module_shell_op_defect: tuple[int, str] | None = None
        is_guard_mod = bool(re.search(r"(sandbox|shell|bash|hook|safety|filter|permission|allowlist|guard)", rel_path, re.I))
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                rhs_s = _unparse_safe(stmt.value)
                if AUTH_TOKEN_RE.search(rhs_s):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            auth_type_aliases.add(t.id)
                if "APIRouter(" in rhs_s and "dependencies=" in rhs_s and AUTH_TOKEN_RE.search(rhs_s):
                    module_has_router_auth = True
                    idx.auth_protected_modules.add(mod_name)
                if is_guard_mod:
                    lhs_names = " ".join(_unparse_safe(t) for t in stmt.targets)
                    if re.search(r"(SHELL_OPERATORS|COMPOUND_OPERATORS|CMD_SEPARATORS)", lhs_names, re.I):
                        if ("&&" in rhs_s or "[;&|" in rhs_s) and ("\\n" not in rhs_s):
                            module_shell_op_defect = (stmt.lineno, f"{lhs_names} = {rhs_s}"[:120])
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call_s = _unparse_safe(stmt.value)
                if "include_router(" in call_s and "dependencies=" in call_s and AUTH_TOKEN_RE.search(call_s):
                    # Propagate include_router auth to mounted sub-router module if imported
                    if stmt.value.args:
                        r_arg = _unparse_safe(stmt.value.args[0]).split(".")[0]
                        idx.auth_protected_packages.add(pkg_scope)
                        idx.auth_protected_modules.add(r_arg)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                rhs_s = _unparse_safe(stmt.value)
                if AUTH_TOKEN_RE.search(rhs_s):
                    auth_type_aliases.add(stmt.target.id)
                if is_guard_mod and re.search(r"(SHELL_OPERATORS|COMPOUND_OPERATORS|CMD_SEPARATORS)", stmt.target.id, re.I):
                    if ("&&" in rhs_s or "[;&|" in rhs_s) and ("\\n" not in rhs_s):
                        module_shell_op_defect = (stmt.lineno, f"{stmt.target.id} = {rhs_s}"[:120])

        mod_first_fn: FunctionRecord | None = None
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    mod_imports[local] = alias.name
            elif isinstance(node, ast.ImportFrom):
                base_mod = node.module or ""
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name
                    mod_imports[local] = f"{base_mod}.{alias.name}" if base_mod else alias.name
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_r = _index_function(
                    node, mod_name, rel_path, None, idx,
                    auth_type_aliases=auth_type_aliases,
                    module_has_router_auth=module_has_router_auth,
                )
                if mod_first_fn is None:
                    mod_first_fn = fn_r
            elif isinstance(node, ast.ClassDef):
                cls_qual = f"{mod_name}.{node.name}"
                cls_doc = ast.get_docstring(node) or ""
                bases = [_unparse_safe(b) for b in node.bases if _unparse_safe(b)]
                cls_route_path = ""
                for cd in node.decorator_list:
                    cd_callee = cd.func if isinstance(cd, ast.Call) else cd
                    if re.search(r"(?:^|\.)route$", _unparse_safe(cd_callee), re.I) and isinstance(cd, ast.Call) and cd.args:
                        cls_route_path = _unparse_safe(cd.args[0]).strip("'\"")
                c_rec = ClassRecord(
                    qualname=cls_qual,
                    module=mod_name,
                    rel_file=rel_path,
                    name=node.name,
                    bases=bases,
                    line=node.lineno,
                    docstring=cls_doc,
                )
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fname = item.target.id
                        fdef = _unparse_safe(item.value) if item.value else ""
                        c_rec.fields[fname] = fdef
                        if fdef and fdef not in ("None", "False", "[]", "{}"):
                            idx.all_attr_nonzero_writes.add(fname)
                        if CONTAINER_ATTR_RE.match(fname):
                            c_rec.container_fields.add(fname)
                        if CARRIER_IDENT_RE.fullmatch(fname):
                            idx.carriers.append(
                                DutyCarrier(
                                    name=fname,
                                    qualified_owner=cls_qual,
                                    kind="class_field",
                                    default_repr=fdef,
                                    polarity=classify_docstring_polarity(cls_doc, fdef),
                                    span=SourceSpan(rel_path, item.lineno),
                                    docstring_excerpt=cls_doc[:160],
                                )
                            )
                    elif isinstance(item, ast.Assign):
                        fdef = _unparse_safe(item.value)
                        for t in item.targets:
                            if isinstance(t, ast.Name):
                                c_rec.fields[t.id] = fdef
                                if CARRIER_IDENT_RE.fullmatch(t.id):
                                    idx.carriers.append(
                                        DutyCarrier(
                                            name=t.id,
                                            qualified_owner=cls_qual,
                                            kind="class_field",
                                            default_repr=fdef,
                                            polarity=classify_docstring_polarity(cls_doc, fdef),
                                            span=SourceSpan(rel_path, item.lineno),
                                            docstring_excerpt=cls_doc[:160],
                                        )
                                    )
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        f_rec = _index_function(
                            item, mod_name, rel_path, c_rec, idx,
                            auth_type_aliases=auth_type_aliases,
                            module_has_router_auth=module_has_router_auth,
                            class_route_path=cls_route_path,
                        )
                        c_rec.methods[item.name] = f_rec.qualname
                        if mod_first_fn is None:
                            mod_first_fn = f_rec

                idx.classes[cls_qual] = c_rec
                idx.short_class_lookup.setdefault(node.name, []).append(cls_qual)

        if module_shell_op_defect and mod_first_fn is not None and "\\n" not in src.split("splitlines")[0] if "splitlines" in src else (module_shell_op_defect and mod_first_fn is not None):
            ln_d, snip_d = module_shell_op_defect
            mod_first_fn.weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="incomplete_shell_separator",
                    line=ln_d,
                    snippet=snip_d,
                    detail="Module-level shell compound-operator definition omits newline (`\\n` / `\\r`), letting multi-line commands bypass allowlist or read-only classification",
                )
            )

        idx.imports_map[mod_name] = mod_imports

    if enable_ts and idx.files_scanned < max_files:
        from .ts_indexer import index_ts_files_into

        ts_budget = max(1, max_files - idx.files_scanned)
        idx.ts_files_scanned = index_ts_files_into(idx, max_files=ts_budget)

    return idx
