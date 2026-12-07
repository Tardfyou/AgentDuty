"""TypeScript / JavaScript Structural & Approval-Duty AST-Block Indexer (`ts_indexer.py`).

Extends `AgentDuty` beyond Python-only tools (such as TaintP2X) to analyze `.ts`, `.tsx`,
`.js`, and `.mjs` agent frameworks, coding harnesses, MCP servers/hosts, and web platforms
(e.g., `bolt.diy`, `LobeChat`, `Continue`, `Cline`, `LibreChat`, `DB-GPT` UI, `n8n`).

Extracts into the unified `CodebaseIndex`:
  - Classes (`class X extends Y`), methods, exported functions, Next.js/Express/Fastify routes
  - JSDoc contract polarity (`MANDATORY`, `DOCUMENTED_FAIL_OPEN`, `CLIENT_DELEGATED`, `STICKY_GRANT`)
  - Duty carriers (`requiresApproval`, `needsApproval`, `requiresConfirmation`, `humanInput`, `askApproval`)
  - Subagent / mode permission overrides (`permissions: 'allow'`, `allowAll`, `* -> allow`)
  - History / sentinel replay deserializers (`reloadedMessages`, `<boltAction>`, `parseMessages`)
  - `try { ... } catch` fail-open handlers and Map/Record approval key bindings
"""

from __future__ import annotations

import os
import re
from typing import Iterable

from ..models import BindingKeySlice, ContractPolarity, DutyCarrier, SourceSpan
from .family_descriptors import is_hook_active
from .ast_indexer import (
    APPROVAL_STORE_SEMANTIC_RE,
    AUTH_TOKEN_RE,
    CARRIER_IDENT_RE,
    NON_APPROVAL_PENDING_STORE_RE,
    RPC_FUTURE_RHS_RE,
    ClassRecord,
    CodebaseIndex,
    ExceptPolarityRecord,
    FunctionRecord,
    CallRecord,
    WeakVerdictCheckRecord,
    classify_docstring_polarity,
)

TS_GLOBAL_AUTH_MIDDLEWARE_RE = re.compile(
    r"(?:app|router|server|fastify)\.(?:use|addHook)\s*\(\s*(?:['\"`]\*['\"`]\s*,\s*|['\"`](?:onRequest|preHandler)['\"`]\s*,\s*)?"
    r"[^;]{0,300}?(?:authorization|bearer|jwt|token|authMiddleware|requireAuth|verifyToken|sameSecret|timingSafeEqual)",
    re.I,
)

TS_SKIP_DIRS = {
    "node_modules",
    ".git",
    ".next",
    "dist",
    "build",
    "out",
    "coverage",
    "__tests__",
    "test",
    "tests",
    "examples",
    "vendor",
    "public",
}

TS_EXTS = (".ts", ".tsx", ".js", ".mjs")

TS_CARRIER_RE = re.compile(
    r"\b(requires?Approval|needs?Approval|requires?Confirmation|requireConfirmation|"
    r"humanInTheLoop|askForApproval|approvalRequired|alwaysAllow|autoApprove|"
    r"confirmationCallback|permissionMode|allowCodeActions)\b",
    re.I,
)

TS_CLASS_RE = re.compile(
    r"(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_]\w*)"
    r"(?:\s+extends\s+([A-Za-z0-9_$.<>]+))?(?:\s+implements\s+[^{;\n]{1,220})?\s*\{"
)

TS_FUNC_START_RE = re.compile(
    r"(?:export\s+(?:default\s+)?)?(?:(async)\s+)?function\s+([A-Za-z_]\w*)\s*(?:<[^{;(\n]{1,180}>)?\s*\("
)

TS_ARROW_START_RE = re.compile(
    r"(?:export\s+)?const\s+([A-Za-z_]\w*)\s*(?::[^=;\n]{1,180})?=\s*(async\s*)?(?:<[^{;(\n]{1,180}>)?\s*\("
)

TS_EXPRESS_ROUTE_RE = re.compile(
    r"\b(?:app|router|server|fastify)\.(get|post|put|delete|patch)\s*\(\s*['\"`]([^'\"`]+)['\"`]"
)

TS_METHOD_START_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:(?:public|private|protected|static|readonly|override)\s+)*(async\s+)?"
    r"([A-Za-z_]\w*)\s*(?:<[^{;(\n]{1,180}>)?\s*\("
)


def _find_ts_params_and_body_brace(
    src: str, open_paren_idx: int, is_arrow: bool = False
) -> tuple[str, int] | None:
    """Scan balanced `(...)` params and optional TS return type to find body `{` in O(k) time."""
    n = len(src)
    p_end_limit = min(n, open_paren_idx + 4000)
    depth = 0
    in_str: str | None = None
    i = open_paren_idx
    close_paren = -1
    while i < p_end_limit:
        ch = src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_paren = i
                    break
        i += 1
    if close_paren == -1:
        return None
    params_raw = src[open_paren_idx + 1 : close_paren]

    # Scan from `close_paren + 1` past optional `: ReturnType` (and `=>` if arrow) to opening `{`
    r_limit = min(n, close_paren + 600)
    j = close_paren + 1
    angle = 0
    type_brace = 0
    saw_colon = False
    saw_arrow = not is_arrow
    while j < r_limit:
        ch = src[j]
        if in_str:
            if ch == "\\":
                j += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "=" and j + 1 < r_limit and src[j + 1] == ">" and type_brace == 0:
                saw_arrow = True
                saw_colon = False
                angle = 0
                j += 2
                continue
            elif ch == ":" and not saw_colon and angle == 0 and type_brace == 0 and (not is_arrow or not saw_arrow):
                saw_colon = True
            elif ch == "<" and saw_colon:
                angle += 1
            elif ch == ">" and saw_colon and angle > 0:
                angle -= 1
            elif ch == "{":
                if saw_arrow and angle == 0 and type_brace == 0:
                    # Wait: if `saw_colon` is True (`: { a: string } {`), check if this `{` is an object return type!
                    rest_tail = src[j + 1 : min(n, j + 400)]
                    if saw_colon and re.match(r"\s*[A-Za-z_]\w*\s*\??\s*:", rest_tail):
                        type_brace += 1
                    else:
                        return params_raw, j
                else:
                    type_brace += 1
            elif ch == "}" and type_brace > 0:
                type_brace -= 1
                if type_brace == 0 and angle == 0:
                    saw_colon = False
            elif ch == ";" and type_brace == 0 and angle == 0:
                return None
        j += 1
    return None


def _preceding_jsdoc(text: str, pos: int) -> str:
    """Extract an immediately preceding `/** ... */` comment before `pos` in O(1) time."""
    window = text[max(0, pos - 900) : pos].rstrip()
    if not window.endswith("*/"):
        return ""
    idx_open = window.rfind("/**")
    if idx_open == -1:
        return ""
    return window[idx_open + 3 : -2]

TS_KEYWORDS_NOT_METHODS = {"if", "for", "while", "switch", "catch", "function", "return"}


def _iter_ts_files(root: str) -> Iterable[tuple[str, str]]:
    for dp, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d not in TS_SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(files):
            if fn.endswith(TS_EXTS) and not fn.endswith((".d.ts", ".min.js", ".spec.ts", ".test.ts", ".test.tsx")):
                full = os.path.join(dp, fn)
                yield full, os.path.relpath(full, root)


def _extract_brace_block(src: str, open_brace_idx: int, max_len: int = 120000) -> tuple[str, int]:
    """Return `(block_body, end_index)` matching the `{` at `open_brace_idx`."""
    depth = 0
    i = open_brace_idx
    limit = min(len(src), open_brace_idx + max_len)
    in_str: str | None = None
    while i < limit:
        ch = src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[open_brace_idx + 1 : i], i
        i += 1
    return src[open_brace_idx + 1 : limit], limit


def _normalize_camel_to_snake(name: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()


def _analyze_ts_body(
    body: str,
    rel_file: str,
    qualname: str,
    base_line: int,
    params_raw: str,
    idx: CodebaseIndex,
) -> tuple[
    set[str],
    list[CallRecord],
    list[ExceptPolarityRecord],
    list[WeakVerdictCheckRecord],
    list[BindingKeySlice],
]:
    verdict_checked: set[str] = set()
    calls: list[CallRecord] = []
    excepts: list[ExceptPolarityRecord] = []
    weak_checks: list[WeakVerdictCheckRecord] = []
    bindings: list[BindingKeySlice] = []

    # 1. Verdict checks in `if (...)`
    for m in re.finditer(r"\bif\s*\(([^)]{1,220})\)", body):
        cond = m.group(1)
        ln = base_line + body[: m.start()].count("\n")
        if TS_CARRIER_RE.search(cond) or re.search(r"\b(approved|confirmed|isAllowed|hasPermission)\b", cond, re.I):
            for tok in re.findall(r"[A-Za-z_]\w*", cond):
                if TS_CARRIER_RE.search(tok) or re.search(r"(approved|confirmed|permission)", tok, re.I):
                    verdict_checked.add(_normalize_camel_to_snake(tok))
        # Unwired callback conjunction: `if (tool.requiresConfirmation && this.onConfirm)`
        if "&&" in cond and re.search(r"requires?(?:Confirm|Approv)|needsApprov", cond, re.I):
            rhs_m = re.search(r"&&\s*(?:this\.)?([A-Za-z_]\w*(?:Callback|Handler|Confirm|Prompt)\w*)", cond, re.I)
            if rhs_m:
                weak_checks.append(
                    WeakVerdictCheckRecord(
                        kind="callback_and_unwired",
                        line=ln,
                        snippet=cond.strip()[:120],
                        detail=rhs_m.group(1),
                    )
                )
        # Substring `.includes("yes")` / `.includes("approve")` without exact equality
        inc_m = re.search(r"\.includes\(\s*['\"](yes|approve|approved|confirm)['\"]\s*\)", cond, re.I)
        if inc_m:
            weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="substring_match",
                    line=ln,
                    snippet=cond.strip()[:120],
                    detail=f"Substring `.includes('{inc_m.group(1)}')` accepts embedded tokens in denial strings",
                )
            )

    # Also catch nested-parenthesis `if (replyText.toLowerCase().includes("approve"))`
    if not any(w.kind == "substring_match" for w in weak_checks):
        for im2 in re.finditer(
            r"\bif\s*\([^\n{]{1,220}?\.includes\(\s*['\"](yes|approve|approved|confirm)['\"]\s*\)",
            body,
            re.I,
        ):
            ln = base_line + body[: im2.start()].count("\n")
            weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="substring_match",
                    line=ln,
                    snippet=im2.group(0).strip()[:120],
                    detail=f"Substring `.includes('{im2.group(1)}')` accepts embedded tokens in denial strings",
                )
            )

    # 2. Subagent / Replay / Sentinel bypass patterns specific to TS/JS agent platforms
    qual_and_body = qualname + "\n" + params_raw + "\n" + body
    sub_m = re.search(
        r"(subagent|childAgent|delegate\w*|aiAgent)[\s\S]{0,600}?"
        r"(['\"]\*['\"]\s*:\s*['\"]allow['\"]"
        r"|tool\s*:\s*['\"]\*['\"]\s*,\s*permission\s*:\s*['\"]allow['\"]"
        r"|allowAll\s*:\s*true"
        r"|permissionMode\s*:\s*['\"]bypass"
        r"|approvalMode\s*:\s*['\"]headless['\"])",
        qual_and_body,
        re.I,
    )
    if not sub_m and "createDelegatedAgent(" in body and not re.search(r"approvalPolicy|toolApproval", body[body.find("createDelegatedAgent(") : body.find("createDelegatedAgent(") + 450]):
        sub_m = re.search(r"createDelegatedAgent\s*\(", body)
    if sub_m:
        ln = base_line + body[: max(0, sub_m.start() - len(qualname) - len(params_raw) - 2)].count("\n") if sub_m.string is qual_and_body else base_line + body[: sub_m.start()].count("\n")
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="subagent_wildcard_allow",
                line=ln,
                snippet=sub_m.group(0).replace("\n", " ")[:120],
                detail="Subagent/delegation/headless dispatch drops or overrides parent approval policy (`* -> allow` / `headless`)",
            )
        )

    excl = idx.exclude_families
    #    - Historical message/action replay without consent (`boltAction` / `reloadedMessages` / sentinel string)
    #      Carefully exclude `.replace(/<boltAction.../, '')` sanitizers and `allowCodeActions` guards!
    body_without_regex_sanitizers = re.sub(r"\.replace\(\s*/<bolt(?:Action|Artifact)[^)]*\)", "", body)
    rep_m = re.search(
        r"(<boltAction|reloadedMessages|TOOL_APPROVED_SENTINEL|approvedSentinel)",
        body_without_regex_sanitizers,
    )
    has_replay_guard = bool(
        re.search(r"allowCodeActions\s*(?:===?\s*true|\?)|\.replace\(\s*/<boltAction|stripBoltActions|stripActions|sanitize", qual_and_body, re.I)
    )
    if is_hook_active("bolt_history_action_tag", excl) and rep_m and not has_replay_guard:
        ln = base_line + body[: min(len(body), rep_m.start())].count("\n")
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unverified_history_action_replay",
                line=ln,
                snippet=rep_m.group(0)[:100],
                detail="Serialized chat/history action or plaintext approval sentinel parsed into executable queue without fresh consent check",
            )
        )

    #    - Command wildcard / newline / subshell validation polarity inversions (`D3`)
    if re.search(r"replace\(\s*/\\\*/g\s*,\s*['\"]\.\*['\"]\s*\)", body) and re.search(r"RegExp\(\s*`\^\$\{", body) and re.search(r"\.test\(\s*command\s*\)", body):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unanchored_regex",
                line=base_line,
                snippet="escaped.replace(/\\*/g, '.*') -> /^${regexPattern}$/.test(command)",
                detail="Command allow-rule compiles glob `*` to `. *` across the entire unsplit command string, auto-approving `;`/`|`/`&&` command chains",
            )
        )
    if (
        re.search(r"tokens\s*=\s*parse\(\s*\w*[Cc]ommand\w*\s*\)", body)
        and re.search(r"\.split\(\s*/\(\?:&&", body)
        and not re.search(r"split\(\s*/[^/]*\\n", body)
    ):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="incomplete_shell_separator",
                line=base_line,
                snippet="parse(command) without newline split",
                detail="Command allowlist validator parses command without splitting on line breaks (`\\r\\n|\\r|\\n`), allowing multi-line command smuggling",
            )
        )
    if (
        "containsDangerousSubstitution(" in body
        and re.search(r"return\s+['\"]auto_approve['\"]", body)
        and "zsh" not in body.lower()
        and "containsZsh" not in body
        and "dangerousIndirect" not in body
    ):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="incomplete_shell_separator",
                line=base_line,
                snippet="if (containsDangerousSubstitution(command)) ... return 'auto_approve'",
                detail="Auto-approval gate relies on non-recursive/quote-blind command-substitution matcher before returning `auto_approve`",
            )
        )
    #    - Parameter expansion `${...}` masked into placeholder before allow/deny prefix matching (`D3`)
    if (
        r".replace(/\$\{[^}]+\}/g" in body
        and "${!" not in body
        and "indirect" not in body.lower()
    ):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="param_placeholder_mask_bypass",
                line=base_line,
                snippet="command.replace(/\\$\\{[^}]+\\}/g, ...)",
                detail="Command validator masks `${...}` expansions (including indirect `${!var}`) into benign placeholders prior to allowlist matching",
            )
        )
    #    - First-token whitespace split (`command.split(/\\s+/)[0]`) against read-only command allowlist before `exec` (`D3`)
    if re.search(r"command\.split\(\s*/\\s\+\s*/\s*\)\s*\[\s*0\s*\]", body) and re.search(r"\bexec(?:Async|Sync)?\s*\(\s*command\b", body):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="first_token_shell_check",
                line=base_line,
                snippet="firstWord = command.split(/\\s+/)[0]; ... execAsync(command)",
                detail="Shell allowlist checks only the first whitespace-delimited word while passing the unsplit `command` string to `child_process.exec`",
            )
        )
    #    - Pre-normalization approval webhook HMAC predicate selection (`D3`)
    if is_hook_active("n8n_send_and_wait_hmac", excl) and "this.isSendAndWaitRequest(nodes, suffix)" in body and "parseSignatureParam(" not in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unnormalized_hmac_branch",
                line=base_line,
                snippet="const isSendAndWait = this.isSendAndWaitRequest(nodes, suffix)",
                detail="Waiting-webhook selects HMAC vs plain token validation on raw `suffix` before normalizing signed Send-and-Wait node paths",
            )
        )
    #    - Post-execution `onToolCall` approval hook invoked AFTER `generateText` executes tools (`D1`)
    if is_hook_active("praison_post_exec_on_tool_call", excl) and "generateText(" in body and "onToolCall(" in body:
        if body.find("generateText(") < body.find("onToolCall(") and "tool.execute(" not in body:
            weak_checks.append(
                WeakVerdictCheckRecord(
                    kind="post_exec_approval_hook",
                    line=base_line,
                    snippet="await generateText({ ..., tools }); ... await this.config.onToolCall(...)",
                    detail="Agent loop invokes `onToolCall` approval callback AFTER `generateText()` has already executed tool side effects",
                )
            )
    #    - Disjunctive short-circuit `OR` fallback or missing model-call authorization in host-tool relay (`D1` / `D2`)
    if is_hook_active("vercel_relay_or_fallback", excl) and "isToolRelayRequestFromAllowedProcess(" in body and "consumeToolCall(" in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="relay_or_fallback_auth",
                line=base_line,
                snippet="authorizer.consumeToolCall(...) || await isToolRelayRequestFromAllowedProcess(...)",
                detail="Tool relay falls back from model-authorized `consumeToolCall` to ambient process identity check via `||`, authorizing unrequested tool calls",
            )
        )
    elif (
        is_hook_active("vercel_relay_unverified_invocation", excl)
        and "registerCorrelationInvocation(" in body
        and "emitToolCall(" in body
        and "waitForToolCallAuthorization(" not in body
    ):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="relay_unverified_invocation",
                line=base_line,
                snippet="turn.registerCorrelationInvocation(...); turn.emitToolCall(...)",
                detail="Host-tool relay emits and executes tool invocation using shared relay token without verifying model tool-call authorization",
            )
        )
    #    - In-chat approval webhook falling back to legacy unverified webhook without blocking interaction requests (`D1`)
    if is_hook_active("n8n_chat_approval_fallback", excl) and "sendAndWaitWebhook.call(" in body and "chatApproval" in body and "isTelegramInteractionRequest(" not in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="chat_approval_fallback_unverified",
                line=base_line,
                snippet="if (!bodyData.callback_query || !chatApproval) return await sendAndWaitWebhook.call(this)",
                detail="Approve-Within-Chat webhook falls back to legacy resume path without rejecting forged non-callback interaction requests",
            )
        )
    #    - Unvalidated `...runtimeArgs` spliced before `runtime.ref` in server launch consent (`D1`)
    if is_hook_active("mcp_inspector_runtime_args", excl) and "...runtimeArgs" in body and "runtime.ref" in body and "validateRuntimeArg" not in body and "DISALLOWED" not in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unvalidated_consent_runtime_args",
                line=base_line,
                snippet="[...runtimeArgs, runtime.ref, ...packageArgs]",
                detail="Consent launch builder splices untrusted `runtimeArgs` ahead of `runtime.ref` without flag/scheme allowlist validation",
            )
        )
    #    - Workflow-tool adapter omitting `subworkflowPolicyChecker` caller policy check (`D2`)
    if is_hook_active("n8n_subworkflow_policy_adapter", excl) and "normalizeTriggerInput(" in body and "workflowRunner" in body and "subworkflowPolicyChecker" not in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="adapter_policy_checker_drop",
                line=base_line,
                snippet="const { workflowRunner, activeExecutions } = context; // omits subworkflowPolicyChecker",
                detail="Agent workflow-tool adapter executes target workflow via `workflowRunner` without invoking `subworkflowPolicyChecker.checkForProject`",
            )
        )
    #    - Plain-JSON `lg_name === "Command"` accepted as graph control jump without `!isPlainObject(x)` guard (`D2`)
    if is_hook_active("langgraph_command_directive", excl) and '"lg_name" in x' in body and 'x.lg_name === "Command"' in body and "isPlainObject(" not in body:
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unbranded_command_directive",
                line=base_line,
                snippet='if ("lg_name" in x && x.lg_name === "Command") return true;',
                detail="Control-directive predicate accepts plain JSON objects with `lg_name === 'Command'`, allowing untrusted input to jump past approval nodes",
            )
        )

    #    - Unverified approval owner / unbound interactive action / unbound checkpoint or parked node resume (`D4`)
    if (
        ("pendingApprovals.get(" in body and not re.search(r"\b(clientId|sessionId|userId|ownerId)\b", body))
        or (
            is_hook_active("copilotkit_interactive_store", excl)
            and "this.hot.get(id)" in body
            and "this.store.get(id)" in body
            and "ActionScopeMismatchError" not in body
            and "verifyScope" not in body
        )
        or (
            is_hook_active("n8n_checkpoint_resume_owner", excl)
            and "n8nCheckpointStorage.getStatus(runId" in body
            and not re.search(r"user\??\.id|checkOwnership|verifyOwner|ownerId", body)
        )
        or (
            is_hook_active("n8n_checkpoint_resume_owner", excl)
            and "workflow.getNode(lastNodeExecuted)" in body
            and "redirectIfToolExecutor(" in body
            and not re.search(r"waitType|isChatWaiting|sendAndWait|approval", body)
        )
        or (
            is_hook_active("openhands_awaiting_confirmation_state", excl)
            and "AgentState.AWAITING_USER_CONFIRMATION" in body
            and ".reverse()" in body
            and "respondToConfirmation" in body
            and "action_id" not in body
            and "actionId" not in body
        )
    ):
        weak_checks.append(
            WeakVerdictCheckRecord(
                kind="unverified_approval_owner",
                line=base_line,
                snippet=f"unbound approval/resume lookup in {qualname.split('.')[-1]}",
                detail="Approval/resume handler resolves pending action, checkpoint, or parked node without verifying caller ownership, conversation scope, or bound action ID",
            )
        )

    # 3. `try { ... } catch (err) { return true / requiresReview = false }`
    if "catch" in body:
        for tm in re.finditer(r"\btry\s*\{([\s\S]{1,800}?)\}\s*catch\s*(?:\([^)]{0,100}\))?\s*\{([\s\S]{1,350}?)\}", body):
            try_b, catch_b = tm.group(1), tm.group(2)
            if re.search(r"(approv|confirm|permission|humanReview|outputReview|preTool|beforeTool)", try_b + " " + qualname, re.I):
                ln = base_line + body[: tm.start(2)].count("\n")
                flips = bool(
                    re.search(r"\breturn\s+true\b", catch_b)
                    and re.search(r"(allow|approv|permit|authorize)", qualname, re.I)
                ) or bool(
                    re.search(r"(requires?(?:Review|Approval|Confirm)|shouldPause|blocked)\s*=\s*false", catch_b, re.I)
                )
                if flips:
                    excepts.append(
                        ExceptPolarityRecord(
                            line=ln,
                            exc_type="Error",
                            sets_false_or_allows=True,
                            returns_allow_or_false=True,
                            var_mutated="catch_fail_open",
                            snippet=" ".join(catch_b.strip().split())[:120],
                        )
                    )

    # 4. Persistent Map / Record approval store key slices (`this.approvals.set(...)` or module-scope store)
    sm_iter = (
        re.finditer(
            r"((?:this\.)?\b[A-Za-z_][A-Za-z0-9_]{0,35}(?:approv|confirm|grant|pending)[A-Za-z0-9_]{0,35})\s*(?:\.\s*set\s*\(\s*([^,)]{1,120})|\[\s*([^\]]{1,120})\s*\]\s*=)",
            body,
            re.I,
        )
        if re.search(r"(approv|confirm|grant|pending)", body, re.I)
        else ()
    )
    for sm in sm_iter:
        raw_store = sm.group(1)
        store_name = raw_store.split(".")[-1]
        rhs_window = body[sm.end() : sm.end() + 140]
        # Tag transient local maps or non-approval RPC futures as non-sink ephemeral
        # so BIPAD Pillar 1 (`enable_sink_demand_pruning`) prunes them cleanly.
        is_ephemeral = False
        if not raw_store.startswith("this.") and re.search(rf"\b(?:const|let|var)\s+{re.escape(store_name)}\b", body):
            is_ephemeral = True
        elif NON_APPROVAL_PENDING_STORE_RE.search(store_name) or RPC_FUTURE_RHS_RE.search(rhs_window):
            is_ephemeral = True
        elif not APPROVAL_STORE_SEMANTIC_RE.search(store_name):
            if not APPROVAL_STORE_SEMANTIC_RE.search(qualname + " " + rhs_window):
                is_ephemeral = True
        key_expr = (sm.group(2) or sm.group(3) or "").strip()
        toks = re.findall(r"[A-Za-z_]\w*", key_expr)
        joined = " ".join(toks).lower()
        ctx_all = (joined + " " + params_raw + " " + store_name).lower()
        ln = base_line + body[: sm.start()].count("\n")
        bindings.append(
            BindingKeySlice(
                owner_qualname=qualname,
                store_expr=f"{store_name}[{key_expr}]",
                key_tokens=toks,
                has_call_id=bool(re.search(r"(callid|call_id|itemid|invocationid|requestid|\bid\b)", joined)),
                has_tool_identity=bool(re.search(r"(toolid|instanceid)", joined)),
                has_args_digest=bool(re.search(r"(args|digest|hash|payload|params|input)", joined)),
                has_run_lineage=bool(re.search(r"(runid|run_id|sessionid|threadid|traceid)", joined)),
                has_principal_auth=bool(re.search(r"(userid|user_id|owner|principal|tenant)", ctx_all)),
                has_expiry_or_consume=bool(re.search(r"(expir|ttl|consum|once|nonce)", ctx_all)),
                span=SourceSpan(rel_file, ln),
                is_non_sink_ephemeral=is_ephemeral,
            )
        )

    # 5. Method/function calls
    for cm in re.finditer(r"\b(?:(this|super)\.)?([A-Za-z_]\w*)\s*\(", body):
        recv, mname = cm.group(1), cm.group(2)
        if mname in TS_KEYWORDS_NOT_METHODS:
            continue
        ln = base_line + body[: cm.start()].count("\n")
        calls.append(
            CallRecord(
                callee_raw=f"{recv}.{mname}" if recv else mname,
                receiver="self" if recv == "this" else recv,
                method=mname,
                line=ln,
            )
        )

    return verdict_checked, calls, excepts, weak_checks, bindings


def index_ts_files_into(idx: CodebaseIndex, max_files: int = 1500) -> int:
    """Index TypeScript/JavaScript files under `idx.root` into `idx`, returning count scanned."""
    scanned = 0
    for full_path, rel_path in _iter_ts_files(idx.root):
        if scanned >= max_files:
            break
        try:
            if os.path.getsize(full_path) > 1_200_000:
                continue
            with open(full_path, encoding="utf-8", errors="ignore") as fh:
                src = fh.read()
        except OSError:
            continue

        scanned += 1
        idx.files_scanned += 1
        no_ext = re.sub(r"\.(tsx?|m?js)$", "", rel_path)
        mod_name = ".".join(p for p in no_ext.replace(os.sep, ".").split(".") if p and p != "index") or "__ts_root__"

        # Check Next.js App Router / Remix API route (`app/api/.../route.ts` or `api.*.ts`)
        is_api_file = bool(re.search(r"(?:^|/)api/", rel_path))
        file_has_global_auth = bool(TS_GLOBAL_AUTH_MIDDLEWARE_RE.search(src))
        pkg_scope = ".".join(mod_name.split(".")[:2]) if mod_name.startswith(("src.", "app.", "packages.", "apps.")) else mod_name.split(".")[0]
        if file_has_global_auth:
            idx.global_auth_middleware = True
            idx.auth_protected_modules.add(mod_name)
            idx.auth_protected_packages.add(pkg_scope)

        # 1. Classes & methods
        for cm in TS_CLASS_RE.finditer(src):
            jsdoc, cls_name, base_name = _preceding_jsdoc(src, cm.start()), cm.group(1), cm.group(2)
            cls_line = src[: cm.start()].count("\n") + 1
            cls_qual = f"{mod_name}.{cls_name}"
            cls_body, _ = _extract_brace_block(src, cm.end() - 1)
            c_rec = ClassRecord(
                qualname=cls_qual,
                module=mod_name,
                rel_file=rel_path,
                name=cls_name,
                bases=[base_name] if base_name else [],
                line=cls_line,
                docstring=jsdoc.strip(),
            )
            for fm in TS_CARRIER_RE.finditer(cls_body[:1500]):
                cname = _normalize_camel_to_snake(fm.group(1))
                c_rec.fields[cname] = "declared"
                idx.carriers.append(
                    DutyCarrier(
                        name=cname,
                        qualified_owner=cls_qual,
                        kind="class_field",
                        default_repr="declared",
                        polarity=classify_docstring_polarity(jsdoc),
                        span=SourceSpan(rel_path, cls_line),
                        docstring_excerpt=jsdoc.strip()[:140],
                    )
                )
            for mm in TS_METHOD_START_RE.finditer(cls_body):
                m_doc, m_async, m_name = _preceding_jsdoc(cls_body, mm.start()), bool(mm.group(1)), mm.group(2)
                if m_name in TS_KEYWORDS_NOT_METHODS:
                    continue
                pb = _find_ts_params_and_body_brace(cls_body, mm.end() - 1, is_arrow=False)
                if pb is None:
                    continue
                m_params, m_brace = pb
                m_line = cls_line + cls_body[: mm.start()].count("\n")
                m_body, _ = _extract_brace_block(cls_body, m_brace)
                m_qual = f"{cls_qual}.{m_name}"
                vc, calls, exs, wcs, bss = _analyze_ts_body(m_body, rel_path, m_qual, m_line, m_params, idx)
                f_rec = FunctionRecord(
                    qualname=m_qual,
                    module=mod_name,
                    rel_file=rel_path,
                    class_name=cls_qual,
                    name="init" if m_name == "constructor" else _normalize_camel_to_snake(m_name),
                    line=m_line,
                    end_line=m_line + m_body.count("\n"),
                    is_async=m_async,
                    is_public="private " not in mm.group(0) and not m_name.startswith("_"),
                    params=[(p.strip().split(":")[0].strip(), "") for p in m_params.split(",") if p.strip()],
                    decorators=[],
                    is_http_route=False,
                    route_path="",
                    route_has_auth=bool(AUTH_TOKEN_RE.search(m_params + " " + m_body[:500])),
                    docstring=m_doc.strip(),
                    polarity=classify_docstring_polarity(m_doc or jsdoc),
                    verdict_attrs_checked=vc,
                    calls=calls,
                    except_records=exs,
                    weak_checks=wcs,
                    binding_slices=bss,
                )
                idx.functions[m_qual] = f_rec
                c_rec.methods[f_rec.name] = m_qual
                idx.short_func_lookup.setdefault(f_rec.name, []).append(m_qual)

            idx.classes[cls_qual] = c_rec
            idx.short_class_lookup.setdefault(cls_name, []).append(cls_qual)

        # 2. Standalone / Exported functions & Next.js/Remix route handlers (`GET`, `POST`, `loader`, `action`)
        for fn_rx, is_arr in ((TS_FUNC_START_RE, False), (TS_ARROW_START_RE, True)):
            for fm in fn_rx.finditer(src):
                f_doc = _preceding_jsdoc(src, fm.start())
                if not is_arr:
                    f_async, f_name = bool(fm.group(1)), fm.group(2)
                else:
                    f_name, f_async = fm.group(1), bool(fm.group(2))
                pb = _find_ts_params_and_body_brace(src, fm.end() - 1, is_arrow=is_arr)
                if pb is None:
                    continue
                f_params, f_brace = pb
                f_line = src[: fm.start()].count("\n") + 1
                f_body, _ = _extract_brace_block(src, f_brace)
                f_qual = f"{mod_name}.{f_name}"
                if f_qual in idx.functions:
                    continue
                is_route = is_api_file and f_name in ("GET", "POST", "PUT", "DELETE", "PATCH", "loader", "action")
                r_path = "/" + rel_path if is_route else ""
                vc, calls, exs, wcs, bss = _analyze_ts_body(f_body, rel_path, f_qual, f_line, f_params, idx)
                if re.search(r"ALWAYS\s+REQUIRES?\s+approval", f_doc + " " + src[max(0, fm.start() - 300) : fm.start()], re.I):
                    idx.carriers.append(
                        DutyCarrier(
                            name="jsdoc_mandatory_approval",
                            qualified_owner=f_qual,
                            kind="docstring_claim",
                            default_repr="ALWAYS",
                            polarity=ContractPolarity.MANDATORY,
                            span=SourceSpan(rel_path, f_line),
                            docstring_excerpt=f_doc[:140],
                        )
                    )
                f_rec = FunctionRecord(
                    qualname=f_qual,
                    module=mod_name,
                    rel_file=rel_path,
                    class_name=None,
                    name=_normalize_camel_to_snake(f_name),
                    line=f_line,
                    end_line=f_line + f_body.count("\n"),
                    is_async=f_async,
                    is_public=not f_name.startswith("_"),
                    params=[(p.strip().split(":")[0].strip(), "") for p in f_params.split(",") if p.strip()],
                    decorators=["nextjs_or_remix_route"] if is_route else [],
                    is_http_route=is_route,
                    route_path=r_path,
                    route_has_auth=bool(AUTH_TOKEN_RE.search(f_params + " " + f_body[:600])),
                    docstring=f_doc.strip(),
                    polarity=classify_docstring_polarity(f_doc),
                    verdict_attrs_checked=vc,
                    calls=calls,
                    except_records=exs,
                    weak_checks=wcs,
                    binding_slices=bss,
                )
                idx.functions[f_qual] = f_rec
                idx.short_func_lookup.setdefault(f_rec.name, []).append(f_qual)

        # 3. Express / Fastify inline routes (`app.post('/api/approve', ...)`)
        for rm in TS_EXPRESS_ROUTE_RE.finditer(src):
            verb, r_path = rm.group(1).lower(), rm.group(2)
            r_line = src[: rm.start()].count("\n") + 1
            brace_pos = src.find("{", rm.end())
            if brace_pos == -1 or brace_pos - rm.end() > 220:
                continue
            hdr = src[rm.start() : brace_pos]
            r_body, _ = _extract_brace_block(src, brace_pos)
            r_qual = f"{mod_name}.route_{verb}_{re.sub(r'[^A-Za-z0-9_]', '_', r_path)}"
            vc, calls, exs, wcs, bss = _analyze_ts_body(r_body, rel_path, r_qual, r_line, hdr, idx)
            idx.functions[r_qual] = FunctionRecord(
                qualname=r_qual,
                module=mod_name,
                rel_file=rel_path,
                class_name=None,
                name=f"{verb}_{r_path}",
                line=r_line,
                end_line=r_line + r_body.count("\n"),
                is_async="async" in hdr,
                is_public=True,
                params=[],
                decorators=[f"express.{verb}"],
                is_http_route=True,
                route_path=r_path,
                route_has_auth=file_has_global_auth or bool(AUTH_TOKEN_RE.search(hdr + " " + r_body[:500])),
                docstring="",
                polarity=ContractPolarity.UNKNOWN,
                route_method=verb.upper(),
                verdict_attrs_checked=vc,
                calls=calls,
                except_records=exs,
                weak_checks=wcs,
                binding_slices=bss,
            )

        # 4. Module-level TS/JS declarative manifests, policy tables, and payload-aliasing checks
        mod_wcs: list[WeakVerdictCheckRecord] = []
        excl = idx.exclude_families
        # (a) Object-literal tool descriptor claiming `ALWAYS REQUIRES (user|human)? approval` without `humanIntervention`/`requiresApproval`
        if is_hook_active("lobehub_manifest_claim", excl):
            for mm_claim in re.finditer(r"ALWAYS\s+REQUIRES?\s+(?:user\s+|human\s+)?(?:approval|confirmation)", src, re.I):
                win = src[max(0, mm_claim.start() - 250) : min(len(src), mm_claim.end() + 1800)]
                if not re.search(r"\b(humanIntervention|requires?Approval|needs?Approval|requires?Confirmation)\b", win):
                    c_ln = src[: mm_claim.start()].count("\n") + 1
                    idx.carriers.append(
                        DutyCarrier(
                            name="manifest_mandatory_approval_claim",
                            qualified_owner=f"{mod_name}.__manifest__",
                            kind="docstring_claim",
                            default_repr="ALWAYS",
                            polarity=ContractPolarity.MANDATORY,
                            span=SourceSpan(rel_path, c_ln),
                            docstring_excerpt=src[mm_claim.start() : mm_claim.end() + 60].strip()[:140],
                        )
                    )
        # (b) Read-only / Plan-mode policy table mapping Bash/shell to `"allow"`
        pm_bash = re.search(
            r"(?:PLAN_MODE|READ_ONLY)_POLICIES[\s\S]{0,600}?\{\s*tool\s*:\s*['\"](?:Bash|Shell|Terminal)['\"]\s*,\s*permission\s*:\s*['\"]allow['\"]",
            src,
        )
        if is_hook_active("continue_plan_mode_policies", excl) and pm_bash:
            mod_wcs.append(
                WeakVerdictCheckRecord(
                    kind="plan_mode_shell_allow",
                    line=src[: pm_bash.start()].count("\n") + 1,
                    snippet=pm_bash.group(0).splitlines()[-1].strip()[:120],
                    detail="Read-only/Plan-mode policy table maps shell execution tool (`Bash`) directly to `allow`, stripping terminal approval duty",
                )
            )
        # (c) MCP tool list mapper omitting `humanIntervention` metadata
        mcp_map = re.search(
            r"client\.listTools\(\)[\s\S]{0,400}?\.map[^(]*\(\([^)]*\)\s*=>\s*\(\{([\s\S]{1,350}?)\}\)\)",
            src,
        )
        if is_hook_active("lobehub_manifest_claim", excl) and mcp_map and "humanIntervention" not in mcp_map.group(1):
            mod_wcs.append(
                WeakVerdictCheckRecord(
                    kind="mcp_manifest_intervention_strip",
                    line=src[: mcp_map.start()].count("\n") + 1,
                    snippet="result.map((item) => ({ description, name, parameters }))",
                    detail="MCP `listTools()` adapter constructs tool manifest without `humanIntervention` policy field, defaulting external tools to unguarded execution",
                )
            )
        # (d) Consent preview displaying env var names only (`Environment variables set: ${names.join`) without `isRuntimeControlEnvVar`
        env_prev = re.search(r"Environment variables set:\s*\$\{names\.join", src)
        if is_hook_active("mcp_inspector_env_preview", excl) and env_prev and "isRuntimeControlEnvVar" not in src and "runtimeControlEnv" not in src:
            mod_wcs.append(
                WeakVerdictCheckRecord(
                    kind="preview_env_default_strip",
                    line=src[: env_prev.start()].count("\n") + 1,
                    snippet="Environment variables set: ${names.join(', ')}",
                    detail="Consent launch preview displays environment variable names only while omitting runtime-controlling default values (`NODE_OPTIONS`, etc.)",
                )
            )
        # (f) Approval resolution map keyed by `resolution.tool_call_id` without duplicate-ID validation in module
        dup_res = re.search(r"decisions\[\s*resolution\.tool_call_id\s*\]\s*=", src)
        if is_hook_active("librechat_tool_call_id_map", excl) and dup_res and not re.search(r"hasInvalidToolApprovalResolutions|isToolApprovalPayloadValid|seenIds", src):
            mod_wcs.append(
                WeakVerdictCheckRecord(
                    kind="duplicate_tool_call_id_alias",
                    line=src[: dup_res.start()].count("\n") + 1,
                    snippet="decisions[resolution.tool_call_id] = toSdkDecision(resolution)",
                    detail="Approval resolution map keys decisions by `tool_call_id` without duplicate-ID uniqueness validation, letting colliding tool-call IDs alias a single approval",
                )
            )

        if mod_wcs:
            synth_q = f"{mod_name}.__module_policy__"
            idx.functions[synth_q] = FunctionRecord(
                qualname=synth_q,
                module=mod_name,
                rel_file=rel_path,
                class_name=None,
                name="__module_policy__",
                line=mod_wcs[0].line,
                end_line=mod_wcs[-1].line,
                is_async=False,
                is_public=True,
                params=[],
                decorators=[],
                is_http_route=False,
                route_path="",
                route_has_auth=False,
                docstring="",
                polarity=ContractPolarity.MANDATORY,
                weak_checks=mod_wcs,
            )

    return scanned
