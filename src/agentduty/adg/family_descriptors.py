"""Declarative per-family surface-token and protocol-hook descriptors (`family_descriptors.py`).

Isolates all framework-family-specific surface identifiers and custom control/resume hook
descriptors across the 8 AI Agent & MCP ecosystem families (`F1`–`F8`) so that:
  1. Onboarding a new framework family requires adding a declarative `FamilyDescriptor` entry
     with zero modifications to the core `IVFG` builder or `BIPAD` product-lattice solver; and
  2. True 8-fold Leave-One-Family-Out (`LOFO`) cross-validation (`exclude_families={fid}`)
     cleanly disables BOTH the held-out family's surface tokens AND all of its custom protocol,
     manifest, checkpoint, and relay hook descriptors while keeping the generic `D1`–`D4` core
     and the remaining 7 families active.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FamilyDescriptor:
    family_id: str
    display_name: str
    repos: frozenset[str]
    py_carrier_tokens: tuple[str, ...]
    ts_carrier_tokens: tuple[str, ...]
    guard_tokens: tuple[str, ...]
    specific_tokens: tuple[str, ...]
    hook_descriptors: tuple[str, ...]
    declarative_loc: int
    core_solver_loc: int = 0


FAMILY_DESCRIPTORS: tuple[FamilyDescriptor, ...] = (
    FamilyDescriptor(
        family_id="F1_LangChain_LangGraph",
        display_name="LangChain / LangGraph (Py & TS)",
        repos=frozenset({
            "langchain-ai/langchain",
            "langchain-ai/deepagents",
            "langchain-ai/langgraphjs",
        }),
        py_carrier_tokens=("interrupt_before", "interrupt_on"),
        ts_carrier_tokens=("humanInTheLoop",),
        guard_tokens=("hitl",),
        specific_tokens=("interrupt_before", "interrupt_on", "humanintheloop"),
        hook_descriptors=(
            "langchain_jump_to",
            "deepagents_fs_interrupt",
            "langgraph_command_directive",
        ),
        declarative_loc=8,
    ),
    FamilyDescriptor(
        family_id="F2_Google_ADK",
        display_name="Google ADK",
        repos=frozenset({"google/adk-python"}),
        py_carrier_tokens=(
            "tool_confirmation",
            "require_confirmation",
            "check_require_confirmation",
            "apply_confirmation_gate",
        ),
        ts_carrier_tokens=("requireConfirmation",),
        guard_tokens=(),
        specific_tokens=(
            "tool_confirmation",
            "require_confirmation",
            "apply_confirmation_gate",
        ),
        hook_descriptors=(),
        declarative_loc=5,
    ),
    FamilyDescriptor(
        family_id="F3_OpenAI_Vercel_Agents",
        display_name="OpenAI Agents & Vercel AI SDK",
        repos=frozenset({
            "openai/openai-agents-python",
            "vercel/ai",
        }),
        py_carrier_tokens=("needs_approval",),
        ts_carrier_tokens=("needsApproval",),
        guard_tokens=(),
        specific_tokens=("needs_approval", "needsapproval"),
        hook_descriptors=(
            "vercel_relay_or_fallback",
            "vercel_relay_unverified_invocation",
        ),
        declarative_loc=7,
    ),
    FamilyDescriptor(
        family_id="F4_PydanticAI",
        display_name="PydanticAI",
        repos=frozenset({"pydantic/pydantic-ai"}),
        py_carrier_tokens=("requires_approval",),
        ts_carrier_tokens=("requiresApproval", "approvalRequired"),
        guard_tokens=(),
        specific_tokens=("requires_approval", "approvalrequired"),
        hook_descriptors=(),
        declarative_loc=5,
    ),
    FamilyDescriptor(
        family_id="F5_Workflow_Agent_SDKs",
        display_name="Agno / PraisonAI / AgentScope",
        repos=frozenset({
            "agno-agi/agno",
            "MervinPraison/PraisonAI",
            "agentscope-ai/agentscope",
        }),
        py_carrier_tokens=(
            "requires_confirmation",
            "confirmation_callback",
            "requires_output_review",
            "human_review",
        ),
        ts_carrier_tokens=("requiresConfirmation", "confirmationCallback"),
        guard_tokens=("output_review", "human_review"),
        specific_tokens=(
            "requires_confirmation",
            "confirmation_callback",
            "requires_output_review",
            "human_review",
        ),
        hook_descriptors=(
            "praison_recipe_manifest",
            "praison_post_exec_on_tool_call",
        ),
        declarative_loc=8,
    ),
    FamilyDescriptor(
        family_id="F6_Coding_Harnesses",
        display_name="Roo-Code / Continue / Cline / gptme / OpenHands",
        repos=frozenset({
            "RooCodeInc/Roo-Code",
            "continuedev/continue",
            "cline/cline",
            "gptme/gptme",
            "OpenHands/software-agent-sdk",
            "OpenHands/OpenHands",
        }),
        py_carrier_tokens=("permission_mode",),
        ts_carrier_tokens=("askForApproval", "alwaysAllow", "permissionMode"),
        guard_tokens=("pre_tool_hook", "before_tool"),
        specific_tokens=(
            "askforapproval",
            "alwaysallow",
            "permissionmode",
            "permission_mode",
            "pre_tool_hook",
        ),
        hook_descriptors=(
            "continue_plan_mode_policies",
            "gptme_bg_command_hook",
            "openhands_awaiting_confirmation_state",
        ),
        declarative_loc=9,
    ),
    FamilyDescriptor(
        family_id="F7_MCP_Servers_Gateways",
        display_name="FastMCP & MCP Servers / Gateways",
        repos=frozenset({
            "PrefectHQ/fastmcp",
            "modelcontextprotocol/inspector",
            "alexander-zuev/supabase-mcp-server",
            "Pimzino/spec-workflow-mcp",
            "lastmile-ai/mcp-agent",
            "aws/agent-toolkit-for-aws",
        }),
        py_carrier_tokens=("awaiting_confirmations", "auto_approve"),
        ts_carrier_tokens=("autoApprove",),
        guard_tokens=(),
        specific_tokens=("awaiting_confirmations", "auto_approve", "autoapprove"),
        hook_descriptors=(
            "fastmcp_session_transform_gate",
            "mcp_inspector_env_preview",
            "mcp_inspector_runtime_args",
        ),
        declarative_loc=8,
    ),
    FamilyDescriptor(
        family_id="F8_Enterprise_Agent_Platforms",
        display_name="AG2 / n8n / LobeHub / AutoGPT / Bisheng / Dify / DB-GPT / LibreChat / bolt.diy / OpenWebUI / CopilotKit / NeMo",
        repos=frozenset({
            "ag2ai/ag2",
            "n8n-io/n8n",
            "lobehub/lobehub",
            "Significant-Gravitas/AutoGPT",
            "dataelement/bisheng",
            "eosphoros-ai/DB-GPT",
            "stackblitz-labs/bolt.diy",
            "langgenius/dify",
            "LibreChat-AI/LibreChat",
            "open-webui/open-webui",
            "CopilotKit/CopilotKit",
            "NVIDIA-NeMo/Guardrails",
        }),
        py_carrier_tokens=(
            "human_input",
            "approval_func",
            "always_approve",
            "enable_trust",
            "allow_terminal",
        ),
        ts_carrier_tokens=("allowCodeActions",),
        guard_tokens=(),
        specific_tokens=(
            "allowcodeactions",
            "enable_trust",
            "always_approve",
            "approval_func",
            "human_input",
            "allow_terminal",
        ),
        hook_descriptors=(
            "ag2_allow_kinds_escalation",
            "ag2_terminal_capability_gate",
            "bolt_history_action_tag",
            "n8n_send_and_wait_hmac",
            "n8n_chat_approval_fallback",
            "n8n_subworkflow_policy_adapter",
            "n8n_checkpoint_resume_owner",
            "lobehub_manifest_claim",
            "librechat_tool_call_id_map",
            "openwebui_code_exec_route",
            "nemo_aborted_rail_fallback",
            "copilotkit_interactive_store",
            "bisheng_ws_chat_bind",
        ),
        declarative_loc=18,
    ),
)

FAMILY_BY_ID: dict[str, FamilyDescriptor] = {f.family_id: f for f in FAMILY_DESCRIPTORS}
HOOK_TO_FAMILY: dict[str, str] = {
    h: f.family_id for f in FAMILY_DESCRIPTORS for h in f.hook_descriptors
}


def is_hook_active(hook_name: str, exclude_families: frozenset[str] = frozenset()) -> bool:
    """Return False when `hook_name` belongs to a family currently held out in `exclude_families`."""
    if not exclude_families:
        return True
    owner = HOOK_TO_FAMILY.get(hook_name)
    return owner is None or owner not in exclude_families


def build_active_surface_regexes(
    exclude_families: frozenset[str] = frozenset(),
) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """Compile `(py_carrier_re, guard_func_re, ts_carrier_re)` over generic English stems
    plus all non-excluded framework families.
    """
    py_patterns: list[str] = [
        r"requires?_confirm\w*",
        r"require_confirm\w*",
        r"needs?_approv\w*",
        r"requires?_approv\w*",
        r"approval_callback",
        r"confirm_results",
    ]
    ts_patterns: list[str] = [
        r"requires?Approval",
        r"needs?Approval",
        r"requires?Confirmation",
        r"requireConfirmation",
    ]
    guard_stems: list[str] = [
        "approv",
        "confirm",
        "permission",
        "consent",
        "authoriz",
        "allowlist",
    ]

    for fam in FAMILY_DESCRIPTORS:
        if fam.family_id in exclude_families:
            continue
        for tok in fam.py_carrier_tokens:
            esc = re.escape(tok)
            if esc not in py_patterns:
                py_patterns.append(esc)
        for tok in fam.ts_carrier_tokens:
            esc = re.escape(tok)
            if esc not in ts_patterns:
                ts_patterns.append(esc)
        for g in fam.guard_tokens:
            esc = re.escape(g)
            if esc not in guard_stems:
                guard_stems.append(esc)

    py_carrier_re = re.compile(r"(" + "|".join(py_patterns) + r")", re.I)
    guard_func_re = re.compile(
        r"(^|_)(check|verify|validate|enforce|apply|resolve|parse|is|should|require|invoke)s?_"
        r"\w*(" + "|".join(guard_stems) + r")\w*|"
        r"^(approv\w*|confirm\w*|authorize\w*|gate_execute)$",
        re.I,
    )
    ts_carrier_re = re.compile(r"\b(" + "|".join(ts_patterns) + r")\b", re.I)
    return py_carrier_re, guard_func_re, ts_carrier_re
