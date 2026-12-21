"""Variant B static tool catalog (3 auxiliary + 12 flat terminal tools), dereferenced schemas, and parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tibench.engine.models import (
    ActionCommand,
    ActivateSystemAction,
    CombatDecisionAction,
    CommitGroundForcesAction,
    ComponentAction,
    HitAssignment,
    Landing,
    MoveShipsAction,
    PassTurnAction,
    ProduceUnitsAction,
    ProposeTransactionAction,
    RedistributeTokensAction,
    RespondTransactionAction,
    SendMessageAction,
    StrategicAction,
    TradeBundle,
    UnitBuild,
    UnitMove,
    ValidationErrorDetail,
    VoteAgendaAction,
)
from tibench.harness.options import ClosedOption
from tibench.rules.types import FactionId, StrategyCardId

# ---------------------------------------------------------------------------
# Flat Tool Argument Schemas (clean, small, cache-friendly across all LLMs)
# ---------------------------------------------------------------------------


class InspectSystemArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system_id: str


class LookupRuleArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=100)


class SendMessageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    channel: Literal["public", "private"] = "public"
    recipients: list[FactionId] = Field(default_factory=list)
    content: str = Field(min_length=1, max_length=400)


class ProposeTransactionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_player: FactionId
    offer: TradeBundle = Field(
        default_factory=TradeBundle,
        description="Items YOU give (all integers >= 0, NEVER negative).",
    )
    request: TradeBundle = Field(
        default_factory=TradeBundle,
        description="Items THEY give you (all integers >= 0, NEVER negative).",
    )
    non_binding_note: str | None = None


class ChooseOptionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    option_id: str  # Exact OPT_X from the OPTIONS table


class RespondTransactionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["accept", "decline", "counter_offer"]
    offer: TradeBundle | None = Field(
        default=None,
        description="Counter-offer items YOU give (all integers >= 0, NEVER negative).",
    )
    request: TradeBundle | None = Field(
        default=None,
        description="Counter-offer items THEY give you (all integers >= 0, NEVER negative).",
    )
    non_binding_note: str | None = None


class ActivateSystemArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system_id: str


class MoveShipsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moves: list[UnitMove] = Field(default_factory=list)


class CommitGroundForcesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    landings: list[Landing] = Field(default_factory=list)


class ProduceUnitsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    builds: list[UnitBuild] = Field(default_factory=list)
    spend_planets: list[str] | None = None


class PlayStrategyCardArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    card_id: StrategyCardId
    target: str | None = None  # tech_id / new_speaker / system_id / planet_id / objective_id
    extra: str | None = None   # second_tech_id / structure ("space_dock"|"pds") / free_player


class PlayComponentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    component_id: str
    target: str | None = None  # planet_id / system_id / tech_id


class AssignCombatHitsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assign_hits: list[HitAssignment] = Field(default_factory=list)
    use_shields_holding: bool = False


class RedistributeTokensArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tactic: int = Field(ge=0)
    fleet: int = Field(ge=0)
    strategy: int = Field(ge=0)


class VoteAgendaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: str | None = None  # None = abstain
    votes: int = Field(default=0, ge=0)
    play_imperial_rider: str | None = None


class PassTurnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


AUXILIARY_TOOLS: frozenset[str] = frozenset({"inspect_system", "lookup_rule", "send_message", "propose_transaction"})

TOOL_MODEL_REGISTRY: dict[str, tuple[type[BaseModel], str]] = {
    # 4 Auxiliary tools (consume turn budget, do not end turn)
    "inspect_system": (
        InspectSystemArgs,
        "AUXILIARY (uses 1 budget): Inspect full details of one system (planets, units, tokens, and which of your ships can reach it).",
    ),
    "lookup_rule": (
        LookupRuleArgs,
        "AUXILIARY (uses 1 budget): Deterministic lookup for any TI4 rule, faction, unit, tech, action card, objective, agenda, or promissory note.",
    ),
    "send_message": (
        SendMessageArgs,
        "AUXILIARY (uses 1 budget): Send a public or private diplomacy message (max 3/window, 400 chars).",
    ),
    "propose_transaction": (
        ProposeTransactionArgs,
        "AUXILIARY (uses 1 budget): Propose an atomic binding TradeBundle swap with a neighbor (or anyone if Hacan). Target may accept, decline, or counter-offer.",
    ),
    # 12 Flat Terminal tools (advance FSM)
    "choose_option": (
        ChooseOptionArgs,
        "TERMINAL: Select an exact option_id (e.g. 'OPT_0', 'OPT_1') from the legal OPTIONS table for finite decisions.",
    ),
    "respond_transaction": (
        RespondTransactionArgs,
        "TERMINAL: Accept, decline, or send 1 counter_offer to a pending transaction proposal.",
    ),
    "activate_system": (
        ActivateSystemArgs,
        "TERMINAL (Action Turn): Spend 1 Tactic Token to activate an unactivated system from `activatable_systems`.",
    ),
    "move_ships": (
        MoveShipsArgs,
        "TERMINAL (Tactical Step 2): Move reachable ships and pickable infantry into the active system (or moves=[] to skip movement).",
    ),
    "commit_ground_forces": (
        CommitGroundForcesArgs,
        "TERMINAL (Tactical Step 3): Land carried infantry onto planets inside the active system.",
    ),
    "produce_units": (
        ProduceUnitsArgs,
        "TERMINAL (Tactical Step 4): Produce units at Space Dock(s) in the active system (planets auto-paid if spend_planets omitted).",
    ),
    "play_strategy_card": (
        PlayStrategyCardArgs,
        "TERMINAL (Action Turn): Exhaust one of your Strategy Cards to resolve its Primary ability.",
    ),
    "play_component": (
        PlayComponentArgs,
        "TERMINAL (Action Turn): Execute Sol's 'orbital_drop' or a COMPONENT_ACTION Action Card in hand.",
    ),
    "assign_combat_hits": (
        AssignCombatHitsArgs,
        "TERMINAL (Combat): Assign incoming hits via sustain/destroy, optionally playing Shields Holding.",
    ),
    "redistribute_tokens": (
        RedistributeTokensArgs,
        "TERMINAL (Status Phase): Allocate total_tokens across tactic, fleet (<=max_fleet), and strategy pools.",
    ),
    "vote_agenda": (
        VoteAgendaArgs,
        "TERMINAL (Agenda Phase): Cast `votes` for `outcome` (planets auto-exhausted), abstain (outcome=null, votes=0), or play Imperial Rider.",
    ),
    "pass_turn": (
        PassTurnArgs,
        "TERMINAL (Action Turn): Pass remaining turns this round (only legal once all Strategy Cards are exhausted).",
    ),
}

ALLOWED_TOOLS_BY_DECISION: dict[str, tuple[str, ...]] = {
    "select_strategy_card": ("choose_option", "inspect_system", "lookup_rule", "send_message"),
    "play_reactive": ("choose_option",),
    "resolve_secondary": ("choose_option",),
    "score_objective": ("choose_option",),
    "combat_retreat": ("choose_option",),
    "respond_transaction": ("choose_option", "respond_transaction"),
    "negotiation_window": ("choose_option", "send_message", "propose_transaction"),
    "action_turn": (
        "activate_system",
        "play_strategy_card",
        "play_component",
        "pass_turn",
        "inspect_system",
        "lookup_rule",
        "send_message",
        "propose_transaction",
    ),
    "move_ships": ("choose_option", "move_ships", "inspect_system", "lookup_rule"),
    "commit_ground_forces": ("choose_option", "commit_ground_forces"),
    "produce_units": ("choose_option", "produce_units", "lookup_rule"),
    "combat_assign_hits": ("choose_option", "assign_combat_hits"),
    "redistribute_tokens": ("redistribute_tokens",),
    "vote_agenda": ("vote_agenda", "inspect_system", "lookup_rule", "send_message", "propose_transaction"),
}


def _resolve_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Inline Pydantic $defs references and strip unsupported JSON Schema keys for multi-provider compatibility."""
    if isinstance(node, list):
        return [_resolve_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref_name = node["$ref"].split("/")[-1]
        resolved = _resolve_refs(defs.get(ref_name, {}), defs)
        merged = {k: v for k, v in node.items() if k != "$ref"}
        if isinstance(resolved, dict):
            return {**resolved, **_resolve_refs(merged, defs)}
        return resolved

    # Collapse Pydantic `anyOf: [<real_schema>, {"type": "null"}]` into `<real_schema>` for cleaner, shorter multi-provider schemas
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [x for x in node["anyOf"] if not (isinstance(x, dict) and x.get("type") == "null")]
        if len(non_null) == 1:
            merged_any = _resolve_refs(non_null[0], defs)
            if isinstance(merged_any, dict):
                extras = {
                    k: _resolve_refs(v, defs)
                    for k, v in node.items()
                    if k not in ("anyOf", "$defs", "title", "additionalProperties", "default")
                }
                return {**merged_any, **extras}

    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in ("$defs", "title", "additionalProperties", "default"):
            continue
        out[k] = _resolve_refs(v, defs)
    return out


def build_tool_parameters(model_cls: type[BaseModel]) -> dict[str, Any]:
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {})
    cleaned = _resolve_refs(raw, defs)
    props = cleaned.get("properties", {})
    required = list(cleaned.get("required", []))
    result: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        result["required"] = required
    return result


_CACHED_TOOL_SPECS: list[ToolSpec] | None = None


def get_game_tool_specs() -> list[ToolSpec]:
    """Return the deterministic, static list of all Variant B tools (pinned in Block 1)."""
    global _CACHED_TOOL_SPECS
    if _CACHED_TOOL_SPECS is None:
        specs: list[ToolSpec] = []
        for name in sorted(TOOL_MODEL_REGISTRY.keys()):
            model_cls, desc = TOOL_MODEL_REGISTRY[name]
            specs.append(ToolSpec(name=name, description=desc, parameters=build_tool_parameters(model_cls)))
        _CACHED_TOOL_SPECS = specs
    return list(_CACHED_TOOL_SPECS)


def _translate_strategy_params(args: PlayStrategyCardArgs) -> dict[str, Any]:
    params: dict[str, Any] = {}
    c = args.card_id
    if args.target:
        if c == StrategyCardId.TECHNOLOGY:
            params["tech_id"] = args.target
            if args.extra:
                params["second_tech_id"] = args.extra
        elif c == StrategyCardId.POLITICS:
            params["new_speaker"] = args.target
        elif c == StrategyCardId.DIPLOMACY:
            params["system_id"] = args.target
        elif c == StrategyCardId.CONSTRUCTION:
            params["planet_id"] = args.target
            if args.extra in ("space_dock", "pds"):
                params["structure"] = args.extra
        elif c == StrategyCardId.WARFARE:
            params["remove_token_system"] = args.target
        elif c == StrategyCardId.IMPERIAL:
            params["objective_id"] = args.target
        elif c == StrategyCardId.TRADE:
            params["free_players"] = [args.target]
    return params


def _translate_component_params(args: PlayComponentArgs) -> dict[str, Any]:
    if not args.target:
        return {}
    cid = args.component_id
    if cid == "orbital_drop":
        return {"planet_id": args.target}
    if cid in ("unexpected_action", "uprising", "signal_jamming"):
        return {"system_id": args.target}
    if cid == "focused_research":
        return {"tech_id": args.target}
    return {"target": args.target}


def parse_tool_call(
    tool_name: str | None,
    tool_args: dict[str, Any] | None,
    decision_kind: str,
    *,
    closed_options: list[ClosedOption] | None = None,
    pending_transaction_id: str | None = None,
    aux_budget_remaining: int = 4,
) -> tuple[str | None, ActionCommand | dict[str, Any] | None, ValidationErrorDetail | None]:
    """Parse a raw LLM tool call into either an auxiliary request or a terminal ActionCommand.

    Returns `(call_kind, parsed_payload, error)` where `call_kind` is `"inspect"`, `"aux_action"`, or `"terminal"`.
    """
    allowed = ALLOWED_TOOLS_BY_DECISION.get(decision_kind, ())
    if not tool_name:
        return None, None, ValidationErrorDetail(
            error="NO_TOOL_CALL",
            detail="You did not invoke any tool. Call exactly one allowed tool.",
            hint=f"Allowed tool(s) for '{decision_kind}': {list(allowed)}",
        )
    if tool_name == "__MALFORMED_JSON__":
        raw_t = (tool_args or {}).get("raw_tool", "unknown")
        err_msg = (tool_args or {}).get("error", "JSON decode error")
        return None, None, ValidationErrorDetail(
            error="MALFORMED_TOOL_JSON",
            detail=f"Truncated or invalid JSON arguments for tool '{raw_t}': {err_msg}",
            hint=f"Emit complete, valid JSON for one of: {list(allowed)}",
        )
    if tool_name not in TOOL_MODEL_REGISTRY:
        return None, None, ValidationErrorDetail(
            error="UNKNOWN_TOOL",
            detail=f"Unknown tool '{tool_name}'.",
            hint=f"Allowed tool(s) for '{decision_kind}': {list(allowed)}",
        )
    if allowed and tool_name not in allowed:
        return None, None, ValidationErrorDetail(
            error="WRONG_PHASE",
            detail=f"Tool '{tool_name}' is not allowed for decision '{decision_kind}'.",
            hint=f"Use one of: {list(allowed)}",
        )
    if tool_name in AUXILIARY_TOOLS and aux_budget_remaining <= 0:
        terminal_only = [t for t in allowed if t not in AUXILIARY_TOOLS]
        return None, None, ValidationErrorDetail(
            error="TURN_BUDGET_EXHAUSTED",
            detail="Auxiliary turn budget is 0. You must now call a terminal game action.",
            hint=f"Call one of: {terminal_only}",
        )

    model_cls, _ = TOOL_MODEL_REGISTRY[tool_name]
    raw_args = dict(tool_args or {})
    if tool_name == "respond_transaction" and raw_args.get("decision") in ("accept", "decline"):
        # Ignore extraneous/malformed offer/request payloads when simply accepting or declining
        raw_args.pop("offer", None)
        raw_args.pop("request", None)
    try:
        parsed = model_cls.model_validate(raw_args)
    except ValidationError as exc:
        short_errs = "; ".join(
            f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:4]
        )
        return None, None, ValidationErrorDetail(
            error="SCHEMA_VALIDATION_ERROR",
            detail=f"Invalid arguments for '{tool_name}': {short_errs}",
            hint="Check required fields and exact IDs from Block 3.",
        )

    # Auxiliary tools
    if isinstance(parsed, InspectSystemArgs):
        return "inspect", {"system_id": parsed.system_id}, None
    if isinstance(parsed, LookupRuleArgs):
        return "lookup_rule", {"query": parsed.query}, None
    if isinstance(parsed, SendMessageArgs):
        return (
            "aux_action",
            SendMessageAction(channel=parsed.channel, recipients=parsed.recipients, content=parsed.content),
            None,
        )
    if isinstance(parsed, ProposeTransactionArgs):
        return (
            "aux_action",
            ProposeTransactionAction(
                target_player=parsed.target_player,
                offer=parsed.offer,
                request=parsed.request,
                non_binding_note=parsed.non_binding_note,
            ),
            None,
        )

    # Terminal tools
    if isinstance(parsed, ChooseOptionArgs):
        if not closed_options:
            return None, None, ValidationErrorDetail(
                error="WRONG_PHASE",
                detail=f"choose_option is not valid for '{decision_kind}'.",
                hint=f"Allowed tools: {list(allowed)}",
            )
        opt_map = {o.option_id: o for o in closed_options}
        chosen = opt_map.get(parsed.option_id)
        if chosen is None:
            return None, None, ValidationErrorDetail(
                error="INVALID_OPTION_ID",
                detail=f"Unknown option_id '{parsed.option_id}'.",
                hint=f"Valid option_ids: {list(opt_map.keys())}",
            )
        if isinstance(chosen.action, ProposeTransactionAction) and aux_budget_remaining <= 0:
            return None, None, ValidationErrorDetail(
                error="TURN_BUDGET_EXHAUSTED",
                detail="Auxiliary turn budget is 0; cannot propose another transaction.",
                hint="Choose the finish/stay-silent option instead.",
            )
        return "terminal", chosen.action, None

    if isinstance(parsed, RespondTransactionArgs):
        if pending_transaction_id is None:
            return None, None, ValidationErrorDetail(error="WRONG_PHASE", detail="No pending transaction to respond to.")
        if parsed.decision == "counter_offer":
            return (
                "terminal",
                RespondTransactionAction(
                    transaction_id=pending_transaction_id,
                    accept=False,
                    counter_offer=True,
                    offer=parsed.offer or TradeBundle(),
                    request=parsed.request or TradeBundle(),
                    non_binding_note=parsed.non_binding_note,
                ),
                None,
            )
        return (
            "terminal",
            RespondTransactionAction(
                transaction_id=pending_transaction_id,
                accept=(parsed.decision == "accept"),
                counter_offer=False,
            ),
            None,
        )

    if isinstance(parsed, ActivateSystemArgs):
        return "terminal", ActivateSystemAction(target_system=parsed.system_id), None
    if isinstance(parsed, MoveShipsArgs):
        return "terminal", MoveShipsAction(moves=parsed.moves), None
    if isinstance(parsed, CommitGroundForcesArgs):
        return "terminal", CommitGroundForcesAction(landings=parsed.landings), None
    if isinstance(parsed, ProduceUnitsArgs):
        return (
            "terminal",
            ProduceUnitsAction(builds=parsed.builds, spend_planets=parsed.spend_planets or []),
            None,
        )
    if isinstance(parsed, PlayStrategyCardArgs):
        return "terminal", StrategicAction(card_id=parsed.card_id, params=_translate_strategy_params(parsed)), None
    if isinstance(parsed, PlayComponentArgs):
        return "terminal", ComponentAction(component_id=parsed.component_id, params=_translate_component_params(parsed)), None
    if isinstance(parsed, AssignCombatHitsArgs):
        return (
            "terminal",
            CombatDecisionAction(assign_hits=parsed.assign_hits, use_shields_holding=parsed.use_shields_holding),
            None,
        )
    if isinstance(parsed, RedistributeTokensArgs):
        return (
            "terminal",
            RedistributeTokensAction(tactic=parsed.tactic, fleet=parsed.fleet, strategy=parsed.strategy),
            None,
        )
    if isinstance(parsed, VoteAgendaArgs):
        return (
            "terminal",
            VoteAgendaAction(
                outcome=parsed.outcome,
                votes=parsed.votes,
                play_imperial_rider=parsed.play_imperial_rider,
            ),
            None,
        )
    if isinstance(parsed, PassTurnArgs):
        return "terminal", PassTurnAction(), None

    return None, None, ValidationErrorDetail(error="INTERNAL_ERROR", detail=f"Unhandled tool '{tool_name}'.")
