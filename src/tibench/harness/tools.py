"""Variant B static tool catalog (3 auxiliary + 12 flat terminal tools), dereferenced schemas, and parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tibench.engine.models import (
    MAX_NOTE_CHARS,
    ActionCommand,
    ActivateSystemAction,
    AuthoritativeState,
    CombatDecisionAction,
    CommitGroundForcesAction,
    ComponentAction,
    HitAssignment,
    Landing,
    MoveShipsAction,
    PassTurnAction,
    PendingDecision,
    ProduceUnitsAction,
    ProposeTransactionAction,
    RedistributeTokensAction,
    ResolveSecondaryAction,
    RespondTransactionAction,
    SendMessageAction,
    StrategicAction,
    TradeBundle,
    UnitBuild,
    UnitMove,
    ValidationErrorDetail,
    VoteAgendaAction,
)
from tibench.engine.objectives import (
    available_tech_specialties,
    can_score_objective,
    controlled_planets,
    ready_influence,
    ready_resources,
    select_planets_for_spend,
    tg_spend_value,
)
from tibench.harness.options import ClosedOption, peace_accords_candidates
from tibench.rules.rulesets import get_ruleset
from tibench.rules.techs import can_research_tech
from tibench.rules.types import FactionId, StrategyCardId

# ---------------------------------------------------------------------------
# Flat Tool Argument Schemas (clean, small, cache-friendly across all LLMs)
# ---------------------------------------------------------------------------


class InspectSystemArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system_id: str = Field(description="System id, e.g. 18_mecatol.")


class LookupRuleArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=100, description="Rule/tech/card/faction id or keyword.")


class SendMessageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    channel: Literal["public", "private"] = Field("public", description="public=all players; private=recipients only.")
    recipients: list[FactionId] = Field(default_factory=list, description="Faction ids (private channel only).")
    content: str = Field(min_length=1, max_length=400, description="Message text (<=400 chars).")


MAX_SCRATCHPAD_CHARS = 1200
SCRATCHPAD_TOOL_NAME = "update_notes"


class UpdateNotesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: str = Field(
        max_length=MAX_SCRATCHPAD_CHARS,
        description=(
            f"Your private strategic scratchpad persisted across turns and rounds (<={MAX_SCRATCHPAD_CHARS} chars; "
            "replaces previous notes; empty string clears)."
        ),
    )


class ProposeTransactionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_player: FactionId = Field(description="Faction in this match (not you).")
    offer: TradeBundle = Field(
        default_factory=TradeBundle,
        description="YOU give (counts >= 0).",
    )
    request: TradeBundle = Field(
        default_factory=TradeBundle,
        description="THEY give you (counts >= 0).",
    )
    non_binding_note: str | None = Field(
        None, max_length=MAX_NOTE_CHARS, description=f"Non-binding promise (<={MAX_NOTE_CHARS} chars)."
    )


class ChooseOptionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    option_id: str = Field(description="Exact OPT_X id from LEGAL OPTIONS.")


class RespondTransactionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["accept", "decline", "counter_offer"] = Field(
        description="Must be 'accept', 'decline', or 'counter_offer' (NOT an OPT_X id; use choose_option for OPT_X). Do NOT pass target/target_player."
    )
    offer: TradeBundle | None = Field(
        default=None,
        description="Counter: YOU give (counts >= 0).",
    )
    request: TradeBundle | None = Field(
        default=None,
        description="Counter: THEY give (counts >= 0).",
    )
    non_binding_note: str | None = Field(
        None, max_length=MAX_NOTE_CHARS, description=f"Non-binding promise (<={MAX_NOTE_CHARS} chars)."
    )


class ActivateSystemArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system_id: str = Field(description="System to activate (no token of yours in it).")


class MoveShipsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    moves: list[UnitMove] = Field(
        default_factory=list,
        description=(
            "One entry per source system. `units` maps ONLY space unit types (e.g. carrier, fighter) to integer counts; "
            "put planetary infantry in `pickup_infantry` as {planet_id: count} (NEVER inside `units`). [] = no move."
        ),
    )


class CommitGroundForcesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    landings: list[Landing] = Field(default_factory=list, description="Planets in the active system + infantry count. [] = none.")


class ProduceUnitsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    builds: list[UnitBuild] = Field(default_factory=list, description="planet_id with your Space Dock + units={type:count}. [] = none.")
    spend_planets: list[str] | None = Field(
        None, description="Planets to exhaust for resources. Omit both spend fields to auto-pay."
    )
    spend_trade_goods: int = Field(0, ge=0, description="Trade goods to spend (1 TG = 1 resource).")


class TokenSplit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tactic: int = Field(0, ge=0)
    fleet: int = Field(0, ge=0)
    strategy: int = Field(0, ge=0)


class PlayStrategyCardArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    card_id: StrategyCardId = Field(description="Your unexhausted strategy card. Omit fields not used by this card.")
    target: str | None = Field(
        None,
        description=(
            "Card-specific ID (omit if unused or no legal target): technology=eligible tech_id (REQUIRED); "
            "politics=rival faction_id (not current speaker); diplomacy=system_id containing your planet (not 18_mecatol); "
            "construction=your planet_id (not system_id); warfare=system_id containing your command token (omit if none); "
            "imperial=scorable public objective_id (omit if none); trade=one rival faction_id for free secondary."
        ),
    )
    extra: str | None = Field(
        None,
        description=(
            "Optional (omit if unused; NOT for leadership tokens — use `tokens` instead): technology=2nd eligible tech_id (+6 resources); "
            "construction='space_dock'|'pds' (default 'space_dock'); "
            "diplomacy (Xxcha only)=unowned adjacent planet_id for Peace Accords."
        ),
    )
    pds_planet: str | None = Field(None, description="construction only: your planet_id for the bonus PDS (omit otherwise).")
    planets: list[str] | None = Field(
        None, description="diplomacy only: JSON array of up to 2 exhausted planet_ids to ready (omit otherwise)."
    )
    players: list[FactionId] | None = Field(
        None, description="trade only: JSON array of rival faction_ids that get the secondary free (omit otherwise)."
    )
    agenda_order: list[Literal["top", "bottom"]] | None = Field(
        None, description='politics only: JSON array of up to 2 strings ("top"|"bottom"), not a quoted string (omit otherwise).'
    )
    tokens: TokenSplit | None = Field(
        None,
        description="leadership only: tokens gained per pool; total = 3 + extra bought at 3 influence each (omit otherwise).",
    )


class PlayComponentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    component_id: str = Field(
        description="Component action id (e.g. orbital_drop, star_forge, transit_diodes, x89_bacterial_weapon, action card, or promissory note). Omit unused fields."
    )
    target: str | None = Field(
        None,
        description=(
            "orbital_drop/x89_bacterial_weapon=planet_id; focused_research=eligible tech_id; "
            "unexpected_action/uprising/signal_jamming/lucky_shot/star_forge=system_id; repeal_law=active law agenda_id."
        ),
    )
    target_faction: FactionId | None = Field(
        None, description="signal_jamming, lucky_shot, or production_biomes ONLY: rival faction_id."
    )
    unit_type: str | None = Field(
        None,
        description="lucky_shot ('dreadnought'|'cruiser'|'destroyer') or star_forge ('fighters'|'destroyer').",
    )
    moves: list[dict[str, Any]] | None = Field(
        None,
        description="transit_diodes ONLY: list of {from_planet, to_planet, count} moving up to 4 infantry.",
    )


class AssignCombatHitsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assign_hits: list[HitAssignment] = Field(default_factory=list, description="Sustain/destroy entries covering every hit.")
    use_shields_holding: bool = Field(False, description="Play Shields Holding (cancel up to 2 space combat hits).")
    use_maneuvering_jets: bool = Field(False, description="Play Maneuvering Jets (cancel 1 Space Cannon hit).")


class RedistributeTokensArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tactic: int = Field(ge=0, description="Tactic pool.")
    fleet: int = Field(ge=0, description="Fleet pool (<= max_fleet).")
    strategy: int = Field(ge=0, description="Strategy pool.")


class VoteAgendaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: str | None = Field(None, description="Outcome to vote for; omit to abstain.")
    votes: int | None = Field(
        None, ge=0, description="REQUIRED (>=1) with an outcome: influence to spend (planets auto-exhausted)."
    )


class PassTurnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


AUXILIARY_TOOLS: frozenset[str] = frozenset(
    {"inspect_system", "lookup_rule", "send_message", "propose_transaction", SCRATCHPAD_TOOL_NAME}
)

OPTIONAL_TOOL_MODEL_REGISTRY: dict[str, tuple[type[BaseModel], str]] = {
    SCRATCHPAD_TOOL_NAME: (
        UpdateNotesArgs,
        f"AUX: Save/replace your private strategic scratchpad persisted across turns (<={MAX_SCRATCHPAD_CHARS} chars).",
    ),
}

TOOL_MODEL_REGISTRY: dict[str, tuple[type[BaseModel], str]] = {
    # 4 Auxiliary tools (consume turn budget, do not end turn)
    "inspect_system": (InspectSystemArgs, "AUX: Inspect planets, units, and reachability of one system."),
    "lookup_rule": (LookupRuleArgs, "AUX: Look up any TI4 rule, tech, faction, unit, card, or agenda."),
    "send_message": (SendMessageArgs, "AUX: Send public or private diplomacy chat (max 3/window)."),
    "propose_transaction": (ProposeTransactionArgs, "AUX: Propose binding TradeBundle swap (all counts >= 0)."),
    # 12 Flat Terminal tools (advance FSM)
    "choose_option": (ChooseOptionArgs, "TERM: Select exact option_id from Block 3 LEGAL OPTIONS."),
    "respond_transaction": (RespondTransactionArgs, "TERM: Accept, decline, or counter_offer pending trade."),
    "activate_system": (ActivateSystemArgs, "TERM: Spend 1 Tactic Token to activate a system."),
    "move_ships": (MoveShipsArgs, "TERM: Move reachable ships/infantry into active system."),
    "commit_ground_forces": (CommitGroundForcesArgs, "TERM: Land carried infantry on planets in active system."),
    "produce_units": (ProduceUnitsArgs, "TERM: Produce at Space Dock(s) in active system (or home dock for Warfare secondary)."),
    "play_strategy_card": (PlayStrategyCardArgs, "TERM: Exhaust an unexhausted Strategy Card Primary."),
    "play_component": (PlayComponentArgs, "TERM: Play Sol orbital_drop or a COMPONENT Action Card."),
    "assign_combat_hits": (AssignCombatHitsArgs, "TERM: Assign combat hits via sustain/destroy."),
    "redistribute_tokens": (RedistributeTokensArgs, "TERM: Allocate tactic, fleet (<=max_fleet), strategy tokens."),
    "vote_agenda": (VoteAgendaArgs, "TERM: Cast votes on the active agenda, or abstain (omit outcome)."),
    "pass_turn": (PassTurnArgs, "TERM: Pass Action Phase once all Strategy Cards exhausted."),
}

ALLOWED_TOOLS_BY_DECISION: dict[str, tuple[str, ...]] = {
    "select_strategy_card": ("choose_option", "inspect_system", "lookup_rule", "send_message"),
    "play_reactive": ("choose_option", "lookup_rule"),
    "discard_action_cards": ("choose_option", "lookup_rule"),
    "resolve_secondary": ("choose_option", "produce_units", "lookup_rule"),
    "score_objective": ("choose_option", "lookup_rule"),
    "combat_retreat": ("choose_option", "lookup_rule"),
    "respond_transaction": ("choose_option", "respond_transaction", "lookup_rule"),
    "negotiation_window": ("choose_option", "send_message", "propose_transaction", "lookup_rule"),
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
    "commit_ground_forces": ("choose_option", "commit_ground_forces", "lookup_rule"),
    "produce_units": ("choose_option", "produce_units", "lookup_rule"),
    "combat_assign_hits": ("choose_option", "assign_combat_hits", "lookup_rule"),
    "redistribute_tokens": ("redistribute_tokens", "lookup_rule"),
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

    # Collapse Pydantic `anyOf: [<real_schema>, {"type": "null"}]` into `<real_schema>` for cleaner, shorter
    # multi-provider schemas (optional fields are simply omitted; prompts never ask for an explicit null).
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
        if k in ("$defs", "title", "default", "minimum", "maximum"):
            continue
        # Keep map value schemas (`units: {type: object, additionalProperties: {type: integer}}`); drop the
        # boolean `additionalProperties: false` of closed models (extra keys are rejected by Pydantic anyway).
        if k == "additionalProperties" and not isinstance(v, dict):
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
_CACHED_TOOL_SPECS_WITH_NOTES: list[ToolSpec] | None = None


def get_game_tool_specs(*, include_notes: bool = False) -> list[ToolSpec]:
    """Return the deterministic, static list of Variant B tools (pinned in Block 1).

    `include_notes=False` (default, `compact` profile): 16 core game tools.
    `include_notes=True` (`extended` profile): 17 tools, adding the private scratchpad tool `update_notes`.
    """
    global _CACHED_TOOL_SPECS, _CACHED_TOOL_SPECS_WITH_NOTES
    if not include_notes:
        if _CACHED_TOOL_SPECS is None:
            specs: list[ToolSpec] = []
            for name in sorted(TOOL_MODEL_REGISTRY.keys()):
                model_cls, desc = TOOL_MODEL_REGISTRY[name]
                specs.append(ToolSpec(name=name, description=desc, parameters=build_tool_parameters(model_cls)))
            _CACHED_TOOL_SPECS = specs
        return list(_CACHED_TOOL_SPECS)
    if _CACHED_TOOL_SPECS_WITH_NOTES is None:
        combined = {**TOOL_MODEL_REGISTRY, **OPTIONAL_TOOL_MODEL_REGISTRY}
        specs_notes: list[ToolSpec] = []
        for name in sorted(combined.keys()):
            model_cls, desc = combined[name]
            specs_notes.append(ToolSpec(name=name, description=desc, parameters=build_tool_parameters(model_cls)))
        _CACHED_TOOL_SPECS_WITH_NOTES = specs_notes
    return list(_CACHED_TOOL_SPECS_WITH_NOTES)


def _eligible_techs(state: AuthoritativeState, pid: FactionId) -> list[str]:
    owned = set(state.players[pid].technologies)
    specs = available_tech_specialties(state, pid)
    rs = get_ruleset(state.ruleset, require_implemented=False)
    ignore_ws = any(law.agenda_id == "publicize_weapon_schematics" for law in state.active_laws) and any(
        "war_sun" in p.technologies or "prototype_war_sun_ii" in p.technologies for p in state.players.values()
    )
    return [
        tid
        for tid in rs.technologies
        if can_research_tech(
            tid,
            owned,
            specs,
            ignore_one_non_upgrade_prereq=(pid == FactionId.JOL_NAR),
            faction=pid,
            ruleset=state.ruleset,
            ignore_war_sun_prereqs=ignore_ws,
        )
    ]


def _arg_error(detail: str, hint: str | None = None) -> ValidationErrorDetail:
    return ValidationErrorDetail(error="INVALID_TOOL_ARGS", detail=detail, hint=hint)


def _short_list(items: list[str], limit: int = 12) -> str:
    return str(items[:limit]) + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def _translate_strategy_params(args: PlayStrategyCardArgs) -> dict[str, Any]:
    """Map flat play_strategy_card args to the engine's per-card `StrategicAction.params` keys."""
    params: dict[str, Any] = {}
    c = args.card_id
    if c == StrategyCardId.TECHNOLOGY:
        if args.target:
            params["tech_id"] = args.target
        if args.extra:
            params["second_tech_id"] = args.extra
    elif c == StrategyCardId.POLITICS:
        if args.target:
            params["new_speaker"] = args.target
        if args.agenda_order:
            params["agenda_order"] = list(args.agenda_order)
    elif c == StrategyCardId.DIPLOMACY:
        if args.target:
            params["system_id"] = args.target
        if args.planets:
            params["ready_planets"] = list(args.planets)
        if args.extra:
            params["peace_accords_planet"] = args.extra
    elif c == StrategyCardId.CONSTRUCTION:
        if args.target:
            params["planet_id"] = args.target
        if args.extra in ("space_dock", "pds"):
            params["structure"] = args.extra
        if args.pds_planet:
            params["pds_planet_id"] = args.pds_planet
    elif c == StrategyCardId.WARFARE:
        if args.target:
            params["remove_token_system"] = args.target
    elif c == StrategyCardId.IMPERIAL:
        if args.target:
            params["objective_id"] = args.target
    elif c == StrategyCardId.TRADE:
        free = [f.value for f in (args.players or [])]
        if args.target and args.target not in free:
            free.insert(0, args.target)
        if free:
            params["free_players"] = free
    elif c == StrategyCardId.LEADERSHIP and args.tokens is not None:
        t = args.tokens
        params["extra_tokens"] = max(0, t.tactic + t.fleet + t.strategy - 3)
        params["add_tactic"] = t.tactic
        params["add_strategy"] = t.strategy
    return params


def _validate_strategy_args(
    state: AuthoritativeState, pid: FactionId, args: PlayStrategyCardArgs
) -> ValidationErrorDetail | None:
    """Reject args the engine would otherwise silently replace with a default (no silent substitutions)."""
    c = args.card_id
    mine = {p.planet_id: p for p in controlled_planets(state, pid)}
    others = sorted(f.value for f in state.players if f != pid)
    if c == StrategyCardId.TECHNOLOGY:
        elig = _eligible_techs(state, pid)
        if elig and not args.target:
            return _arg_error("technology needs `target` = the tech_id to research.", f"Eligible: {_short_list(elig)}")
        if args.target and args.target not in elig:
            return _arg_error(f"Tech '{args.target}' is not researchable now.", f"Eligible: {_short_list(elig)}")
        if args.extra:
            rs_techs = get_ruleset(state.ruleset, require_implemented=False).technologies
            if args.extra not in rs_techs or args.extra == args.target:
                return _arg_error(
                    f"Second tech '{args.extra}' is invalid.",
                    f"Omit `extra` or pick another tech_id from: {_short_list(elig)}",
                )
            if ready_resources(state, pid) + state.players[pid].trade_goods * tg_spend_value(state, pid) < 6:
                return _arg_error("Second tech costs 6 resources; you cannot afford it.", "Omit `extra`.")
    elif c == StrategyCardId.POLITICS:
        valid = sorted(f.value for f in state.players if f != state.speaker)
        if args.target and args.target not in valid:
            return _arg_error(f"New speaker '{args.target}' is invalid.", f"Choose from {valid}")
        if args.agenda_order and len(args.agenda_order) > 2:
            return _arg_error(
                "agenda_order takes at most 2 entries (top|bottom).",
                'Pass a JSON array of up to 2 strings, e.g. ["top", "bottom"], or omit agenda_order.',
            )
    elif c == StrategyCardId.DIPLOMACY:
        if args.target:
            sys = state.systems.get(args.target)
            if sys is None or args.target == "18_mecatol" or not any(p.owner == pid for p in sys.planets):
                valid_dip = sorted(
                    sid
                    for sid, s in state.systems.items()
                    if sid != "18_mecatol" and any(p.owner == pid for p in s.planets)
                )
                return _arg_error(
                    f"Diplomacy target '{args.target}' must be a non-Mecatol system containing your planet.",
                    f"Valid systems: {_short_list(valid_dip)}",
                )
        exhausted = [pl for pl, obj in mine.items() if obj.exhausted]
        bad = [pl for pl in (args.planets or []) if pl not in exhausted]
        if bad or len(args.planets or []) > 2:
            return _arg_error(f"planets must be <=2 of your exhausted planets; invalid: {bad}", f"Exhausted: {exhausted}")
        if args.extra:
            pa = peace_accords_candidates(state, pid) if pid == FactionId.XXCHA else []
            if args.extra not in pa:
                return _arg_error(
                    f"Peace Accords planet '{args.extra}' is invalid (Xxcha only; unowned, no units, adjacent).",
                    f"Valid: {_short_list(pa)}" if pa else "Omit `extra`.",
                )
    elif c == StrategyCardId.CONSTRUCTION:
        if args.target and args.target not in mine:
            return _arg_error(f"'{args.target}' is not a planet you control.", f"Yours: {_short_list(sorted(mine))}")
        if args.extra and args.extra not in ("space_dock", "pds"):
            return _arg_error(
                "construction `extra` must be 'space_dock' or 'pds'.",
                "Use extra='space_dock', extra='pds', or omit extra.",
            )
        if args.pds_planet and args.pds_planet not in mine:
            return _arg_error(
                f"pds_planet '{args.pds_planet}' is not a planet you control.",
                f"Yours: {_short_list(sorted(mine))}",
            )
    elif c == StrategyCardId.WARFARE:
        if args.target:
            tok = sorted(sid for sid, s in state.systems.items() if pid in s.command_tokens)
            if args.target not in tok:
                hint = (
                    f"Systems with your tokens: {tok}"
                    if tok
                    else "You have no command tokens on the board; omit `target` to only redistribute tokens."
                )
                return _arg_error(f"No command token of yours in '{args.target}'.", hint)
    elif c == StrategyCardId.IMPERIAL:
        if args.target:
            scorable = [o for o in state.revealed_public_objectives if can_score_objective(state, pid, o)]
            if args.target not in scorable:
                hint = (
                    f"Scorable: {scorable}"
                    if scorable
                    else "No public objective is scorable right now; omit `target` to draw a secret objective (or gain +1 VP for Mecatol)."
                )
                return _arg_error(f"Objective '{args.target}' is not scorable now.", hint)
    elif c == StrategyCardId.TRADE:
        bad = [f for f in ([args.target] if args.target else []) + [f.value for f in (args.players or [])] if f not in others]
        if bad:
            return _arg_error(f"Invalid trade players {bad}.", f"Choose from {others}")
    elif c == StrategyCardId.LEADERSHIP and args.tokens is not None:
        t = args.tokens
        total = t.tactic + t.fleet + t.strategy
        pl_l = state.players[pid]
        on_board = sum(1 for s in state.systems.values() if pid in s.command_tokens)
        room = max(0, 16 - (pl_l.tactic_tokens + pl_l.fleet_tokens + pl_l.strategy_tokens) - on_board)
        min_free = min(3, room)
        afford = (ready_influence(state, pid) + pl_l.trade_goods * tg_spend_value(state, pid)) // 3
        max_total = min(3 + afford, room)
        if total < min_free:
            return _arg_error(
                f"Leadership grants at least {min_free} token(s); your split totals {total}.",
                f"Make tactic+fleet+strategy between {min_free} and {max_total} (or omit tokens).",
            )
        extra = max(0, total - 3)
        if extra > 0 and select_planets_for_spend(state, pid, extra * 3, "influence") is None:
            return _arg_error(
                f"{extra} extra token(s) cost {extra * 3} influence; you can afford {afford}.",
                f"Make tactic+fleet+strategy <= {max_total}.",
            )
        if total > room:
            return _arg_error(
                f"You can gain at most {room} token(s) (16-token limit); your split totals {total}.",
                f"Make tactic+fleet+strategy <= {max_total}.",
            )
    return None


def _translate_component_params(args: PlayComponentArgs) -> dict[str, Any]:
    cid = args.component_id
    params: dict[str, Any] = {}
    if args.target:
        if cid in ("orbital_drop", "x89_bacterial_weapon"):
            params["planet_id"] = args.target
        elif cid in ("unexpected_action", "uprising", "signal_jamming", "lucky_shot", "star_forge"):
            params["system_id"] = args.target
        elif cid == "focused_research":
            params["tech_id"] = args.target
        elif cid == "repeal_law":
            params["agenda_id"] = args.target
        else:
            params["target"] = args.target
    if args.target_faction is not None:
        params["target_faction"] = args.target_faction.value
    if args.unit_type is not None:
        if cid == "star_forge":
            params["choice"] = args.unit_type
        else:
            params["unit_type"] = args.unit_type
    if args.moves is not None:
        params["moves"] = args.moves
    return params


def _validate_component_args(
    state: AuthoritativeState, pid: FactionId, args: PlayComponentArgs
) -> ValidationErrorDetail | None:
    cid = args.component_id
    if cid == "focused_research" and args.target:
        elig = _eligible_techs(state, pid)
        if args.target not in elig:
            return _arg_error(f"Tech '{args.target}' is not researchable now.", f"Eligible: {_short_list(elig)}")
    if cid == "signal_jamming":
        others = sorted(f.value for f in state.players if f != pid)
        if args.target_faction is None or args.target_faction.value not in others:
            return _arg_error("signal_jamming needs `target_faction` (a rival).", f"Choose from {others}")
        if args.target:
            sys = state.systems.get(args.target)
            if sys is None or sys.kind == "home":
                non_home = sorted(sid for sid, s in state.systems.items() if s.kind != "home")
                return _arg_error(
                    f"signal_jamming target '{args.target}' must be a non-home system.",
                    f"Valid non-home systems: {_short_list(non_home)}",
                )
    elif cid == "lucky_shot":
        if args.unit_type is not None and args.unit_type not in ("dreadnought", "cruiser", "destroyer"):
            return _arg_error(
                f"Invalid lucky_shot unit_type '{args.unit_type}'.",
                "Choose 'dreadnought', 'cruiser', or 'destroyer'.",
            )
    elif cid == "production_biomes":
        others = sorted(f.value for f in state.players if f != pid)
        if args.target_faction is not None and args.target_faction.value not in others:
            return _arg_error("production_biomes `target_faction` must be another player.", f"Choose from {others}")
    elif cid == "star_forge":
        if args.unit_type is not None and args.unit_type not in ("fighters", "destroyer"):
            return _arg_error("star_forge `unit_type` must be 'fighters' or 'destroyer'.", "Choose 'fighters' or 'destroyer'.")
    elif args.target_faction is not None:
        return _arg_error(
            "`target_faction` is only used by signal_jamming, lucky_shot, and production_biomes.",
            "Omit `target_faction` unless component_id is 'signal_jamming', 'lucky_shot', or 'production_biomes'.",
        )
    if cid not in ("lucky_shot", "star_forge") and args.unit_type is not None:
        return _arg_error(
            "`unit_type` is only used by lucky_shot and star_forge.",
            "Omit `unit_type` unless component_id is 'lucky_shot' or 'star_forge'.",
        )
    if cid == "repeal_law" and args.target:
        active_ids = [law.agenda_id for law in state.active_laws]
        if args.target not in active_ids:
            return _arg_error(
                f"'{args.target}' is not an active law.",
                f"Active laws: {_short_list(active_ids)}",
            )
    if cid == "orbital_drop" and args.target:
        mine = {p.planet_id for p in controlled_planets(state, pid)}
        if args.target not in mine:
            return _arg_error(
                f"'{args.target}' is not a planet you control.",
                f"Controlled planet_ids (not system_id): {_short_list(sorted(mine))}",
            )
    if cid == "unexpected_action" and args.target:
        tok = sorted(sid for sid, s in state.systems.items() if pid in s.command_tokens)
        if args.target not in tok:
            return _arg_error(f"No command token of yours in '{args.target}'.", f"Systems with your tokens: {tok}")
    if cid == "uprising" and args.target:
        cands = sorted(
            sid
            for sid, s in state.systems.items()
            if s.kind != "home" and any(p.owner not in (None, pid) and not p.exhausted for p in s.planets)
        )
        if args.target not in cands:
            return _arg_error(f"uprising target '{args.target}' has no ready rival planet.", f"Valid: {_short_list(cands)}")
    return None


_STRATEGY_CARD_FIELDS_HINT: dict[str, str] = {
    "leadership": "For leadership, only `card_id` and optional `tokens` ({tactic, fleet, strategy}) are used; omit all other fields.",
    "diplomacy": "For diplomacy, only `card_id`, optional `target` (system_id), optional `planets` (JSON array of <=2 exhausted planet_ids), and optional `extra` (Xxcha Peace Accords) are used; omit all other fields.",
    "politics": "For politics, only `card_id`, optional `target` (new speaker faction_id), and optional `agenda_order` (JSON array of <=2 of 'top'|'bottom') are used; omit all other fields.",
    "construction": "For construction, only `card_id`, optional `target` (planet_id), optional `extra` ('space_dock'|'pds'), and optional `pds_planet` (planet_id) are used; omit all other fields.",
    "trade": "For trade, only `card_id` and optional `players` (JSON array of rival faction_ids) or `target` (one rival faction_id) are used; omit all other fields.",
    "warfare": "For warfare, only `card_id` and optional `target` (system_id with your token, omit if none) are used; omit all other fields.",
    "technology": "For technology, only `card_id`, `target` (eligible tech_id), and optional `extra` (2nd tech_id, +6 res) are used; omit all other fields.",
    "imperial": "For imperial, only `card_id` and optional `target` (scorable public objective_id, omit if none) are used; omit all other fields.",
}


def _schema_error_hint(
    tool_name: str,
    model_cls: type[BaseModel],
    exc: ValidationError,
    raw_args: dict[str, Any] | None = None,
) -> str:
    """Return a factual schema hint tailored to common Pydantic validation errors (#13)."""
    errs = exc.errors()
    hints: list[str] = []
    if any(e.get("type") == "extra_forbidden" for e in errs):
        allowed_keys = sorted(model_cls.model_fields.keys())
        if not allowed_keys:
            hints.append(f"Allowed fields for '{tool_name}': []. Call {tool_name}({{}}).")
        else:
            hints.append(f"Allowed fields for '{tool_name}': {allowed_keys}.")
    if any(e.get("type") == "list_type" for e in errs):
        hints.append('Pass JSON arrays (e.g. ["top", "bottom"] or []), not quoted strings.')
    if tool_name == "move_ships" and any("units" in (e.get("loc") or ()) for e in errs):
        hints.append(
            "In move_ships, `units` maps ONLY space unit types (flagship, dreadnought, carrier, cruiser, destroyer, fighter, infantry) "
            "to integer counts; put planetary infantry in `pickup_infantry` as {planet_id: count}."
        )
    if tool_name == "respond_transaction" and any("decision" in (e.get("loc") or ()) for e in errs):
        hints.append(
            "`decision` must be 'accept', 'decline', or 'counter_offer' (to select an OPT_X id, call choose_option instead)."
        )
    if tool_name == "play_strategy_card" and isinstance(raw_args, dict):
        cid = str(raw_args.get("card_id") or "")
        if cid in _STRATEGY_CARD_FIELDS_HINT:
            hints.append(_STRATEGY_CARD_FIELDS_HINT[cid])
    if not hints:
        return "Check required fields and exact IDs from Block 3."
    return " ".join(hints)


def parse_tool_call(
    tool_name: str | None,
    tool_args: dict[str, Any] | None,
    decision_kind: str,
    *,
    closed_options: list[ClosedOption] | None = None,
    pending_transaction_id: str | None = None,
    aux_budget_remaining: int = 4,
    state: AuthoritativeState | None = None,
    decision: PendingDecision | None = None,
    allow_notes: bool = False,
) -> tuple[str | None, ActionCommand | dict[str, Any] | None, ValidationErrorDetail | None]:
    """Parse a raw LLM tool call into either an auxiliary request or a terminal ActionCommand.

    Returns `(call_kind, parsed_payload, error)` where `call_kind` is `"inspect"`, `"lookup_rule"`,
    `"update_notes"`, `"aux_action"`, or `"terminal"`.
    When `state` and `decision` are given, per-card/per-target arguments are validated up front so the engine
    never silently substitutes a default target (e.g. Technology researching the first eligible tech).
    """
    base_allowed = ALLOWED_TOOLS_BY_DECISION.get(decision_kind, ())
    allowed = (*base_allowed, SCRATCHPAD_TOOL_NAME) if (allow_notes and base_allowed) else base_allowed
    if not tool_name:
        opt_suffix = (
            f" Valid option_ids for choose_option: {[o.option_id for o in closed_options[:12]]}"
            if closed_options
            else ""
        )
        return None, None, ValidationErrorDetail(
            error="NO_TOOL_CALL",
            detail="You did not invoke any tool. Call exactly one allowed tool.",
            hint=f"Allowed tool(s) for '{decision_kind}': {list(allowed)}.{opt_suffix}",
        )
    if tool_name == "__AMBIGUOUS__":
        names = (tool_args or {}).get("tools", [])
        return None, None, ValidationErrorDetail(
            error="AMBIGUOUS_TOOL_CALL",
            detail=f"Your reply contains several different tool calls {names}; only one may be executed.",
            hint="Reply with exactly ONE tool call (use the native tool-calling interface).",
        )
    if tool_name == "__MALFORMED_JSON__":
        raw_t = (tool_args or {}).get("raw_tool", "unknown")
        err_msg = (tool_args or {}).get("error", "JSON decode error")
        return None, None, ValidationErrorDetail(
            error="MALFORMED_TOOL_JSON",
            detail=f"Truncated or invalid JSON arguments for tool '{raw_t}': {err_msg}",
            hint=f"Emit complete, valid JSON for one of: {list(allowed)}",
        )
    registry = (
        {**TOOL_MODEL_REGISTRY, **OPTIONAL_TOOL_MODEL_REGISTRY} if allow_notes else TOOL_MODEL_REGISTRY
    )
    if tool_name not in registry:
        return None, None, ValidationErrorDetail(
            error="UNKNOWN_TOOL",
            detail=f"Unknown tool '{tool_name}'.",
            hint=f"Allowed tool(s) for '{decision_kind}': {list(allowed)}",
        )
    if (
        tool_name == "produce_units"
        and decision_kind == "resolve_secondary"
        and decision is not None
        and decision.context.get("card_id") != StrategyCardId.WARFARE.value
    ):
        return None, None, ValidationErrorDetail(
            error="WRONG_PHASE",
            detail="produce_units is only valid for the Warfare secondary.",
            hint="Use choose_option with an exact OPT id.",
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

    model_cls, _ = registry[tool_name]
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
            hint=_schema_error_hint(tool_name, model_cls, exc, raw_args),
        )

    # Auxiliary tools
    if isinstance(parsed, InspectSystemArgs):
        return "inspect", {"system_id": parsed.system_id}, None
    if isinstance(parsed, LookupRuleArgs):
        return "lookup_rule", {"query": parsed.query}, None
    if isinstance(parsed, UpdateNotesArgs):
        return "update_notes", {"notes": parsed.notes}, None
    if isinstance(parsed, SendMessageArgs):
        return (
            "aux_action",
            SendMessageAction(channel=parsed.channel, recipients=parsed.recipients, content=parsed.content),
            None,
        )
    if isinstance(parsed, ProposeTransactionArgs):
        if state is not None:
            me = decision.player_id if decision is not None else None
            valid_t = sorted(f.value for f in state.players if f != me)
            if parsed.target_player.value not in valid_t:
                return None, None, ValidationErrorDetail(
                    error="INVALID_TOOL_ARGS",
                    detail=f"target_player '{parsed.target_player.value}' is not another player in this match.",
                    hint=f"Choose from {valid_t}",
                )
        return (
            "aux_action",
            ProposeTransactionAction(
                target_player=parsed.target_player,
                offer=parsed.offer,
                request=parsed.request,
                non_binding_note=parsed.non_binding_note,
                note_origin="model",  # parsed from the model's own tool call (never a harness template)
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
                    note_origin="model",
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
        if decision_kind == "resolve_secondary":
            # Custom Warfare secondary build at the home Space Dock (closed options only list a few templates)
            return (
                "terminal",
                ResolveSecondaryAction(
                    card_id=StrategyCardId.WARFARE,
                    accept=True,
                    spend_planets=parsed.spend_planets or [],
                    spend_trade_goods=parsed.spend_trade_goods,
                    params={"builds": [b.model_dump(mode="json") for b in parsed.builds]},
                ),
                None,
            )
        return (
            "terminal",
            ProduceUnitsAction(
                builds=parsed.builds,
                spend_planets=parsed.spend_planets or [],
                spend_trade_goods=parsed.spend_trade_goods,
            ),
            None,
        )
    if isinstance(parsed, PlayStrategyCardArgs):
        if state is not None and decision is not None:
            v_err = _validate_strategy_args(state, decision.player_id, parsed)
            if v_err is not None:
                return None, None, v_err
        return "terminal", StrategicAction(card_id=parsed.card_id, params=_translate_strategy_params(parsed)), None
    if isinstance(parsed, PlayComponentArgs):
        if state is not None and decision is not None:
            c_err = _validate_component_args(state, decision.player_id, parsed)
            if c_err is not None:
                return None, None, c_err
        return "terminal", ComponentAction(component_id=parsed.component_id, params=_translate_component_params(parsed)), None
    if isinstance(parsed, AssignCombatHitsArgs):
        return (
            "terminal",
            CombatDecisionAction(
                assign_hits=parsed.assign_hits,
                use_shields_holding=parsed.use_shields_holding,
                use_maneuvering_jets=parsed.use_maneuvering_jets,
            ),
            None,
        )
    if isinstance(parsed, RedistributeTokensArgs):
        return (
            "terminal",
            RedistributeTokensAction(tactic=parsed.tactic, fleet=parsed.fleet, strategy=parsed.strategy),
            None,
        )
    if isinstance(parsed, VoteAgendaArgs):
        # Imperial Rider is no longer played on the vote turn (LRR 8.22): it has its own reactive window.
        if parsed.outcome is not None and not parsed.votes:
            return None, None, ValidationErrorDetail(
                error="INVALID_TOOL_ARGS",
                detail=f"Voting for '{parsed.outcome}' requires `votes` >= 1 (influence to spend).",
                hint="To abstain call vote_agenda({}) (omit outcome).",
            )
        if parsed.outcome is None and parsed.votes:
            return None, None, ValidationErrorDetail(
                error="INVALID_TOOL_ARGS",
                detail=f"You set votes={parsed.votes} but no `outcome`.",
                hint='Set "outcome" to a valid outcome, or abstain with vote_agenda({}).',
            )
        return (
            "terminal",
            VoteAgendaAction(
                outcome=parsed.outcome,
                votes=parsed.votes if parsed.outcome is not None else None,
            ),
            None,
        )
    if isinstance(parsed, PassTurnArgs):
        return "terminal", PassTurnAction(), None

    return None, None, ValidationErrorDetail(error="INTERNAL_ERROR", detail=f"Unhandled tool '{tool_name}'.")
