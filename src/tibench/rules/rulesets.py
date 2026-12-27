"""Closed, immutable ruleset presets for TI4-Bench (issue #23).

Each preset fixes the exact catalog (factions, action cards + copy counts, objectives, agendas,
technologies, promissory notes) and engine feature flags so tournament ratings remain comparable.
Logs without ``engine_config.ruleset`` are interpreted as ``lite-1``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from tibench.rules.cards import ACTION_CARDS, AGENDAS, OBJECTIVES, PROMISSORY_NOTES
from tibench.rules.factions import FACTION_ORDER_4P, FACTION_ORDER_6P, FACTIONS
from tibench.rules.techs import TECHNOLOGIES
from tibench.rules.types import FactionId, ObjectiveStage, PromissoryNoteType

DEFAULT_RULESET = "lite-1"


@dataclass(frozen=True, slots=True)
class RulesetFlags:
    """Engine mechanics toggles controlled solely by closed ruleset presets."""

    war_sun: bool = False
    faction_techs: bool = False
    faction_promissory_notes: bool = False
    exploration: bool = False
    leaders: bool = False
    mechs: bool = False
    relics: bool = False


@dataclass(frozen=True, slots=True)
class RulesetDef:
    """Immutable definition of a named TI4-Bench ruleset."""

    name: str
    label: str
    description: str
    implemented: bool
    factions: tuple[FactionId, ...]
    action_cards: tuple[tuple[str, int], ...]
    stage_i_objectives: tuple[str, ...]
    stage_ii_objectives: tuple[str, ...]
    secret_objectives: tuple[str, ...]
    agendas: tuple[str, ...]
    technologies: tuple[str, ...]
    promissory_notes: tuple[PromissoryNoteType, ...]
    flags: RulesetFlags = RulesetFlags()

    def build_action_card_deck(self) -> list[str]:
        """Return the unshuffled list of action card IDs in deterministic catalog order."""
        deck: list[str] = []
        for card_id, copies in self.action_cards:
            deck.extend([card_id] * copies)
        return deck


# ---------------------------------------------------------------------------
# Baseline lite-1 catalog (exact TI4-Lite v1, SPEC §3 — bit-for-bit frozen)
# ---------------------------------------------------------------------------

_LITE_1_FACTIONS: tuple[FactionId, ...] = tuple(FACTION_ORDER_6P)
_LITE_1_ACTION_CARDS: tuple[tuple[str, int], ...] = (
    ("sabotage", 4),
    ("direct_hit", 4),
    ("morale_boost", 2),
    ("shields_holding", 2),
    ("skilled_retreat", 2),
    ("flank_speed", 2),
    ("unexpected_action", 2),
    ("imperial_rider", 2),
    ("mining_initiative", 1),
    ("focused_research", 1),
    ("rise_of_a_messiah", 1),
    ("uprising", 1),
    ("signal_jamming", 1),
    ("cripple_defenses", 1),
    ("parley", 1),
    ("public_disgrace", 1),
    ("veto", 1),
    ("bribery", 1),
)
_LITE_1_STAGE_I: tuple[str, ...] = tuple(
    oid for oid, obj in OBJECTIVES.items() if obj.stage == ObjectiveStage.STAGE_I
)
_LITE_1_STAGE_II: tuple[str, ...] = tuple(
    oid for oid, obj in OBJECTIVES.items() if obj.stage == ObjectiveStage.STAGE_II
)
_LITE_1_SECRETS: tuple[str, ...] = (
    "destroy_their_greatest_ship",
    "spark_a_rebellion",
    "make_an_example_of_their_world",
    "turn_their_fleets_to_dust",
    "unveil_flagship",
    "become_the_gatekeeper",
    "control_the_region",
    "occupy_the_seat_of_the_empire",
    "learn_the_secrets_of_the_cosmos",
    "form_a_spy_network",
)
_LITE_1_AGENDAS: tuple[str, ...] = (
    "anti_intellectual_revolution",
    "fleet_regulations",
    "holy_planet_of_ixth",
    "minister_of_commerce",
    "minister_of_peace",
    "enforced_travel_ban",
    "shared_research",
    "economic_equality",
    "incentive_program",
    "mutiny",
    "seed_of_an_empire",
    "subsidized_studies",
    "arms_reduction",
    "core_mining",
    "colonial_redistribution",
)
_LITE_1_TECHS: tuple[str, ...] = (
    "antimass_deflectors",
    "gravity_drive",
    "plasma_scoring",
    "duranium_armor",
    "sarween_tools",
    "graviton_laser_system",
    "neural_motivator",
    "hyper_metabolism",
    "carrier_ii",
    "dreadnought_ii",
    "cruiser_ii",
    "pds_ii",
)
_LITE_1_PROMISSORY: tuple[PromissoryNoteType, ...] = (
    PromissoryNoteType.SUPPORT_FOR_THE_THRONE,
    PromissoryNoteType.CEASEFIRE,
    PromissoryNoteType.TRADE_AGREEMENT,
    PromissoryNoteType.POLITICAL_SECRET,
)

# ---------------------------------------------------------------------------
# Expanded lite-2 catalog (TI4-Lite v2, issues #24-#28)
# ---------------------------------------------------------------------------

_LITE_2_FACTIONS: tuple[FactionId, ...] = _LITE_1_FACTIONS + (
    FactionId.WINNU,
    FactionId.MENTAK,
)

_LITE_2_ACTION_CARDS: tuple[tuple[str, int], ...] = (
    ("sabotage", 4),
    ("direct_hit", 4),
    ("morale_boost", 2),
    ("shields_holding", 2),
    ("skilled_retreat", 2),
    ("flank_speed", 2),
    ("unexpected_action", 2),
    ("imperial_rider", 1),
    ("leadership_rider", 1),
    ("diplomacy_rider", 1),
    ("politics_rider", 1),
    ("construction_rider", 1),
    ("trade_rider", 1),
    ("warfare_rider", 1),
    ("technology_rider", 1),
    ("mining_initiative", 1),
    ("focused_research", 1),
    ("rise_of_a_messiah", 1),
    ("uprising", 1),
    ("signal_jamming", 1),
    ("cripple_defenses", 1),
    ("parley", 1),
    ("public_disgrace", 1),
    ("veto", 1),
    ("bribery", 1),
    ("economic_initiative", 1),
    ("industrial_initiative", 1),
    ("lucky_shot", 1),
    ("repeal_law", 1),
    ("emergency_repairs", 1),
    ("bunker", 1),
    ("disable", 1),
    ("fire_team", 1),
    ("maneuvering_jets", 2),
    ("distinguished_councilor", 1),
)

_LITE_2_SECRETS: tuple[str, ...] = _LITE_1_SECRETS + (
    "cut_supply_lines",
    "establish_a_perimeter",
    "forge_an_alliance",
    "fuel_the_war_machine",
    "gather_a_mighty_fleet",
    "master_the_laws_of_physics",
    "mine_rare_metals",
    "monopolize_production",
    "threaten_enemies",
)

_LITE_3_SECRETS: tuple[str, ...] = _LITE_2_SECRETS + (
    "adapt_new_strategies",
)

_LITE_2_AGENDAS: tuple[str, ...] = _LITE_1_AGENDAS + (
    "conventions_of_war",
    "executive_sanctions",
    "minister_of_exploration",
    "minister_of_policy",
    "regulated_conscription",
    "archived_secret",
    "compensated_disarmament",
    "public_execution",
    "swords_to_plowshares",
    "unconventional_measures",
)

_LITE_3_AGENDAS: tuple[str, ...] = _LITE_2_AGENDAS + (
    "publicize_weapon_schematics",
)

# ---------------------------------------------------------------------------
# Expanded lite-3 catalog (TI4-Lite v3, issue #29)
# ---------------------------------------------------------------------------

_LITE_3_FACTIONS: tuple[FactionId, ...] = _LITE_2_FACTIONS + (
    FactionId.MUAAT,
)

_LITE_3_TECHS: tuple[str, ...] = _LITE_1_TECHS + (
    "fleet_logistics",
    "light_wave_deflector",
    "dacxive_animators",
    "x89_bacterial_weapon",
    "magen_defense_grid",
    "assault_cannon",
    "transit_diodes",
    "integrated_economy",
    "fighter_ii",
    "infantry_ii",
    "destroyer_ii",
    "space_dock_ii",
    "war_sun",
    # 18 faction technologies
    "advanced_carrier_ii",
    "spec_ops_ii",
    "production_biomes",
    "quantum_datahub_node",
    "l4_disruptors",
    "non_euclidean_shielding",
    "e_res_siphons",
    "spatial_conduit_cylinder",
    "valkyrie_particle_weave",
    "exotrireme_ii",
    "instinct_training",
    "nullification_field",
    "lazax_gate_folding",
    "hegemonic_trade_policy",
    "salvage_operations",
    "mirror_computing",
    "magmus_reactor",
    "prototype_war_sun_ii",
)


RULESETS: dict[str, RulesetDef] = {
    "lite-1": RulesetDef(
        name="lite-1",
        label="TI4-Lite v1",
        description="TI4-Lite v1 baseline (6 factions, 18 action cards / 30 copies, 10 secrets, 15 agendas, 12 techs).",
        implemented=True,
        factions=_LITE_1_FACTIONS,
        action_cards=_LITE_1_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_1_SECRETS,
        agendas=_LITE_1_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(),
    ),
    "lite-2": RulesetDef(
        name="lite-2",
        label="TI4-Lite v2",
        description="TI4-Lite v2: lite-1 + expanded secrets, riders, action cards, agendas, and 8-faction pool with Winnu & Mentak (#14, #24-#28).",
        implemented=True,
        factions=_LITE_2_FACTIONS,
        action_cards=_LITE_2_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_2_SECRETS,
        agendas=_LITE_2_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(),
    ),
    "lite-3": RulesetDef(
        name="lite-3",
        label="TI4-Lite v3",
        description="TI4-Lite v3: lite-2 + full base technologies, faction technologies, faction promissory notes, War Sun & Muaat (#29).",
        implemented=True,
        factions=_LITE_3_FACTIONS,
        action_cards=_LITE_2_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_3_SECRETS,
        agendas=_LITE_3_AGENDAS,
        technologies=_LITE_3_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(war_sun=True, faction_techs=True, faction_promissory_notes=True),
    ),
    "base": RulesetDef(
        name="base",
        label="TI4 Base",
        description="Full Twilight Imperium 4th Edition base game (#30).",
        implemented=False,
        factions=_LITE_1_FACTIONS,
        action_cards=_LITE_1_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_1_SECRETS,
        agendas=_LITE_1_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(war_sun=True, faction_techs=True, faction_promissory_notes=True),
    ),
    "pok": RulesetDef(
        name="pok",
        label="TI4 + Prophecy of Kings",
        description="TI4 Base + Prophecy of Kings expansion (#31).",
        implemented=False,
        factions=_LITE_1_FACTIONS,
        action_cards=_LITE_1_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_1_SECRETS,
        agendas=_LITE_1_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(
            war_sun=True,
            faction_techs=True,
            faction_promissory_notes=True,
            exploration=True,
            leaders=True,
            mechs=True,
            relics=True,
        ),
    ),
    "te": RulesetDef(
        name="te",
        label="TI4 + PoK + Thunder's Edge",
        description="TI4 Base + Prophecy of Kings + Thunder's Edge (#32).",
        implemented=False,
        factions=_LITE_1_FACTIONS,
        action_cards=_LITE_1_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_1_SECRETS,
        agendas=_LITE_1_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(
            war_sun=True,
            faction_techs=True,
            faction_promissory_notes=True,
            exploration=True,
            leaders=True,
            mechs=True,
            relics=True,
        ),
    ),
    "twilights_fall": RulesetDef(
        name="twilights_fall",
        label="Twilight's Fall",
        description="Standalone Twilight's Fall mode (not comparable with standard rulesets, #32).",
        implemented=False,
        factions=_LITE_1_FACTIONS,
        action_cards=_LITE_1_ACTION_CARDS,
        stage_i_objectives=_LITE_1_STAGE_I,
        stage_ii_objectives=_LITE_1_STAGE_II,
        secret_objectives=_LITE_1_SECRETS,
        agendas=_LITE_1_AGENDAS,
        technologies=_LITE_1_TECHS,
        promissory_notes=_LITE_1_PROMISSORY,
        flags=RulesetFlags(
            war_sun=True,
            faction_techs=True,
            faction_promissory_notes=True,
            exploration=True,
            leaders=True,
            mechs=True,
            relics=True,
        ),
    ),
}


def all_ruleset_names() -> tuple[str, ...]:
    """All registered ruleset names (implemented and roadmap)."""
    return tuple(RULESETS.keys())


def implemented_ruleset_names() -> tuple[str, ...]:
    """Ruleset names playable by the engine right now."""
    return tuple(name for name, rs in RULESETS.items() if rs.implemented)


def get_ruleset(name: str, *, require_implemented: bool = True) -> RulesetDef:
    """Resolve a ruleset name to its immutable RulesetDef."""
    norm = (name or "").strip().lower()
    if norm not in RULESETS:
        raise ValueError(
            f"Unknown ruleset {name!r}. Valid rulesets: {', '.join(all_ruleset_names())}."
        )
    rs = RULESETS[norm]
    if require_implemented and not rs.implemented:
        raise ValueError(
            f"Ruleset {rs.name!r} ({rs.label}) is not yet implemented. "
            f"Playable rulesets: {', '.join(implemented_ruleset_names())}."
        )
    return rs


def select_factions_for_match(ruleset: str, num_players: int, seed: int) -> list[FactionId]:
    """Deterministically select `num_players` factions from `ruleset`'s pool for a single match.

    For `lite-1`, returns the exact frozen `FACTION_ORDER_4P` / `FACTION_ORDER_6P` for bit-for-bit
    replay compatibility. For rulesets with a faction pool larger than `num_players` (e.g. `lite-2`),
    draws `num_players` distinct factions deterministically from `rs.factions` using `(ruleset, num_players, seed)`.
    """
    if num_players not in (4, 6):
        raise ValueError(f"Expected 4 or 6 players, got {num_players}")
    rs = get_ruleset(ruleset, require_implemented=False)
    if rs.name == "lite-1":
        return list(FACTION_ORDER_6P if num_players == 6 else FACTION_ORDER_4P)
    pool = list(rs.factions)
    if len(pool) == num_players:
        return pool
    digest = hashlib.sha256(f"tibench-factions:{rs.name}:{num_players}:{seed}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    rng.shuffle(pool)
    return pool[:num_players]


def select_factions_for_seeds(ruleset: str, num_players: int, seeds: list[int]) -> dict[int, list[FactionId]]:
    """Deterministically select `num_players` factions per seed block, balancing pool exposure across seeds.

    For `lite-1`, every seed uses `FACTION_ORDER_4P` / `FACTION_ORDER_6P`.
    For rulesets with a larger faction pool (e.g. `lite-2`), each seed draws `num_players` distinct
    factions prioritizing those with the fewest appearances so far (ties broken deterministically by seed),
    so multi-seed tournaments cover the whole faction pool as evenly as mathematically possible while
    preserving exact duplicate-bridge rotation inside each seed block.
    """
    if num_players not in (4, 6):
        raise ValueError(f"Expected 4 or 6 players, got {num_players}")
    rs = get_ruleset(ruleset, require_implemented=False)
    unique_seeds = list(dict.fromkeys(seeds))
    if rs.name == "lite-1":
        fixed = list(FACTION_ORDER_6P if num_players == 6 else FACTION_ORDER_4P)
        return {s: list(fixed) for s in unique_seeds}
    pool = list(rs.factions)
    if len(pool) == num_players:
        return {s: list(pool) for s in unique_seeds}
    counts: dict[FactionId, int] = {fid: 0 for fid in pool}
    out: dict[int, list[FactionId]] = {}
    for s in unique_seeds:
        digest = hashlib.sha256(f"tibench-seed-factions:{rs.name}:{num_players}:{s}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        # Shuffle tie-breaker order deterministically for this seed, then sort by least appearances so far.
        shuffled = list(pool)
        rng.shuffle(shuffled)
        shuffled.sort(key=lambda fid: counts[fid])
        chosen = shuffled[:num_players]
        # Randomize seat order of the chosen factions deterministically for this seed
        rng.shuffle(chosen)
        for fid in chosen:
            counts[fid] += 1
        out[s] = chosen
    return out


def validate_ruleset_catalog(rs: RulesetDef, *, min_seats: int = 6) -> list[str]:
    """Validate internal consistency of a RulesetDef against the rules catalog.

    Returns a list of error strings (empty means valid).
    """
    errors: list[str] = []
    if len(rs.factions) < min_seats:
        errors.append(f"{rs.name}: needs at least {min_seats} factions, got {len(rs.factions)}")
    if len(set(rs.factions)) != len(rs.factions):
        errors.append(f"{rs.name}: duplicate factions in pool")
    for fid in rs.factions:
        if fid not in FACTIONS:
            errors.append(f"{rs.name}: unknown faction {fid!r}")

    seen_ac: set[str] = set()
    for cid, copies in rs.action_cards:
        if cid in seen_ac:
            errors.append(f"{rs.name}: duplicate action card {cid!r}")
        seen_ac.add(cid)
        if cid not in ACTION_CARDS:
            errors.append(f"{rs.name}: unknown action card {cid!r}")
        if copies < 1:
            errors.append(f"{rs.name}: action card {cid!r} must have copies >= 1, got {copies}")
    if not rs.action_cards:
        errors.append(f"{rs.name}: empty action_cards deck")

    for label, oids, allowed_stages in (
        ("stage_i_objectives", rs.stage_i_objectives, (ObjectiveStage.STAGE_I,)),
        ("stage_ii_objectives", rs.stage_ii_objectives, (ObjectiveStage.STAGE_II,)),
        (
            "secret_objectives",
            rs.secret_objectives,
            (ObjectiveStage.SECRET_ACTION, ObjectiveStage.SECRET_STATUS),
        ),
    ):
        if len(set(oids)) != len(oids):
            errors.append(f"{rs.name}: duplicate entries in {label}")
        for oid in oids:
            obj = OBJECTIVES.get(oid)
            if obj is None:
                errors.append(f"{rs.name}: unknown objective {oid!r} in {label}")
            elif obj.stage not in allowed_stages:
                errors.append(f"{rs.name}: objective {oid!r} has wrong stage {obj.stage} for {label}")
    if len(rs.stage_i_objectives) < 5:
        errors.append(f"{rs.name}: stage_i_objectives needs >= 5 cards, got {len(rs.stage_i_objectives)}")
    if len(rs.stage_ii_objectives) < 5:
        errors.append(f"{rs.name}: stage_ii_objectives needs >= 5 cards, got {len(rs.stage_ii_objectives)}")
    if len(rs.secret_objectives) < min_seats:
        errors.append(f"{rs.name}: secret_objectives needs >= {min_seats} cards, got {len(rs.secret_objectives)}")

    if len(set(rs.agendas)) != len(rs.agendas):
        errors.append(f"{rs.name}: duplicate agendas")
    for aid in rs.agendas:
        if aid not in AGENDAS:
            errors.append(f"{rs.name}: unknown agenda {aid!r}")
    if not rs.agendas:
        errors.append(f"{rs.name}: empty agendas deck")

    if len(set(rs.technologies)) != len(rs.technologies):
        errors.append(f"{rs.name}: duplicate technologies")
    for tid in rs.technologies:
        if tid not in TECHNOLOGIES:
            errors.append(f"{rs.name}: unknown technology {tid!r}")
    if not rs.technologies:
        errors.append(f"{rs.name}: empty technologies catalog")

    if len(set(rs.promissory_notes)) != len(rs.promissory_notes):
        errors.append(f"{rs.name}: duplicate promissory_notes")
    for pn in rs.promissory_notes:
        if pn not in PROMISSORY_NOTES:
            errors.append(f"{rs.name}: unknown promissory note {pn!r}")

    return errors
