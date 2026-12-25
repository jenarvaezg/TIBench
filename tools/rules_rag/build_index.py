"""Builds chunks.jsonl (git-ignored) from everything under sources/.

Run: python3 -I tools/rules_rag/build_index.py
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "sources"
OUT = ROOT / "chunks.jsonl"
MAX = 1800  # chars per chunk (soft)

OFFICIAL = {"base", "pok", "codex1", "codex2", "codex3", "codex4", "thunders_edge"}

PDF_LABELS = {
    "ti10_pok_living_rules_reference_20_web": ("pdf-lrr", "Living Rules Reference 2.0 (oficial PDF)"),
    "ti10_rulebook_web-good": ("pdf-rulebook", "Rules Reference base (PDF)"),
    "ti-k0289_learn_to_play_2020_web": ("pdf-ltp", "Learn to Play (PDF)"),
    "ti_codex_1_rules_compressed": ("codex", "Codex I: Ordinian (reglas)"),
    "ti_codex_1_cards_crop_marks": ("codex", "Codex I: cartas"),
    "ti_codex_ii_rules_web": ("codex", "Codex II: Affinity (reglas)"),
    "ti_codex_2_cards": ("codex", "Codex II: cartas"),
    "ti_codex_volume_3_vigil_v2_1-compressed": ("codex", "Codex III: Vigil (reglas)"),
    "ti_codex_3_cards": ("codex", "Codex III: cartas"),
    "ti_codex_4_rules": ("codex", "Codex IV: Liberation (reglas)"),
    "ti_codex_4_cards": ("codex", "Codex IV: cartas"),
    "codex_45_technology_card_updates": ("codex", "Codex 4.5: actualización de tecnologías"),
    "ti4_omega_technologies": ("codex", "Omega technologies"),
    "te_rulebook_web": ("te", "Thunder's Edge rulebook"),
    "te_twilights_fall_rulebook_web": ("te", "Thunder's Edge: Twilight's Fall rulebook"),
}


def split_long(text, limit=MAX):
    """Split on paragraph boundaries into pieces under ~limit chars."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n(?=\S)", text):
        if cur and len(cur) + len(para) > limit:
            parts.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        parts.append(cur)
    return parts


def lrr_chunks():
    text = (SRC / "lrr_ti4rules.md").read_text(encoding="utf-8")
    for sec in re.split(r"\n(?=## )", text):
        sec = sec.strip()
        if not sec.startswith("## "):
            continue
        head = sec.splitlines()[0][3:].strip()
        for i, piece in enumerate(split_long(sec)):
            body = piece if i == 0 else f"## {head} (cont.)\n{piece}"
            yield dict(src="lrr", title=f"LRR {head}", cite=f"LRR §{head}", text=body)


def faq_chunks():
    # Community "Unofficially Official FAQ" v3.1.1
    text = (SRC / "faq" / "community_faq.txt").read_text(encoding="utf-8").replace("﻿", "")
    section = "General"
    for block in re.split(r"\n\s*\n(?=Q:)|\n(?=Q:)", text):
        block = block.strip()
        if not block:
            continue
        # a block may end with a new section header line (no Q/A) -> track it
        lines = block.splitlines()
        if not block.startswith("Q:"):
            section = lines[-1].strip() or section
            continue
        # trailing short line w/o punctuation = next section header
        tail = lines[-1].strip()
        if len(lines) > 2 and tail and len(tail) < 40 and not tail.startswith(("A:", "Q:")) and not tail.endswith((".", "?", ")")):
            body = "\n".join(lines[:-1])
            next_section = tail
        else:
            body, next_section = block, None
        body = re.sub(r"\n\s*\n+", "\n", body)
        yield dict(src="faq", title=f"FAQ comunitario v3.1.1 — {section}",
                   cite=f"Unofficially Official FAQ v3.1.1 ({section})", text=body)
        if next_section:
            section = next_section

    # ti4rules.github.io errata + FAQ page
    text = (SRC / "faq" / "ti4rules_faq_errata.md").read_text(encoding="utf-8")
    top = "Errata"
    for sec in re.split(r"\n(?=#{1,2} )", text):
        sec = sec.strip()
        if sec.startswith("# "):
            top = sec.splitlines()[0][2:].strip()
            rest = "\n".join(sec.splitlines()[1:]).strip()
            if not rest:
                continue
            sec = rest
        head = sec.splitlines()[0].lstrip("# ").strip()
        for piece in split_long(re.sub(r"\n\s*\n+", "\n", sec)):
            yield dict(src="faq", title=f"ti4rules {top}: {head}", cite=f"ti4rules.github.io FAQ/Errata — {head}", text=piece)


def pdf_chunks():
    for f in sorted((SRC / "text").glob("*.txt")):
        src, label = PDF_LABELS.get(f.stem, ("pdf", f.stem))
        for page in re.split(r"\n\n=== .*? \| page (?=\d+ ===)", f.read_text(encoding="utf-8")):
            m = re.match(r"(\d+) ===\n(.*)", page, re.S)
            if not m:
                continue
            num, body = m.group(1), m.group(2).strip()
            if len(body) < 80:
                continue
            for j, piece in enumerate(split_long(body, 2200)):
                yield dict(src=src, title=f"{label} p.{num}" + (f" ({j+1})" if j else ""),
                           cite=f"{label}, pág. {num}", text=piece)


TEXT_KEYS = ["text", "text1", "text2", "windowEffect", "permanentEffect", "abilityText", "ability",
             "resolution", "primaryTexts", "secondaryTexts", "description", "notes", "window", "abilityWindow",
             "target", "phase", "points", "requirements", "types", "faction", "abilityName", "synergy"]


def render(d):
    out = []
    for k in TEXT_KEYS:
        v = d.get(k)
        if v in (None, "", [], {}):
            continue
        if isinstance(v, list):
            v = " | ".join(map(str, v))
        if isinstance(v, dict):
            v = json.dumps(v, ensure_ascii=False)
        out.append(f"{k}: {v}")
    return "\n".join(out)


def _index_by_id():
    """id/alias -> 'Name: text' for abilities, techs, leaders, promissories, units (to inline into factions)."""
    idx = {}
    for f in (SRC / "cards_json").glob("*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        for d in (data if isinstance(data, list) else list(data.values())):
            if not isinstance(d, dict):
                continue
            key = d.get("id") or d.get("alias")
            txt = d.get("text") or d.get("abilityText") or d.get("permanentEffect") or d.get("windowEffect") or d.get("ability") or ""
            win = d.get("window") or d.get("abilityWindow") or ""
            if key and d.get("source") in OFFICIAL:
                idx[key] = f"{d.get('name') or key}: {(win + ' ') if win else ''}{txt}".strip()
    return idx


def card_chunks():
    idx = _index_by_id()
    for f in sorted((SRC / "cards_json").glob("*.json")):
        kind = f.stem.split("_")[0]
        kind = {"action": "action card", "public": "public objective", "secret": "secret objective",
                "promissory": "promissory note", "strategy": "strategy card", "technologies": "technology",
                "factions": "faction", "units": "unit", "leaders": "leader", "abilities": "faction ability",
                "agendas": "agenda", "relics": "relic", "explores": "exploration card",
                "breakthroughs": "breakthrough", "rules": "rule"}.get(kind, kind)
        data = json.loads(f.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else list(data.values())
        for d in items:
            if not isinstance(d, dict) or d.get("source") not in OFFICIAL:
                continue
            name = d.get("name") or d.get("factionName") or d.get("title") or d.get("id")
            if kind == "faction":
                body = "\n".join(filter(None, [
                    f"Faction: {d.get('factionName')} ({d.get('alias')})",
                    f"Commodities: {d.get('commodities')}",
                    f"Home system: {d.get('homeSystem')} planets: {d.get('homePlanets')}",
                    f"Starting tech: {d.get('startingTech')}" if d.get("startingTech") else "",
                    f"Starting fleet: {d.get('startingFleet')}" if d.get("startingFleet") else "",
                    f"Abilities (ids): {d.get('abilities')}",
                    f"Faction techs (ids): {d.get('factionTech')}",
                    f"Leaders (ids): {d.get('leaders')}",
                    f"Promissory: {d.get('promissoryNotes')}" if d.get("promissoryNotes") else "",
                    f"Units: {d.get('units')}" if d.get("units") else "",
                ]))
                details = [f"- {idx[i]}" for i in (d.get("abilities") or []) + (d.get("factionTech") or []) + (d.get("leaders") or []) + (d.get("promissoryNotes") or []) + [u for u in (d.get("units") or []) if "_" in u] if i in idx]
                if details:
                    body += "\nDetails:\n" + "\n".join(details)
            elif kind == "unit":
                body = "\n".join(filter(None, [
                    f"Unit: {name} [{d.get('baseType')}] faction={d.get('faction', 'generic')}",
                    f"cost={d.get('cost')} combat={d.get('combatHitsOn')}x{d.get('combatDieCount', 1)} move={d.get('moveValue')} capacity={d.get('capacityValue')}",
                    f"AFB={d.get('afbHitsOn')}x{d.get('afbDieCount')}" if d.get("afbHitsOn") else "",
                    f"Bombardment={d.get('bombardHitsOn')}x{d.get('bombardDieCount')}" if d.get("bombardHitsOn") else "",
                    f"Space cannon={d.get('spaceCannonHitsOn')}x{d.get('spaceCannonDieCount')}" if d.get("spaceCannonHitsOn") else "",
                    "Sustain damage" if d.get("sustainDamage") else "",
                    "Planetary shield" if d.get("planetaryShield") else "",
                    f"Production={d.get('productionValue')}" if d.get("productionValue") else "",
                    f"Upgrade requires: {d.get('requiredTechId')}" if d.get("requiredTechId") else "",
                    f"Ability: {d.get('ability')}" if d.get("ability") else "",
                ]))
            else:
                body = f"{kind.title()}: {name}\n" + render(d)
            yield dict(src="cards", title=f"{kind}: {name} [{d.get('source')}]",
                       cite=f"Carta ({kind}) \"{name}\" — {d.get('source')}", text=body)


def main(out=OUT):
    n, seen = 0, set()
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for gen in (lrr_chunks, faq_chunks, pdf_chunks, card_chunks):
            c = 0
            for ch in gen():
                key = (ch["title"], ch["text"])
                if key in seen:
                    continue
                seen.add(key)
                ch["id"] = n
                fh.write(json.dumps(ch, ensure_ascii=False) + "\n")
                n += 1
                c += 1
            print(f"{gen.__name__:12s} {c}")
    tmp.replace(out)
    print("total", n, "->", out)


if __name__ == "__main__":
    main()
