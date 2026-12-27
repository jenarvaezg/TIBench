// Main application controller for TI4-Bench 3D Live Tabletop Viewer.

import {
  FACTIONS,
  STRATEGY_CARDS,
  STRATEGY_CARD_ORDER,
  TECHNOLOGIES,
  TECH_COLOR_HEX,
  ACTION_CARDS,
  OBJECTIVES,
  AGENDAS,
  PROMISSORY_NOTES,
  UNIT_INFO,
  UNIT_ABBR,
  TRAIT_COLORS,
} from "./catalog.js";
import {
  MatchStore,
  computePlayerSummary,
  formatBundleText,
  formatEventText,
} from "./state_engine.js";
import { esc, upperEsc, safeLogUrl } from "./sanitize.js";
import { fingerprintOf, isReplacedLog, probeLogSources, sliceCompleteLines } from "./log_text.js";
import { GalaxyRenderer3D, MiniPreviewRenderer, axialToWorld } from "./renderer3d.js";
import {
  UNIT_SLOTS,
  UNIT_SLOT_MAP,
  COMMUNITY_MODEL_REFERENCES,
  parseModelFile,
  CustomModelStore,
} from "./model_loader.js";

const store = new MatchStore();
const customModelStore = new CustomModelStore();
let renderer = null;
let previewRenderer = null;

// Hangar 3D / STL Customizer UI state
let hangarOpen = false;
let hangarScope = "global"; // "global" or factionId ("sol", "hacan", ...)
let hangarUnit = "flagship";
let customRecords = new Map(); // slotKey -> { slotKey, filename, buffer, upAxis, yawSteps, scaleMult }

let currentIdx = 0;
let currentFrame = null;
let selectedSystemId = null;
let spotlightFaction = null;
let eventFilter = "all";
let chartMetric = "vp";
let autoFollow = false;
let matOpenFaction = null;

let hudOptions = {
  labels: true,
  fleets: true,
};

let playTimer = null;
let activeLogUrl = null;
let liveTimer = null;
let lastPerfUpdate = 0;

// Pooled 3D-anchored HUD elements (created on frame change, moved via transform3d at 60fps)
let hudHexNodes = [];  // [{ el, wx, wy, wz }]
let hudSeatNodes = []; // [{ el, faction, wx, wy, wz }]

const HIDDEN_FEED_EVENTS = new Set([
  "TACTICAL_STATE_UPDATED",
  "TURN_ADVANCED",
  "SECONDARY_QUEUE_SET",
  "NEGOTIATION_QUEUE_UPDATED",
  "STATUS_SCORE_STEP_DONE",
  "REACTIVE_WINDOW_PUSHED",
  "REACTIVE_WINDOW_UPDATED",
  "REACTIVE_WINDOW_POPPED",
  "REACTIVE_WINDOW_OPENED",
  "REACTIVE_WINDOW_RESOLVED",
  "AGENDA_STATE_UPDATED",
]);

// All log-derived values in innerHTML templates go through esc()/U() (see sanitize.js).
const U = upperEsc;

function getAdjacentIds(state, sysId) {
  const origin = state.systems[sysId];
  if (!origin) return [];
  const [oq, or_] = origin.coords;
  const travelBan = (state.active_laws || []).some(l => l.agenda_id === "enforced_travel_ban");
  const out = [];
  for (const s of Object.values(state.systems)) {
    if (s.system_id === sysId) continue;
    const dq = oq - s.coords[0], dr = or_ - s.coords[1];
    const dist = (Math.abs(dq) + Math.abs(dr) + Math.abs(dq + dr)) / 2;
    if (dist === 1) out.push({ id: s.system_id, via: "adj" });
    else if (!travelBan && origin.wormhole && s.wormhole === origin.wormhole) {
      out.push({ id: s.system_id, via: origin.wormhole });
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 3D Projected HUD Overlay (rebuilt on state change, positioned every frame)
// ---------------------------------------------------------------------------

function rebuildHudDom(state) {
  const hud = document.getElementById("hud-layer");
  hud.innerHTML = "";
  hudHexNodes = [];
  hudSeatNodes = [];
  if (!state) return;

  const fCols = store.factionColors;

  for (const sys of Object.values(state.systems)) {
    const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
    const el = document.createElement("div");
    el.className = "hud-hex-label";

    let html = "";
    if (hudOptions.labels) {
      const idLbl = sys.kind === "home"
        ? (sys.home_faction || "").toUpperCase()
        : (sys.kind === "mecatol" ? "MECATOL REX" : sys.system_id);
      const whBadge = sys.wormhole
        ? `<span style="color:${sys.wormhole === "alpha" ? "#fb923c" : "#22d3ee"};margin-left:3px;">${sys.wormhole === "alpha" ? "α" : "β"}</span>`
        : "";
      html += `<div class="hud-sys-id">${esc(idLbl)}${whBadge}</div>`;

      if (sys.kind === "mecatol" && !state.custodians_claimed) {
        html += `<div style="font-size:8.5px;font-weight:900;color:#facc15;text-shadow:0 1px 4px #000;">★ CUSTODIANS</div>`;
      }
      if (sys.anomaly) {
        html += `<div style="font-size:8px;font-weight:800;color:#e2e8f0;text-shadow:0 1px 4px #000;">${esc(sys.anomaly.replace(/_/g, " ").toUpperCase())}</div>`;
      }
      if (sys.planets.length > 0) {
        html += `<div style="display:flex;flex-wrap:wrap;justify-content:center;gap:2px;margin-top:1px;">`;
        for (const pl of sys.planets) {
          const oCol = pl.owner ? fCols[pl.owner] : "#64748b";
          const tCol = pl.trait ? TRAIT_COLORS[pl.trait] : null;
          const gParts = [];
          if ((pl.units?.infantry || 0) > 0) gParts.push(`${esc(pl.units.infantry)}I`);
          if ((pl.units?.pds || 0) > 0) gParts.push(`${esc(pl.units.pds)}P`);
          if ((pl.units?.space_dock || 0) > 0) gParts.push("SD");
          const gStr = gParts.length ? ` <span style="color:#93c5fd;">${gParts.join(" ")}</span>` : "";
          const skipDot = pl.tech_specialty ? `<span style="color:${TECH_COLOR_HEX[pl.tech_specialty]};">◆</span>` : "";
          html += `<span class="hud-planet-pill${pl.exhausted ? " exhausted" : ""}" style="border-color:${oCol}">` +
            `${tCol ? `<span style="width:5px;height:5px;border-radius:50%;background:${tCol};display:inline-block;"></span>` : ""}` +
            `${esc(String(pl.name ?? "").split(" ")[0])} <strong style="color:#fde68a;">${esc(pl.resources)}/${esc(pl.influence)}</strong>${skipDot}${gStr}</span>`;
        }
        html += `</div>`;
      }
    }

    if (hudOptions.fleets) {
      const fleets = Object.entries(sys.space_units || {}).filter(([, fl]) => Object.keys(fl.units || {}).length > 0);
      for (const [fid, fl] of fleets) {
        const col = fCols[fid] || "#e2e8f0";
        const sum = Object.entries(fl.units)
          .filter(([, c]) => c > 0)
          .map(([u, c]) => `${c}${UNIT_ABBR[u] || u}${(fl.damaged?.[u] || 0) > 0 ? "*" : ""}`)
          .join(" ");
        html += `<div><span class="hud-fleet-pill" style="border-color:${col};color:${col};">${esc(sum)}</span></div>`;
      }
    }

    if (html) {
      el.innerHTML = html;
      hud.appendChild(el);
      hudHexNodes.push({ el, wx: x, wy: 0.42, wz: z + 0.14 });
    }
  }

  // 3D Seat Nameplates around the table perimeter
  const activeFaction = state.phase === "action" && state.turn_order?.length
    ? state.turn_order[state.active_player_idx]
    : null;

  if (renderer?.layers.seats) {
    for (const sp of renderer.seatPositions) {
      const pl = state.players[sp.faction];
      if (!pl) continue;
      const col = fCols[sp.faction] || "#94a3b8";
      const sum = computePlayerSummary(state, sp.faction);
      const isActive = sp.faction === activeFaction;
      const scStr = (pl.strategy_cards || []).map(c => STRATEGY_CARDS[c]?.initiative || "?").join(",");

      const el = document.createElement("div");
      el.className = `hud-seat-card${isActive ? " active" : ""}`;
      el.style.borderColor = isActive ? "#f5c542" : col;
      el.title = `Haz clic para ver la Mesa completa de ${String(sp.faction).toUpperCase()}`;
      el.innerHTML = `
        <div class="hud-seat-top">
          <span style="color:${col}">${esc(sp.faction.toUpperCase())}${state.speaker === sp.faction ? " 👑" : ""}</span>
          <span style="color:var(--gold)">${esc(pl.vp)} PV</span>
        </div>
        <div class="hud-seat-sub">
          <span>TFS ${esc(pl.tactic_tokens)}/${esc(pl.fleet_tokens)}/${esc(pl.strategy_tokens)}</span>
          <span>TG ${esc(pl.trade_goods)}</span>
          <span>R/I ${esc(sum.readyRes)}/${esc(sum.readyInf)}</span>
          ${scStr ? `<span style="color:#93c5fd;">#${esc(scStr)}</span>` : ""}
        </div>
      `;
      el.onclick = () => openPlayerMat(sp.faction);
      hud.appendChild(el);
      hudSeatNodes.push({ el, wx: sp.wx, wy: sp.wy, wz: sp.wz });
    }
  }
}

function updateHudPositions(perf) {
  // Update Perf pill ~3 times/sec
  const now = performance.now();
  if (now - lastPerfUpdate > 320) {
    lastPerfUpdate = now;
    const badge = document.getElementById("perf-badge");
    if (badge) {
      badge.textContent = `${perf.wasmActive ? "WASM" : "JS"} • ${perf.fps} FPS • ${perf.instances} obj • ${perf.drawCalls} DC • ${perf.wasmMs.toFixed(2)}ms`;
    }
  }

  if (!renderer) return;
  const dist = renderer.cam.dist;
  const showLabels = dist < 21.5;

  for (const node of hudHexNodes) {
    if (!showLabels) {
      node.el.style.display = "none";
      continue;
    }
    const pt = renderer.projectToScreen(node.wx, node.wy, node.wz);
    if (!pt) {
      node.el.style.display = "none";
    } else {
      node.el.style.display = "block";
      const sc = Math.max(0.72, Math.min(1.12, 12.0 / pt.depth));
      node.el.style.transform = `translate3d(${pt.x.toFixed(1)}px, ${pt.y.toFixed(1)}px, 0) translate(-50%, -50%) scale(${sc.toFixed(3)})`;
    }
  }

  for (const node of hudSeatNodes) {
    const pt = renderer.projectToScreen(node.wx, node.wy, node.wz);
    if (!pt) {
      node.el.style.display = "none";
    } else {
      node.el.style.display = "block";
      node.el.style.transform = `translate3d(${pt.x.toFixed(1)}px, ${pt.y.toFixed(1)}px, 0) translate(-50%, -50%)`;
    }
  }
}

// ---------------------------------------------------------------------------
// Tabletop Strip: Live VP Track (0..goal) + 8 Strategy Cards
// ---------------------------------------------------------------------------

function renderTabletopStrip(state) {
  const goal = state.vp_to_win || 10;
  const fCols = store.factionColors;

  // 1. VP Track
  const byVp = {};
  for (const pl of Object.values(state.players)) {
    const v = Math.min(goal, Math.max(0, pl.vp));
    byVp[v] = byVp[v] || [];
    byVp[v].push(pl.faction);
  }
  let vpHtml = `<span class="vp-track-label">TRACK PV</span>`;
  for (let v = 0; v <= goal; v++) {
    const dots = (byVp[v] || [])
      .map(f => `<span class="vp-token" title="${U(f)}: ${v} PV" style="background:${fCols[f]}"></span>`)
      .join("");
    vpHtml += `<div class="vp-slot${v === goal ? " goal" : ""}">
      <span class="vp-slot-num">${v}</span>
      <div class="vp-slot-dots">${dots}</div>
    </div>`;
  }
  document.getElementById("vp-track").innerHTML = vpHtml;

  // 2. 8 Strategy Cards Tray
  const ownerMap = {};
  const exhaustedSet = new Set();
  for (const pl of Object.values(state.players)) {
    for (const cid of pl.strategy_cards || []) ownerMap[cid] = pl.faction;
    for (const cid of pl.exhausted_strategy_cards || []) exhaustedSet.add(cid);
  }
  const scTg = state.strategy_card_trade_goods || {};
  let scHtml = "";
  for (const cid of STRATEGY_CARD_ORDER) {
    const def = STRATEGY_CARDS[cid];
    const owner = ownerMap[cid];
    const exh = exhaustedSet.has(cid);
    const tg = scTg[cid] || 0;
    const tip = `${def.initiative}. ${def.name}\nPrimaria: ${def.primary}\nSecundaria: ${def.secondary}`;
    scHtml += `<div class="sc-card-pill${!owner ? " unpicked" : ""}${exh ? " exhausted" : ""}" style="border-top-color:${def.color}" title="${esc(tip)}">
      <span class="sc-init" style="color:${def.color}">${def.initiative}</span>
      <span class="sc-name">${def.name}</span>
      ${owner ? `<span class="sc-owner-dot" style="background:${fCols[owner]}" title="Dueño: ${U(owner)}"></span>` : ""}
      ${!owner && tg > 0 ? `<span class="sc-tg-badge">+${esc(tg)} TG</span>` : ""}
    </div>`;
  }
  document.getElementById("sc-tray").innerHTML = scHtml;
}

// ---------------------------------------------------------------------------
// Hover Quick-Inspect Card
// ---------------------------------------------------------------------------

function renderHoverCard(sysId) {
  const card = document.getElementById("hover-card");
  if (!sysId || !currentFrame?.stateAfter?.systems?.[sysId]) {
    card.classList.remove("visible");
    return;
  }
  const state = currentFrame.stateAfter;
  const sys = state.systems[sysId];
  const fCols = store.factionColors;

  let html = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
    <strong style="color:var(--gold);font-size:12px;">[${esc(sys.system_id)}] ${esc(sys.kind.toUpperCase())}</strong>
    <span style="font-size:10px;color:var(--muted);">Anillo ${esc(sys.ring)} (${esc(sys.coords[0])},${esc(sys.coords[1])})</span>
  </div>`;
  if (sys.anomaly) html += `<div style="font-size:10.5px;color:#fb923c;margin-bottom:3px;">⚠ Anomalía: ${esc(sys.anomaly.replace(/_/g, " "))}</div>`;
  if (sys.wormhole) html += `<div style="font-size:10.5px;color:#22d3ee;margin-bottom:3px;">🌀 Wormhole: ${U(sys.wormhole)}</div>`;
  if ((sys.command_tokens || []).length > 0) {
    html += `<div style="font-size:10.5px;margin-bottom:4px;">▲ Fichas: ${sys.command_tokens.map(f => `<strong style="color:${fCols[f]}">${U(f)}</strong>`).join(", ")}</div>`;
  }
  for (const pl of sys.planets) {
    const oCol = pl.owner ? fCols[pl.owner] : "var(--muted)";
    const units = Object.entries(pl.units || {}).map(([u, c]) => `${c}${UNIT_ABBR[u] || u}`).join(" ");
    html += `<div style="font-size:10.5px;padding:3px 0;border-top:1px solid rgba(255,255,255,0.06);">
      <div style="display:flex;justify-content:space-between;">
        <strong>${esc(pl.name)} (${esc(pl.resources)}/${esc(pl.influence)})</strong>
        <span style="color:${oCol}">${pl.owner ? U(pl.owner) : "NEUTRAL"}${pl.exhausted ? " 💤" : ""}</span>
      </div>
      ${units ? `<div style="color:#93c5fd;font-size:10px;">Tierra: ${esc(units)}</div>` : ""}
    </div>`;
  }
  const fleets = Object.entries(sys.space_units || {}).filter(([, fl]) => Object.keys(fl.units || {}).length > 0);
  if (fleets.length > 0) {
    html += `<div style="padding-top:4px;border-top:1px solid rgba(255,255,255,0.08);margin-top:3px;">`;
    for (const [fid, fl] of fleets) {
      const uStr = Object.entries(fl.units).map(([u, c]) => `${c}×${UNIT_ABBR[u] || u}${(fl.damaged?.[u] || 0) ? "*" : ""}`).join(" ");
      html += `<div style="font-size:10.5px;"><strong style="color:${fCols[fid]}">${U(fid)}:</strong> ${esc(uStr)}</div>`;
    }
    html += `</div>`;
  }
  card.innerHTML = html;
  card.classList.add("visible");
}

// ---------------------------------------------------------------------------
// Bottom-Center Contextual Live Action Stage (Combat Dice Tray / Agenda / Deal)
// ---------------------------------------------------------------------------

function renderLiveStage(frame) {
  const el = document.getElementById("live-stage-card");
  const ev = frame.event;
  const st = frame.stateAfter;
  const p = ev.payload || {};
  const fCols = store.factionColors;

  el.className = "";

  // 1. Combat & Dice Tray
  if (["COMBAT_STARTED", "COMBAT_ROUND_RESOLVED", "COMBAT_ENDED", "SPACE_CANNON_FIRED", "SPACE_CANNON_DEFENSE_FIRED", "BOMBARDMENT_RESOLVED", "AFB_RESOLVED", "AMBUSH_RESOLVED"].includes(ev.event_type)) {
    el.classList.add("visible", "combat");
    let body = `<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:4px;">
      <strong style="color:#fca5a5;">${esc(formatEventText(ev))}</strong>
      <span style="font-size:10px;color:var(--muted);white-space:nowrap;">Evento #${esc(ev.seq)}</span>
    </div>`;

    const mkRolls = (rolls, label, color) => {
      if (!rolls || !rolls.length) return "";
      const hits = rolls.filter(r => r.hit).length;
      return `<div style="margin-top:4px;">
        <span style="font-size:10.5px;font-weight:700;color:${color};">${esc(label)} (${hits} hit${hits === 1 ? "" : "s"}):</span>
        <div class="dice-tray">${rolls.map(r => `<span class="dice-pill ${r.hit ? "hit" : "miss"}">${esc(UNIT_ABBR[r.unit] || r.unit || "d10")}: <strong>${esc(r.roll)}</strong>${r.hit ? " ✓" : ""}</span>`).join("")}</div>
      </div>`;
    };

    if (ev.event_type === "COMBAT_ROUND_RESOLVED") {
      body += mkRolls(p.attacker_rolls, `Atacante`, "#f87171");
      body += mkRolls(p.defender_rolls, `Defensor`, "#38bdf8");
    } else if (ev.event_type === "SPACE_CANNON_FIRED" || ev.event_type === "SPACE_CANNON_DEFENSE_FIRED" || ev.event_type === "BOMBARDMENT_RESOLVED") {
      body += mkRolls(p.rolls, p.shooter ? String(p.shooter).toUpperCase() : "Tirada", "#fbbf24");
    } else if (ev.event_type === "AFB_RESOLVED") {
      body += mkRolls(p.attacker_rolls, "AFB Atacante", "#f87171");
      body += mkRolls(p.defender_rolls, "AFB Defensor", "#38bdf8");
    }
    el.innerHTML = body;
    return;
  }

  // 2. Active Galactic Council / Agenda Phase Stage
  if (st.current_agenda_id || ev.event_type.startsWith("AGENDA_")) {
    const aid = st.current_agenda_id || p.agenda_id;
    const adef = AGENDAS[aid];
    el.classList.add("visible", "agenda");
    const votes = st.agenda_votes || {};
    const totalV = Object.values(votes).reduce((a, b) => a + b, 0) || 1;
    const bars = Object.entries(votes).sort((a, b) => b[1] - a[1]).map(([out, cnt]) => {
      const pct = Math.round((cnt / totalV) * 100);
      return `<div class="vote-bar-row">
        <strong style="min-width:85px;color:#e9d5ff;">${U(out)}</strong>
        <div class="vote-bar-bg"><div class="vote-bar-fill" style="width:${Number.isFinite(pct) ? pct : 0}%"></div></div>
        <strong style="min-width:44px;text-align:right;">${esc(cnt)} v.</strong>
      </div>`;
    }).join("");

    const riderCards = Array.isArray(st.agenda_rider_cards) && st.agenda_rider_cards.length
      ? st.agenda_rider_cards
      : Object.entries(st.agenda_riders || {}).map(([f, pred]) => ({ faction: f, card_id: "imperial_rider", outcome: pred }));
    const riders = riderCards
      .map(r => {
        const rname = ACTION_CARDS[r.card_id]?.name || "Rider";
        return `<span class="mini-tag" style="border-color:${fCols[r.faction]}">${U(r.faction)} ${esc(rname)}→${U(r.outcome)}</span>`;
      }).join(" ");

    el.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="color:#d8b4fe;">🏛 CONSEJO GALÁCTICO — ${esc(adef ? adef.name : aid || "Agenda")}</strong>
        ${adef ? `<span class="stage-pill law">${esc(adef.kind)} • ${esc(adef.outcome)}</span>` : ""}
      </div>
      ${adef ? `<div style="font-size:10.5px;color:var(--muted);margin-top:3px;">${esc(adef.desc)}</div>` : ""}
      <div style="font-size:11px;color:#f8fafc;margin-top:4px;">${esc(formatEventText(ev))}</div>
      ${bars ? `<div class="vote-bar-wrap">${bars}</div>` : ""}
      ${riders ? `<div style="margin-top:5px;display:flex;gap:4px;flex-wrap:wrap;">${riders}</div>` : ""}
    `;
    return;
  }

  // 3. Diplomacy / Active Deal Stage
  if (["DIPLOMACY_MESSAGE_SENT", "TRANSACTION_PROPOSED", "TRANSACTION_COUNTERED", "TRANSACTION_RESOLVED"].includes(ev.event_type)) {
    el.classList.add("visible", "diplo");
    el.innerHTML = `<div style="font-weight:700;color:#7dd3fc;">${esc(formatEventText(ev))}</div>`;
    return;
  }

  // 4. Victory Point / Custodians / Action Card / Reactive Highlight
  if (["OBJECTIVE_SCORED", "CUSTODIANS_CLAIMED", "GAME_ENDED", "ACTION_CARD_PLAYED", "ACTION_CARD_CANCELLED", "CEASEFIRE_TRIGGERED", "PARLEY_TRIGGERED"].includes(ev.event_type)) {
    el.classList.add("visible", "vp");
    const ac = p.card_id ? ACTION_CARDS[p.card_id] : null;
    const obj = p.objective_id ? OBJECTIVES[p.objective_id] : null;
    el.innerHTML = `
      <div style="font-weight:800;color:var(--gold);">${esc(formatEventText(ev))}</div>
      ${ac ? `<div style="font-size:10.5px;color:var(--muted);margin-top:2px;">${esc(ac.name)} (${esc(ac.timing)}): ${esc(ac.desc)}</div>` : ""}
      ${obj ? `<div style="font-size:10.5px;color:var(--muted);margin-top:2px;">${esc(obj.name)}: ${esc(obj.desc)}</div>` : ""}
    `;
    return;
  }

  el.innerHTML = "";
}

// ---------------------------------------------------------------------------
// Left Sidebar: Rich Player Scorecards
// ---------------------------------------------------------------------------

function renderLeftSidebar(state) {
  const hdrRound = document.getElementById("hdr-round");
  const roundDisp = store.formatRoundDisplay(state.round, state.max_rounds);
  hdrRound.textContent = roundDisp.text;
  if (hdrRound.parentElement) hdrRound.parentElement.title = roundDisp.title;
  const phasePill = document.getElementById("hdr-phase-pill");
  phasePill.className = `pill phase-${state.phase}`;
  document.getElementById("hdr-phase").textContent = state.phase.toUpperCase();
  document.getElementById("hdr-speaker").textContent = (state.speaker || "-").toUpperCase();
  document.getElementById("hdr-custodians").textContent = state.custodians_claimed
    ? `Reclamado (${state.custodians_claimed_by})`
    : "Sin reclamar";

  const activeFaction = state.phase === "action" && state.turn_order?.length
    ? state.turn_order[state.active_player_idx]
    : null;
  const fCols = store.factionColors;
  const vpGoal = state.vp_to_win || 10;

  const pList = document.getElementById("players-list");
  pList.innerHTML = "";
  const sortedPlayers = Object.values(state.players).sort((a, b) => b.vp - a.vp || a.seat - b.seat);

  for (const pl of sortedPlayers) {
    const col = fCols[pl.faction] || "#94a3b8";
    const sum = computePlayerSummary(state, pl.faction);
    const card = document.createElement("div");
    card.className = `player-card${pl.faction === activeFaction ? " active" : ""}${pl.passed ? " passed" : ""}`;
    card.style.borderLeftColor = col;

    const scHtml = (pl.strategy_cards || []).map(c => {
      const exh = (pl.exhausted_strategy_cards || []).includes(c);
      const def = STRATEGY_CARDS[c];
      return `<span class="sc-tag${exh ? " exhausted" : ""}" style="${exh ? "" : `background:${def?.color || "#1d4ed8"}`}">${esc(def ? `${def.initiative} ${def.name}` : c)}</span>`;
    }).join("");

    const techPips = (pl.technologies || []).map(tid => {
      const tdef = TECHNOLOGIES[tid];
      const tc = TECH_COLOR_HEX[tdef?.color] || "#94a3b8";
      return `<span class="tech-pip" style="background:${tc}" title="${esc(tdef ? `${tdef.name}: ${tdef.desc}` : tid)}"></span>`;
    }).join("");

    const supportBadges = (pl.support_from || [])
      .map(fromF => `<span class="mini-tag support" title="Support for the Throne de ${U(fromF)} (+1 PV)">👑 SfTT:${U(String(fromF).slice(0, 2))}</span>`)
      .join("");

    const lockedSystems = Object.values(state.systems)
      .filter(s => (s.command_tokens || []).includes(pl.faction))
      .map(s => s.system_id)
      .sort();
    const isSpot = spotlightFaction === pl.faction;
    const lockedChips = lockedSystems.length > 0
      ? lockedSystems.map(sid => `<span class="token-chip" data-sys="${esc(sid)}" style="border-color:${col}">▲ ${esc(sid)}</span>`).join("")
      : `<span style="font-size:9.5px;color:var(--muted);">ninguno</span>`;

    const agentLabel = store.matchHeader?.agent_labels?.[pl.faction] || "";
    const ls = store.llmStats[pl.faction];
    let llmLine = "";
    if (ls && ls.calls > 0) {
      const compPct = (((ls.calls - ls.illegal) / ls.calls) * 100).toFixed(0);
      const avgMs = (ls.totalLatencyMs / ls.calls / 1000).toFixed(1);
      llmLine = `<div style="font-size:9.5px;color:#38bdf8;margin-top:3px;">LLM: ${ls.calls} calls • ${esc(compPct)}% legal • ${esc(avgMs)}s/call • $${esc(ls.cost.toFixed(4))}</div>`;
    }

    card.innerHTML = `
      <div class="player-head">
        <div class="player-name">
          <span class="faction-dot" style="background:${col}"></span>
          <span>${U(pl.faction)}</span>
          ${state.speaker === pl.faction ? `<span title="Speaker" style="color:var(--gold)">👑</span>` : ""}
          ${pl.passed ? `<span style="font-size:9.5px;color:var(--muted)">(PASS)</span>` : ""}
          ${state.winner === pl.faction ? `<span style="font-size:10px;color:var(--gold)">🏆</span>` : ""}
        </div>
        <div style="display:flex;align-items:center;gap:4px;">
          <button class="mat-btn" data-mat="${esc(pl.faction)}" title="Abrir tablero completo de ${U(pl.faction)}">Mesa</button>
          <button class="spotlight-btn${isSpot ? " on" : ""}" data-spot="${esc(pl.faction)}" title="Resaltar fichas de ${U(pl.faction)} en 3D">▲${lockedSystems.length}</button>
          <span class="vp-badge">${esc(pl.vp)} PV</span>
        </div>
      </div>
      <div class="vp-bar"><div style="width:${Math.max(0, Math.min(100, (Number(pl.vp) / Number(vpGoal)) * 100)) || 0}%;background:${col}"></div></div>
      <div class="player-stats">
        <span>T/F/S: <strong>${esc(pl.tactic_tokens)}/${esc(pl.fleet_tokens)}/${esc(pl.strategy_tokens)}</strong></span>
        <span>TG/Cm: <strong>${esc(pl.trade_goods)}/${esc(pl.commodities)}</strong></span>
        <span>R/I: <strong>${esc(sum.readyRes)}/${esc(sum.readyInf)}</strong> <span style="opacity:.6">(${esc(sum.totalRes)}/${esc(sum.totalInf)})</span></span>
      </div>
      <div class="tech-dot-row">
        ${techPips || `<span style="font-size:9.5px;color:var(--muted);">0 techs</span>`}
        <span class="mini-tag" title="Cartas de Acción en mano">🃏 ${esc(pl.action_cards.length)} AC</span>
        <span class="mini-tag" title="Objetivos Secretos en mano">🔒 ${esc(pl.secret_objectives.length)} SO</span>
        <span class="mini-tag" title="Valor plástico total en tablero">🚀 ${esc(sum.totalShips)} (${esc(sum.fleetPlasticValue)}r)</span>
        ${supportBadges}
      </div>
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:3px;margin-top:4px;">
        <span style="font-size:9.5px;color:var(--muted);">▲ R${esc(state.round)}:</span>
        ${lockedChips}
      </div>
      ${scHtml ? `<div class="sc-row">${scHtml}</div>` : ""}
      ${agentLabel ? `<div style="font-size:9.5px;color:var(--muted);margin-top:2px;">Agente: ${esc(agentLabel)}</div>` : ""}
      ${llmLine}
    `;

    card.querySelector(".mat-btn").onclick = () => openPlayerMat(pl.faction);
    card.querySelector(".spotlight-btn").onclick = () => {
      spotlightFaction = spotlightFaction === pl.faction ? null : pl.faction;
      syncView();
    };
    card.querySelectorAll(".token-chip").forEach(chip => {
      chip.onclick = () => {
        selectedSystemId = chip.dataset.sys;
        renderer.focusSystem(selectedSystemId);
        switchRightTab("inspector");
        syncView();
      };
    });
    pList.appendChild(card);
  }
}

// ---------------------------------------------------------------------------
// Full Player Tabletop Mat Modal (Everything sitting in front of a player!)
// ---------------------------------------------------------------------------

function openPlayerMat(faction) {
  matOpenFaction = faction;
  document.getElementById("mat-modal").classList.add("open");
  renderPlayerMat();
}

function closePlayerMat() {
  matOpenFaction = null;
  document.getElementById("mat-modal").classList.remove("open");
}

function renderPlayerMat() {
  if (!matOpenFaction || !currentFrame) return;
  const state = currentFrame.stateAfter;
  const pl = state.players[matOpenFaction];
  if (!pl) return;
  const fCols = store.factionColors;
  const fdef = FACTIONS[matOpenFaction];
  const sum = computePlayerSummary(state, matOpenFaction);
  const col = fCols[matOpenFaction] || "#38bdf8";

  // Faction switcher tabs in modal header
  const tabsEl = document.getElementById("mat-faction-tabs");
  tabsEl.innerHTML = Object.keys(state.players).map(fid => {
    const active = fid === matOpenFaction;
    return `<button class="${active ? "primary" : ""}" style="${active ? `background:${fCols[fid]};border-color:#fff;` : `border-color:${fCols[fid]}`}" data-fid="${esc(fid)}">${U(fid)} (${esc(state.players[fid].vp)} PV)</button>`;
  }).join("");
  tabsEl.querySelectorAll("button").forEach(b => (b.onclick = () => openPlayerMat(b.dataset.fid)));

  // Planets grid
  const planetsHtml = sum.planets.sort((a, b) => (b.resources + b.influence) - (a.resources + a.influence)).map(p => {
    const tc = p.trait ? TRAIT_COLORS[p.trait] : col;
    const units = Object.entries(p.units || {}).map(([u, c]) => `${c}×${UNIT_ABBR[u] || u}`).join(" ") || "Sin guarnición";
    return `<div class="planet-card${p.exhausted ? " exhausted" : ""}" style="border-top-color:${tc}" data-sys="${esc(p.system_id)}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${esc(p.name)}</strong>
        <span style="color:var(--gold);font-weight:800;">${esc(p.resources)}R / ${esc(p.influence)}I</span>
      </div>
      <div style="font-size:9.5px;color:var(--muted);margin-top:2px;">
        [${esc(p.system_id)}] ${esc(p.trait || "Home")}${p.tech_specialty ? ` • <strong style="color:${TECH_COLOR_HEX[p.tech_specialty] || ""}">${U(p.tech_specialty)}</strong>` : ""}
      </div>
      <div style="font-size:10px;color:#93c5fd;margin-top:3px;">${esc(units)} ${p.exhausted ? "• AGOTADO" : "• LISTO"}</div>
    </div>`;
  }).join("");

  // Tech cards
  const exhaustedTechSet = new Set(pl.exhausted_technologies || []);
  const techHtml = (pl.technologies || []).map(tid => {
    const tdef = TECHNOLOGIES[tid];
    const c = TECH_COLOR_HEX[tdef?.color] || "#94a3b8";
    const exh = exhaustedTechSet.has(tid);
    return `<div class="table-card${exh ? " exhausted" : ""}" style="border-left-color:${c};${exh ? "opacity:0.65;" : ""}">
      <div style="font-weight:800;color:${c};">${esc(tdef ? tdef.name : tid)}${exh ? ' <span style="font-size:9px;color:var(--muted);">(AGOTADA)</span>' : ""}</div>
      <div style="color:var(--muted);font-size:10px;margin-top:2px;">${esc(tdef?.desc || "")}</div>
    </div>`;
  }).join("") || `<div style="color:var(--muted);font-size:11px;">Sin tecnologías aún.</div>`;

  // Action cards hand
  const acHtml = (pl.action_cards || []).map(cid => {
    const def = ACTION_CARDS[cid];
    return `<div class="table-card" style="border-left-color:#f59e0b;">
      <div style="display:flex;justify-content:space-between;"><strong>${esc(def ? def.name : cid)}</strong><span style="font-size:9.5px;color:#fbbf24;">${esc(def?.timing || "")}</span></div>
      <div style="color:var(--muted);font-size:10px;margin-top:2px;">${esc(def?.desc || "")}</div>
    </div>`;
  }).join("") || `<div style="color:var(--muted);font-size:11px;">Mano vacía (0 cartas de acción).</div>`;

  // Secrets & Promissory notes
  const secretsHtml = (pl.secret_objectives || []).map(oid => {
    const def = OBJECTIVES[oid];
    return `<div class="table-card" style="border-left-color:#c084fc;">
      <strong>🔒 ${esc(def ? def.name : oid)}</strong>
      <div style="color:var(--muted);font-size:10px;margin-top:2px;">${esc(def?.desc || "")}</div>
    </div>`;
  }).join("") || `<div style="color:var(--muted);font-size:11px;">Sin objetivos secretos sin puntuar.</div>`;

  const scoredHtml = (pl.scored_objectives || []).map(oid => {
    const def = OBJECTIVES[oid];
    return `<span class="mini-tag support" title="${esc(def?.desc || "")}">🏆 ${esc(def ? def.name : oid)} (+${def?.vp || 1})</span>`;
  }).join(" ") || `<span style="color:var(--muted);font-size:11px;">Ninguno aún</span>`;

  const pnPlayAreaHtml = (pl.play_area_promissory_notes || []).map(note => {
    const [issuer, ntype] = String(note).split(":");
    const ndef = PROMISSORY_NOTES[ntype];
    return `<div class="table-card" style="border-left-color:${fCols[issuer] || "#38bdf8"};background:rgba(56,189,248,0.10);">
      <strong>★ ${esc(ndef ? ndef.name : ntype)}</strong> <span style="color:${fCols[issuer]};font-size:10px;">(BOCA ARRIBA • de ${U(issuer)})</span>
      <div style="color:var(--muted);font-size:10px;margin-top:2px;">${esc(ndef?.desc || "")}</div>
    </div>`;
  }).join("");
  const pnHtml = pnPlayAreaHtml + (pl.promissory_notes_held || []).map(note => {
    const [issuer, ntype] = String(note).split(":");
    const ndef = PROMISSORY_NOTES[ntype];
    const foreign = issuer !== matOpenFaction;
    return `<div class="table-card" style="border-left-color:${fCols[issuer] || "#94a3b8"};${foreign ? "background:rgba(245,197,66,0.08);" : ""}">
      <strong>${esc(ndef ? ndef.name : ntype)}</strong> <span style="color:${fCols[issuer]};font-size:10px;">(de ${U(issuer)})</span>
      <div style="color:var(--muted);font-size:10px;margin-top:2px;">${esc(ndef?.desc || "")}</div>
    </div>`;
  }).join("");

  // Plastic inventory vs TI4 limits
  const plasticHtml = Object.entries(UNIT_INFO).map(([ut, info]) => {
    const cnt = sum.plasticByType[ut] || 0;
    const lim = info.limit !== null ? ` / ${info.limit}` : "";
    const full = info.limit !== null && cnt >= info.limit;
    return `<div class="plastic-cell" style="${full ? "border-color:#f59e0b;" : ""}">
      <span>${esc(info.name)}</span>
      <strong style="color:${cnt > 0 ? col : "var(--muted)"}">${esc(cnt)}${lim}</strong>
    </div>`;
  }).join("");

  // Recent LLM traces for this player
  const pTraces = store.llmTraces
    .filter(t => t.player_id === matOpenFaction && t.frameIdx <= currentIdx + 1)
    .slice(-5)
    .reverse()
    .map(tr => `<div class="trace-card${tr.validation_error ? " err" : ""}${tr.fallback_used ? " fallback" : ""}">
      <div style="display:flex;justify-content:space-between;">
        <strong>R${esc(tr.round)} ${esc(tr.decision_kind)} → ${esc(tr.tool_name || "fallback")}</strong>
        <span style="color:var(--muted);">${tr.latency_ms ? `${esc((Number(tr.latency_ms) / 1000).toFixed(1))}s` : ""}</span>
      </div>
      <div class="trace-args">${esc(JSON.stringify(tr.tool_args || {}))}</div>
      ${tr.validation_error ? `<div style="color:var(--danger);font-size:10px;margin-top:2px;">Error: ${esc(tr.validation_error)}</div>` : ""}
    </div>`).join("");

  const body = document.getElementById("mat-body");
  body.innerHTML = `
    <div>
      <div class="inspector-box" style="border-left:4px solid ${col}">
        <h4>
          <span style="color:${col};font-size:14px;">${esc(fdef ? fdef.name : matOpenFaction.toUpperCase())}</span>
          <span class="vp-badge">${esc(pl.vp)} / ${esc(state.vp_to_win || 10)} PV</span>
        </h4>
        <div style="font-size:11px;color:#cbd5e1;margin-bottom:6px;"><strong>Flagship (${esc(fdef?.flagship || "")}):</strong> ${esc(fdef?.flagshipStats || "")}</div>
        ${(fdef?.abilities || []).map(ab => `<div style="font-size:10.5px;color:var(--muted);margin-bottom:3px;">• ${esc(ab)}</div>`).join("")}
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:8px;">
          <div class="deal-col"><div style="font-size:9.5px;color:var(--muted);">TACTIC</div><strong style="font-size:15px;">${esc(pl.tactic_tokens)}</strong></div>
          <div class="deal-col"><div style="font-size:9.5px;color:var(--muted);">FLEET</div><strong style="font-size:15px;">${esc(pl.fleet_tokens)}</strong></div>
          <div class="deal-col"><div style="font-size:9.5px;color:var(--muted);">STRATEGY</div><strong style="font-size:15px;">${esc(pl.strategy_tokens)}</strong></div>
          <div class="deal-col"><div style="font-size:9.5px;color:var(--muted);">TG / COMM</div><strong style="font-size:15px;color:var(--gold);">${esc(pl.trade_goods)} / ${esc(pl.commodities)}</strong><span style="font-size:9.5px;color:var(--muted);"> (max ${fdef?.commodities || 4})</span></div>
        </div>
      </div>

      <div class="inspector-box">
        <h4><span>Planetas Controlados (${esc(sum.planetCount)})</span><span style="color:var(--gold);">Listos: ${esc(sum.readyRes)}R / ${esc(sum.readyInf)}I • Total: ${esc(sum.totalRes)}R / ${esc(sum.totalInf)}I</span></h4>
        <div class="planet-cards-grid">${planetsHtml}</div>
      </div>

      <div class="inspector-box">
        <h4><span>Inventario de Plástico en Galaxia</span><span style="color:var(--muted);">Valor flota: ${esc(sum.fleetPlasticValue)} rec</span></h4>
        <div class="plastic-grid">${plasticHtml}</div>
      </div>
    </div>

    <div>
      <div class="inspector-box">
        <h4><span>Tecnologías Investigadas (${pl.technologies.length})</span></h4>
        <div class="card-grid">${techHtml}</div>
      </div>

      <div class="inspector-box">
        <h4><span>Mano de Cartas de Acción (${pl.action_cards.length})</span></h4>
        <div class="card-grid">${acHtml}</div>
      </div>

      <div class="inspector-box">
        <h4><span>Objetivos Anotados y Secretos en Mano</span></h4>
        <div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;">${scoredHtml}</div>
        <div class="card-grid">${secretsHtml}</div>
      </div>

      <div class="inspector-box">
        <h4><span>Notas Promisorias en Mano (${(pl.promissory_notes_held || []).length})</span></h4>
        <div class="card-grid">${pnHtml}</div>
      </div>

      ${pTraces ? `<div class="inspector-box"><h4><span>Últimas Decisiones LLM</span></h4>${pTraces}</div>` : ""}
    </div>
  `;

  body.querySelectorAll(".planet-card").forEach(pc => {
    pc.onclick = () => {
      selectedSystemId = pc.dataset.sys;
      closePlayerMat();
      renderer.focusSystem(selectedSystemId);
      switchRightTab("inspector");
      syncView();
    };
  });
}

// ---------------------------------------------------------------------------
// Right Sidebar Tabs (Events, Objectives & Laws, Inspector, Diplomacy, LLM Brain, Tokens, Charts)
// ---------------------------------------------------------------------------

function switchRightTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
}

function renderEventFeed() {
  const pane = document.getElementById("tab-events");
  const filterBtns = [
    ["all", "Todos"],
    ["combat", "⚔ Combate"],
    ["vp", "🏆 PV"],
    ["diplo", "💬 Diplo"],
    ["agenda", "🏛 Agenda"],
    ["reactive", "🃏 Cartas"],
  ];

  let html = `<div class="filter-bar">${filterBtns.map(([k, lbl]) =>
    `<button class="filter-pill${eventFilter === k ? " on" : ""}" data-flt="${k}">${lbl}</button>`
  ).join("")}</div>`;

  const visible = store.getVisibleEvents(currentIdx, {
    filter: eventFilter,
    hiddenTypes: HIDDEN_FEED_EVENTS,
    limit: 150,
  });

  for (const { idx: i, entry } of visible) {
    const ev = entry.event;

    let diceHtml = "";
    const p = ev.payload || {};
    if (ev.event_type === "COMBAT_ROUND_RESOLVED") {
      const mk = (rolls, label) => (rolls || []).length
        ? `<div class="dice-tray"><span style="color:var(--muted);font-size:9.5px;">${label}:</span>` +
          rolls.map(r => `<span class="dice-pill ${r.hit ? "hit" : "miss"}">${esc(UNIT_ABBR[r.unit] || r.unit)}:${esc(r.roll)}</span>`).join("") + `</div>`
        : "";
      diceHtml = mk(p.attacker_rolls, "Atq") + mk(p.defender_rolls, "Def");
    } else if (ev.event_type === "SPACE_CANNON_FIRED" || ev.event_type === "BOMBARDMENT_RESOLVED") {
      diceHtml = `<div class="dice-tray">` + (p.rolls || []).map(r => `<span class="dice-pill ${r.hit ? "hit" : "miss"}">${esc(r.roll)}</span>`).join("") + `</div>`;
    }

    html += `<div class="event-row${i === currentIdx ? " current" : ""} ${esc(entry.category)}" data-idx="${i}">
      <div class="event-meta"><span>#${esc(ev.seq)} • R${esc(ev.round)} ${esc(ev.phase)}</span><span>${esc(ev.event_type)}</span></div>
      <div>${esc(formatEventText(ev))}</div>
      ${diceHtml}
    </div>`;
  }

  pane.innerHTML = html;
  pane.querySelectorAll(".filter-pill").forEach(btn => {
    btn.onclick = () => { eventFilter = btn.dataset.flt; renderEventFeed(); };
  });
  pane.querySelectorAll(".event-row").forEach(row => {
    row.onclick = () => { stopPlayback(); goToFrame(Number(row.dataset.idx)); };
  });
}

function renderObjectivesTab(state) {
  const pane = document.getElementById("tab-objectives");
  if (!pane || !state) return;
  const fCols = store.factionColors;
  const pubIds = state.revealed_public_objectives || [];
  const laws = state.active_laws || [];

  const badge = document.getElementById("obj-count");
  if (badge) badge.textContent = laws.length > 0 ? `${pubIds.length}+${laws.length}` : `${pubIds.length}`;

  const objHtml = pubIds.length === 0
    ? `<div style="color:var(--muted);font-size:11px;">Sin objetivos públicos revelados aún.</div>`
    : pubIds.map(oid => {
        const def = OBJECTIVES[oid];
        const scorers = Object.values(state.players).filter(pl => pl.scored_objectives.includes(oid));
        const dots = scorers.map(pl =>
          `<span class="faction-dot" title="${U(pl.faction)}" style="background:${fCols[pl.faction]}"></span>`
        ).join("");
        return `<div class="obj-item">
          <div class="obj-head">
            <span><span class="stage-pill${def?.stage === "II" ? " s2" : ""}">E${esc(def?.stage || "I")} • ${esc(def?.vp || 1)}PV</span> ${esc(def ? def.name : String(oid).replace(/_/g, " "))}</span>
            <span style="color:var(--gold);font-size:10px;">${scorers.length}</span>
          </div>
          ${def ? `<div class="obj-desc">${esc(def.desc)}</div>` : ""}
          <div class="dot-row">${dots || '<span style="color:var(--muted);font-size:9.5px;">Sin anotar aún</span>'}</div>
        </div>`;
      }).join("");

  const lawHtml = laws.length === 0
    ? `<div style="color:var(--muted);font-size:11px;">Sin leyes galácticas activas.</div>`
    : laws.map(law => {
        const adef = AGENDAS[law.agenda_id];
        return `<div class="obj-item" style="border-left:3px solid var(--purple);">
          <div class="obj-head"><strong>${esc(adef ? adef.name : law.agenda_id)}</strong><span class="stage-pill law">${esc(law.elected_outcome)}</span></div>
          ${adef ? `<div class="obj-desc">${esc(adef.desc)}</div>` : ""}
        </div>`;
      }).join("");

  pane.innerHTML = `
    <div class="inspector-box">
      <h4>
        <span>🏆 Objetivos Públicos</span>
        <span style="color:var(--gold);font-size:10px;">${pubIds.length} revelados</span>
      </h4>
      ${objHtml}
    </div>
    <div class="inspector-box">
      <h4>
        <span style="color:var(--purple);">⚖ Leyes Galácticas Activas</span>
        <span style="color:var(--purple);font-size:10px;">${laws.length}</span>
      </h4>
      ${lawHtml}
    </div>
  `;
}

function renderInspector(state) {
  const pane = document.getElementById("tab-inspector");
  if (!selectedSystemId || !state.systems[selectedSystemId]) {
    pane.innerHTML = `<div style="color: var(--muted); padding: 12px;">Haz clic en cualquier hexágono 3D del mapa para inspeccionar planetas, flotas, rasgos, tech skips y sistemas adyacentes.</div>`;
    return;
  }
  const sys = state.systems[selectedSystemId];
  const fCols = store.factionColors;
  const adjs = getAdjacentIds(state, sys.system_id);

  let html = `<div class="inspector-box">
    <h4>
      <span>Sistema [${esc(sys.system_id)}] (${U(sys.kind)})</span>
      <button id="btn-focus-sys" style="padding:2px 6px;font-size:10px;">🎯 Enfocar 3D</button>
    </h4>
    <div class="kv"><span>Coords axiales / Anillo</span><strong>(${esc(sys.coords[0])}, ${esc(sys.coords[1])}) • Anillo ${esc(sys.ring)}</strong></div>
    <div class="kv"><span>Anomalía</span><strong>${sys.anomaly ? U(String(sys.anomaly).replace(/_/g, " ")) : "Ninguna"}</strong></div>
    <div class="kv"><span>Wormhole</span><strong>${sys.wormhole ? U(sys.wormhole) : "Ninguno"}</strong></div>
    <div class="kv"><span>Fichas de Táctica</span><strong>${(sys.command_tokens || []).map(f => `<span style="color:${fCols[f]}">${U(f)}</span>`).join(", ") || "Ninguna"}</strong></div>
    <div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:4px;align-items:center;">
      <span style="font-size:10px;color:var(--muted);">Adyacentes:</span>
      ${adjs.map(a => `<span class="token-chip" data-sys="${esc(a.id)}">${a.via !== "adj" ? `🌀${esc(String(a.via)[0])} ` : ""}${esc(a.id)}</span>`).join("")}
    </div>
  </div>`;

  if (sys.planets.length > 0) {
    html += `<div class="inspector-box"><h4>Planetas (${sys.planets.length})</h4>`;
    for (const p of sys.planets) {
      const unitsStr = Object.entries(p.units || {}).map(([u, c]) => `${c}× ${UNIT_INFO[u]?.name || u}`).join(", ") || "Sin unidades"; // escaped below
      const tCol = p.trait ? TRAIT_COLORS[p.trait] : "var(--muted)";
      html += `<div style="padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.06);">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${esc(p.name)}</strong>
          <span style="color:${p.owner ? fCols[p.owner] : "var(--muted)"};font-weight:700;">${p.owner ? U(p.owner) : "NEUTRAL"} ${p.exhausted ? "(Agotado)" : "(Listo)"}</span>
        </div>
        <div style="font-size:10.5px;color:var(--muted);margin-top:2px;">
          Res: <strong style="color:var(--gold)">${esc(p.resources)}</strong> | Inf: <strong style="color:#7dd3fc">${esc(p.influence)}</strong>
          ${p.trait ? ` | <span style="color:${tCol || "var(--muted)"}">${esc(p.trait)}</span>` : ""}
          ${p.tech_specialty ? ` | <strong style="color:${TECH_COLOR_HEX[p.tech_specialty] || ""}">Skip ${esc(p.tech_specialty)}</strong>` : ""}
        </div>
        <div style="font-size:10.5px;margin-top:2px;color:#cbd5e1;">Guarnición: ${esc(unitsStr)}</div>
      </div>`;
    }
    html += `</div>`;
  }

  const fleets = Object.entries(sys.space_units || {});
  html += `<div class="inspector-box"><h4>Flotas en Espacio</h4>`;
  if (fleets.length === 0) {
    html += `<div style="color:var(--muted);font-size:11px;">Espacio vacío</div>`;
  } else {
    for (const [fid, fl] of fleets) {
      const uRows = Object.entries(fl.units || {}).map(([u, c]) => {
        const d = fl.damaged?.[u] || 0;
        const info = UNIT_INFO[u];
        return `<div class="kv"><span>${esc(c)}× ${esc(info?.name || u)}${d > 0 ? ` <strong style="color:#fb923c">(${esc(d)} dañ.)</strong>` : ""}</span><span style="color:var(--muted);">C:${info?.combat || "-"} M:${info?.move ?? "-"} Cap:${info?.cap ?? 0}</span></div>`;
      }).join("");
      html += `<div style="margin-bottom:6px;"><strong style="color:${fCols[fid]}">${U(fid)}</strong>${uRows}</div>`;
    }
  }
  html += `</div>`;
  pane.innerHTML = html;

  const fBtn = document.getElementById("btn-focus-sys");
  if (fBtn) fBtn.onclick = () => renderer.focusSystem(sys.system_id);
  pane.querySelectorAll(".token-chip").forEach(el => {
    el.onclick = () => {
      selectedSystemId = el.dataset.sys;
      renderer.focusSystem(selectedSystemId);
      syncView();
    };
  });
}

function renderDiplomacyTab() {
  const curSeq = currentFrame?.event?.seq ?? Infinity;
  const visible = store.messages.filter(m => (m.seq ?? 0) <= curSeq);
  document.getElementById("msg-count").textContent = `${visible.length}`;
  const pane = document.getElementById("tab-diplomacy");
  const fCols = store.factionColors;

  if (visible.length === 0) {
    pane.innerHTML = `<div style="color: var(--muted); padding: 12px;">Sin mensajes ni tratos diplomáticos hasta el evento #${curSeq === Infinity ? 0 : esc(curSeq)}.</div>`;
    return;
  }

  pane.innerHTML = [...visible].reverse().map(m => {
    if (m.kind === "message") {
      const badgeCls = m.channel === "private" ? "private" : "public";
      const recStr = m.channel === "private" && (m.recipients || []).length
        ? m.recipients.map(r => String(r).toUpperCase()).join(", ")
        : "TODOS";
      return `<div class="inspector-box" style="cursor:pointer;" data-fidx="${m.frameIdx}">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;color:var(--muted);margin-bottom:4px;">
          <span><strong style="color:${fCols[m.sender] || "#fff"}">${esc((m.sender || "").toUpperCase())}</strong> → ${esc(recStr)}</span>
          <span>R${esc(m.round)} <span class="diplo-badge ${badgeCls}">${esc(m.channel)}</span></span>
        </div>
        <div style="font-size:11.5px;line-height:1.45;">${esc(m.content)}</div>
      </div>`;
    }
    let badgeCls = "tx", badgeTxt = "PROPUESTA";
    if (m.kind === "TRANSACTION_COUNTERED") { badgeCls = "counter"; badgeTxt = "CONTRAOFERTA"; }
    else if (m.kind === "TRANSACTION_RESOLVED") {
      badgeCls = m.accepted ? "accepted" : "declined";
      badgeTxt = m.accepted ? "ACEPTADO" : "RECHAZADO";
    }
    const noteHtml = m.non_binding_note
      ? `<div style="margin-top:4px;font-size:10.5px;color:var(--muted);font-style:italic;">Promesa: "${esc(m.non_binding_note)}"</div>`
      : "";
    return `<div class="inspector-box" style="cursor:pointer;" data-fidx="${m.frameIdx}">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:10px;color:var(--muted);margin-bottom:4px;">
        <span><strong style="color:${fCols[m.proposer] || "#fff"}">${esc((m.proposer || "").toUpperCase())}</strong> ⇄ <strong style="color:${fCols[m.target] || "#fff"}">${esc((m.target || "").toUpperCase())}</strong></span>
        <span>R${esc(m.round)} <span class="diplo-badge ${badgeCls}">${badgeTxt}</span></span>
      </div>
      ${m.offer || m.request ? `<div class="deal-grid">
        <div class="deal-col"><div style="font-size:9px;color:var(--muted);">OFRECE</div><strong>${esc(formatBundleText(m.offer))}</strong></div>
        <div class="deal-col"><div style="font-size:9px;color:var(--muted);">PIDE</div><strong>${esc(formatBundleText(m.request))}</strong></div>
      </div>` : ""}
      ${noteHtml}
    </div>`;
  }).join("");

  pane.querySelectorAll("[data-fidx]").forEach(el => {
    el.onclick = () => { stopPlayback(); goToFrame(Number(el.dataset.fidx)); };
  });
}

function renderLlmTab() {
  const pane = document.getElementById("tab-llm");
  const fCols = store.factionColors;

  if (store.llmTraces.length === 0) {
    pane.innerHTML = `<div style="color: var(--muted); padding: 12px;">Esta partida se jugó con bots heurísticos/aleatorios (sin trazas <code>llm_trace</code>). Carga un log de <code>tibench benchmark</code> para ver decisiones LLM en vivo.</div>`;
    return;
  }

  let rows = "";
  for (const [f, s] of Object.entries(store.llmStats)) {
    const compPct = s.calls > 0 ? (((s.calls - s.illegal) / s.calls) * 100).toFixed(0) : "100";
    const totIn = s.input + s.cacheRead + s.cacheWrite;
    const cachePct = totIn > 0 ? ((s.cacheRead / totIn) * 100).toFixed(0) : "0";
    const avgSec = s.calls > 0 ? (s.totalLatencyMs / s.calls / 1000).toFixed(1) : "0.0";
    rows += `<tr>
      <td><strong style="color:${fCols[f]}">${U(f)}</strong><div style="font-size:9px;color:var(--muted);">${esc(s.model)}</div></td>
      <td>${s.calls} (${s.fallbacks} fb)</td>
      <td>${esc(compPct)}%</td>
      <td>${esc(cachePct)}%</td>
      <td>${esc(avgSec)}s</td>
      <td>$${esc(s.cost.toFixed(3))}</td>
    </tr>`;
  }

  const near = store.getTracesNear(currentIdx, 25);
  const traceHtml = near.map(tr => `
    <div class="trace-card${tr.validation_error ? " err" : ""}${tr.fallback_used ? " fallback" : ""}" style="cursor:pointer;" data-fidx="${tr.frameIdx}">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span><strong style="color:${fCols[tr.player_id]}">${U(tr.player_id)}</strong> • ${esc(tr.decision_kind)}</span>
        <span style="font-size:9.5px;color:var(--muted);">R${esc(tr.round)} • ${tr.latency_ms ? `${esc((Number(tr.latency_ms) / 1000).toFixed(1))}s` : "fb"}</span>
      </div>
      <div style="margin-top:2px;font-weight:700;color:#e2e8f0;">${tr.fallback_used ? "⚠ Fallback heurístico" : `🔧 ${esc(tr.tool_name)}`}</div>
      <div class="trace-args">${esc(JSON.stringify(tr.tool_args || {}))}</div>
      ${tr.validation_error ? `<div style="color:var(--danger);font-size:10px;margin-top:3px;">❌ ${esc(tr.validation_error)}</div>` : ""}
    </div>
  `).join("");

  pane.innerHTML = `
    <div class="inspector-box">
      <h4>Resumen Telemetría LLM (Partida Completa)</h4>
      <table class="token-matrix">
        <thead><tr><th>Facción</th><th>Calls</th><th>Legal</th><th>Cache</th><th>Lat.</th><th>Coste</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <div style="font-size:10px;color:var(--muted);text-transform:uppercase;margin:6px 0;">Decisiones Recientes (hasta Frame #${currentIdx})</div>
    ${traceHtml}
  `;

  pane.querySelectorAll("[data-fidx]").forEach(el => {
    el.onclick = () => { stopPlayback(); goToFrame(Number(el.dataset.fidx)); };
  });
}

function renderTokensTab(state) {
  const pane = document.getElementById("tab-tokens");
  if (!state) return;
  const fCols = store.factionColors;
  const factions = Object.keys(state.players).sort();
  const curSeq = currentFrame?.event?.seq ?? 0;

  let liveRows = "";
  for (const f of factions) {
    const col = fCols[f] || "#94a3b8";
    const sids = Object.values(state.systems)
      .filter(s => (s.command_tokens || []).includes(f))
      .map(s => s.system_id).sort();
    const chips = sids.length
      ? sids.map(sid => `<span class="token-chip" data-sys="${esc(sid)}" style="border-color:${col}">▲ ${esc(sid)}</span>`).join(" ")
      : `<span style="color:var(--muted)">—</span>`;
    liveRows += `<tr><td><strong style="color:${col}">${U(f)}</strong></td><td>${chips}</td></tr>`;
  }

  const rounds = Object.keys(store.tokensByRound).map(Number).sort((a, b) => b - a);
  let histHtml = "";
  for (const r of rounds) {
    const rMap = store.tokensByRound[r] || {};
    let rRows = "", any = false;
    for (const f of factions) {
      const col = fCols[f] || "#94a3b8";
      const entries = (rMap[f] || []).filter(e => e.seq <= curSeq);
      if (entries.length) any = true;
      const chips = entries.length
        ? entries.map(e => `<span class="token-chip" data-sys="${esc(e.system_id)}" style="border-color:${col};${e.removed ? "opacity:0.45;text-decoration:line-through;" : ""}">▲ ${esc(e.system_id)}</span>`).join(" ")
        : `<span style="color:var(--muted)">—</span>`;
      rRows += `<tr><td><strong style="color:${col}">${U(f)}</strong></td><td>${chips}</td></tr>`;
    }
    if (any) {
      histHtml += `<div class="inspector-box"><h4>Ronda ${esc(r)}${r === state.round ? " (Actual)" : ""}</h4><table class="token-matrix"><tbody>${rRows}</tbody></table></div>`;
    }
  }

  pane.innerHTML = `
    <div class="inspector-box">
      <h4><span>Fichas Activas en Tablero (R${esc(state.round)})</span>${spotlightFaction ? `<button class="spotlight-btn on" id="clear-spot">Quitar filtro</button>` : ""}</h4>
      <table class="token-matrix"><tbody>${liveRows}</tbody></table>
    </div>
    <div style="font-size:10px;color:var(--muted);text-transform:uppercase;margin:8px 0 4px;">Historial por Ronda</div>
    ${histHtml || `<div style="color:var(--muted);font-size:11px;">Aún no hay activaciones.</div>`}
  `;

  pane.querySelectorAll(".token-chip").forEach(el => {
    el.onclick = () => { selectedSystemId = el.dataset.sys; renderer.focusSystem(selectedSystemId); switchRightTab("inspector"); syncView(); };
  });
  const clr = document.getElementById("clear-spot");
  if (clr) clr.onclick = () => { spotlightFaction = null; syncView(); };
}

function renderChartsTab(state) {
  const pane = document.getElementById("tab-charts");
  if (!state) return;
  const fCols = store.factionColors;
  const rounds = Object.keys(store.roundMetrics).map(Number).sort((a, b) => a - b);
  const factions = Object.keys(state.players).sort();

  const metrics = [
    ["vp", "PV"],
    ["fleetVal", "Flota (rec)"],
    ["econ", "Res+Inf"],
    ["planets", "Planetas"],
    ["techs", "Techs"],
  ];

  const getVal = (m, f) => {
    const row = m?.[f];
    if (!row) return 0;
    if (chartMetric === "econ") return row.res + row.inf;
    return row[chartMetric] || 0;
  };

  let maxVal = 1;
  for (const r of rounds) {
    for (const f of factions) maxVal = Math.max(maxVal, getVal(store.roundMetrics[r], f));
  }

  const W = 315, H = 195, padL = 28, padR = 12, padT = 14, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xFor = i => padL + (rounds.length <= 1 ? plotW * 0.5 : (i / (rounds.length - 1)) * plotW);
  const yFor = v => padT + plotH - (v / maxVal) * plotH;

  let gridSvg = "";
  for (let k = 0; k <= 4; k++) {
    const v = Math.round((maxVal * k) / 4);
    const y = yFor(v);
    gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e2d4a" stroke-dasharray="3,3" />
      <text x="${padL - 5}" y="${y + 3}" text-anchor="end" fill="#8ea4c4" font-size="9">${v}</text>`;
  }
  rounds.forEach((r, i) => {
    const x = xFor(i);
    const isCur = r === state.round;
    gridSvg += `<text x="${x}" y="${H - 6}" text-anchor="middle" fill="${isCur ? "#f5c542" : "#8ea4c4"}" font-size="9.5" font-weight="${isCur ? "800" : "500"}">R${r}</text>`;
    if (isCur) gridSvg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#f5c542" stroke-opacity="0.45" stroke-dasharray="2,2" />`;
  });

  let linesSvg = "";
  for (const f of factions) {
    const col = fCols[f] || "#fff";
    const pts = rounds.map((r, i) => `${xFor(i).toFixed(1)},${yFor(getVal(store.roundMetrics[r], f)).toFixed(1)}`).join(" ");
    linesSvg += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}" />`;
    rounds.forEach((r, i) => {
      const cx = xFor(i), cy = yFor(getVal(store.roundMetrics[r], f));
      linesSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.2" fill="${col}" stroke="#050914" stroke-width="1"><title>${U(f)} R${esc(r)}: ${esc(getVal(store.roundMetrics[r], f))}</title></circle>`;
    });
  }

  // Live power comparison bars at current frame
  const sums = factions.map(f => ({ f, pl: state.players[f], sum: computePlayerSummary(state, f) }))
    .sort((a, b) => b.pl.vp - a.pl.vp || b.sum.fleetPlasticValue - a.sum.fleetPlasticValue);
  const maxFleet = Math.max(1, ...sums.map(x => x.sum.fleetPlasticValue));

  const compRows = sums.map(({ f, pl, sum }) => `
    <tr>
      <td><strong style="color:${fCols[f]}">${U(f)}</strong></td>
      <td><strong>${esc(pl.vp)}</strong></td>
      <td>${esc(sum.totalRes)}/${esc(sum.totalInf)}</td>
      <td>${esc(sum.totalShips)} (${esc(sum.fleetPlasticValue)}r)</td>
      <td>${esc(pl.technologies.length)}</td>
    </tr>
  `).join("");

  pane.innerHTML = `
    <div class="inspector-box">
      <h4>Evolución por Ronda</h4>
      <div class="filter-bar">${metrics.map(([k, lbl]) => `<button class="filter-pill${chartMetric === k ? " on" : ""}" data-m="${k}">${lbl}</button>`).join("")}</div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:rgba(5,9,20,0.65);border-radius:6px;border:1px solid var(--border);">
        ${gridSvg}${linesSvg}
      </svg>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:6px;font-size:10px;">
        ${factions.map(f => `<span><span class="faction-dot" style="background:${fCols[f]};width:8px;height:8px;"></span> ${U(f)}</span>`).join("")}
      </div>
    </div>
    <div class="inspector-box">
      <h4>Balance de Poder Actual (R${esc(state.round)})</h4>
      <table class="token-matrix">
        <thead><tr><th>Facción</th><th>PV</th><th>R/I</th><th>Flota</th><th>Tech</th></tr></thead>
        <tbody>${compRows}</tbody>
      </table>
    </div>
  `;

  pane.querySelectorAll("[data-m]").forEach(btn => {
    btn.onclick = () => { chartMetric = btn.dataset.m; renderChartsTab(state); };
  });
}

// ---------------------------------------------------------------------------
// Scrubber Ticks, Round Jumps, Frame Navigation
// ---------------------------------------------------------------------------

function rebuildTimelineChrome() {
  const scrubber = document.getElementById("scrubber");
  const maxIdx = Math.max(0, store.length - 1);
  scrubber.min = 0;
  scrubber.max = maxIdx;

  // Color-coded story ticks on scrubber bar!
  const ticksEl = document.getElementById("scrubber-ticks");
  ticksEl.innerHTML = "";
  if (maxIdx > 0) {
    const frag = document.createDocumentFragment();
    const addTicks = (arr, cls) => {
      for (const idx of arr) {
        const d = document.createElement("div");
        d.className = `tick-mark ${cls}`;
        d.style.left = `${(idx / maxIdx) * 100}%`;
        frag.appendChild(d);
      }
    };
    addTicks(store.markers.combat, "combat");
    addTicks(store.markers.vp, "vp");
    addTicks(store.markers.diplo, "diplo");
    addTicks(store.markers.agenda, "agenda");
    ticksEl.appendChild(frag);
  }

  // Round jump buttons
  const jumps = document.getElementById("round-jumps");
  jumps.innerHTML = "";
  for (const [r, idx] of [...store.roundFirstIdx.entries()].sort((a, b) => a[0] - b[0])) {
    const btn = document.createElement("button");
    btn.className = "round-btn";
    btn.textContent = `R${r}`;
    btn.dataset.round = r;
    btn.onclick = () => { stopPlayback(); goToFrame(idx); };
    jumps.appendChild(btn);
  }
}

function syncView(triggerVfx = false) {
  if (!currentFrame) return;
  const st = currentFrame.stateAfter;
  renderer.setSceneData({
    state: st,
    factionColors: store.factionColors,
    selectedSystemId,
    spotlightFaction,
    focusSystems: currentFrame.focusSystems,
    event: currentFrame.event,
    triggerVfx,
  });
  rebuildHudDom(st);
  renderTabletopStrip(st);
  renderLeftSidebar(st);
  renderLiveStage(currentFrame);
  renderEventFeed();
  renderObjectivesTab(st);
  renderInspector(st);
  renderDiplomacyTab();
  renderLlmTab();
  renderTokensTab(st);
  renderChartsTab(st);
  if (matOpenFaction) renderPlayerMat();
}

function goToFrame(idx, triggerVfx = true) {
  if (store.length === 0) return;
  currentIdx = Math.max(0, Math.min(store.length - 1, idx));
  currentFrame = store.getFrame(currentIdx);
  const st = currentFrame.stateAfter;

  document.getElementById("scrubber").value = currentIdx;
  document.getElementById("frame-counter").textContent = `${currentIdx} / ${store.length - 1}`;
  document.getElementById("current-event-banner").textContent = `#${currentFrame.event.seq} — ${formatEventText(currentFrame.event)}`;

  document.querySelectorAll(".round-btn").forEach(btn => {
    btn.classList.toggle("active", Number(btn.dataset.round) === st.round);
  });

  if (autoFollow && currentFrame.focusSystems.length > 0) {
    renderer.focusSystem(currentFrame.focusSystems[0]);
  }
  syncView(triggerVfx);
}

// ---------------------------------------------------------------------------
// Log Loading & LIVE Polling
// ---------------------------------------------------------------------------

// Character offset (into the fetched/loaded text) up to which complete lines were ingested.
// The log is append-only, so LIVE polls only split & parse the new tail.
let ingestedChars = 0;
// Header fingerprint of the loaded log (see log_text.js): a LIVE poll whose text starts differently means
// the file was replaced by another match (even one that is already longer).
let headerFingerprint = "";
// True while the served log ends with a partial (not yet newline-terminated) line that was left for later.
let pendingTail = false;

// Corrupt / skipped lines, legacy schema and a pending partial last line are shown in the header
// (not only on the console).
function updateLogWarnings() {
  const el = document.getElementById("log-warnings");
  if (!el) return;
  const parts = [];
  const details = [];
  if (store.legacy) {
    parts.push(`Legacy v${store.schemaVersion}`);
    details.push(
      `Log de esquema legacy ${store.schemaVersion}: se puede ver, pero no es verificable con el motor actual ` +
      "(sin cadena de hashes ni acciones registradas)."
    );
  }
  if (store.skippedLines > 0) {
    parts.push(`⚠ ${store.skippedLines} línea${store.skippedLines === 1 ? "" : "s"} omitida${store.skippedLines === 1 ? "" : "s"}`);
    for (const sk of store.skipped.slice(0, 12)) details.push(`Línea ${sk.line}: ${sk.reason}`);
    if (store.skippedLines > 12) details.push(`… y ${store.skippedLines - 12} más (ver consola).`);
  }
  if (pendingTail) {
    parts.push("línea final incompleta");
    details.push("La última línea del log aún no está completa (partida en curso o archivo truncado).");
  }
  el.textContent = parts.join(" · ");
  el.title = details.join("\n");
  el.classList.toggle("hidden", parts.length === 0);
}

function processText(text, resetAll = true, { includeTail = true, quiet = false } = {}) {
  const start = resetAll ? 0 : ingestedChars;
  const { lines, end, pending } = sliceCompleteLines(text, start, includeTail);
  ingestedChars = end;
  pendingTail = pending;
  if (resetAll) headerFingerprint = fingerprintOf(text);
  const wasAtEnd = store.length === 0 || currentIdx >= store.length - 1;
  const added = store.ingestLines(lines, resetAll);
  updateLogWarnings();
  if (!store.matchHeader || store.length === 0) {
    if (resetAll && !quiet) alert("Archivo .jsonl inválido (no se encontró match_header).");
    return false;
  }
  if (!added && !resetAll) return true;

  document.getElementById("empty-drop").classList.add("hidden");
  document.getElementById("match-title").textContent =
    `${store.matchHeader.match_id} • ${store.ruleset || "lite-1"} • Seed ${store.matchHeader.seed} • ${store.matchHeader.num_players}J`;
  document.getElementById("hdr-vp-goal").textContent = `Meta: ${store.matchHeader.vp_to_win || 10} PV`;

  rebuildTimelineChrome();
  if (resetAll) {
    selectedSystemId = null;
    spotlightFaction = null;
    goToFrame(liveTimer ? store.length - 1 : 0, false);
  } else if (wasAtEnd) {
    goToFrame(store.length - 1, true);
  } else {
    document.getElementById("frame-counter").textContent = `${currentIdx} / ${store.length - 1}`;
  }

  if (liveTimer && store.liveState?.phase === "game_over") stopLiveMode();
  return true;
}

async function loadLogUrl(url) {
  stopPlayback();
  const safe = safeLogUrl(url);
  if (!safe) {
    console.warn("Refusing to load log from non same-origin / non .jsonl URL:", url);
    alert("Solo se pueden cargar logs .jsonl del mismo servidor (ruta relativa, p. ej. /logs/partida.jsonl).");
    return;
  }
  if (liveTimer && safe !== activeLogUrl) stopLiveMode();
  activeLogUrl = safe;
  const sep = safe.includes("?") ? "&" : "?";
  const resp = await fetch(`${safe}${sep}_t=${Date.now()}`, { cache: "no-store" });
  // A served log may still be being written: keep a partial last line pending instead of dropping it.
  if (resp.ok) processText(await resp.text(), true, { includeTail: "auto" });
}

// A file picked from disk replaces any served log: LIVE polling must not overwrite it.
async function loadLocalLogFile(file) {
  stopPlayback();
  stopLiveMode();
  activeLogUrl = null;
  processText(await file.text(), true);
}

let livePollInFlight = false;

async function pollLiveLog() {
  if (!activeLogUrl || livePollInFlight) return;
  livePollInFlight = true;
  try {
    const sep = activeLogUrl.includes("?") ? "&" : "?";
    const resp = await fetch(`${activeLogUrl}${sep}_t=${Date.now()}`, { cache: "no-store" });
    if (!resp.ok) return;
    const text = await resp.text();
    const replaced = store.length > 0 && isReplacedLog(text, headerFingerprint);
    if (store.length === 0 || text.length < ingestedChars || replaced) {
      // First load, or the file was truncated / replaced by another match: rebuild from scratch.
      processText(text, true, { includeTail: false, quiet: true });
    } else if (text.length > ingestedChars) {
      processText(text, false, { includeTail: false });
    }
  } catch (err) {
    console.warn("Live poll error:", err);
  } finally {
    livePollInFlight = false;
  }
}

function startLiveMode() {
  if (!activeLogUrl || !safeLogUrl(activeLogUrl)) {
    alert("El modo LIVE requiere cargar una partida servida desde `tibench view`.");
    return;
  }
  stopPlayback();
  const btn = document.getElementById("btn-live");
  btn.classList.add("live-on");
  btn.textContent = "🔴 LIVE";
  pollLiveLog();
  if (!liveTimer) liveTimer = setInterval(pollLiveLog, 1500);
}

function stopLiveMode() {
  if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
  const btn = document.getElementById("btn-live");
  btn.classList.remove("live-on");
  btn.textContent = "⚪ LIVE";
}

function stopPlayback() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  document.getElementById("btn-play").textContent = "▶ Play";
}

function togglePlayback() {
  if (playTimer) { stopPlayback(); return; }
  if (currentIdx >= store.length - 1) goToFrame(0, false);
  const ms = Number(document.getElementById("speed-select").value);
  document.getElementById("btn-play").textContent = "⏸ Pausa";
  playTimer = setInterval(() => {
    if (currentIdx >= store.length - 1) { stopPlayback(); return; }
    goToFrame(currentIdx + 1, true);
  }, ms);
}

function jumpMarker(list, dir = 1) {
  stopPlayback();
  if (dir > 0) {
    const nxt = list.find(i => i > currentIdx);
    if (nxt !== undefined) goToFrame(nxt, true);
  } else {
    for (let k = list.length - 1; k >= 0; k--) {
      if (list[k] < currentIdx) { goToFrame(list[k], true); return; }
    }
  }
}

// ---------------------------------------------------------------------------
// Bootstrap & Event Bindings
// ---------------------------------------------------------------------------

async function populateLogPicker() {
  // staticMode = no `tibench view` API; an empty logs/ on a local server still allows LIVE (log_text.js).
  const { logs, staticMode } = await probeLogSources((url, opts) => fetch(url, opts));

  if (!logs || logs.length === 0) return { staticMode, defaultUrl: null };

  const sel = document.getElementById("log-picker");
  sel.style.display = "inline-block";
  for (const item of logs) {
    const opt = document.createElement("option");
    opt.value = item.url;
    const kb = Math.round((item.size || 0) / 1024);
    opt.textContent = `${item.name}${item.legacy ? ` [legacy v${item.schema_version || "1.0"}, no verificable]` : ""} (${kb} KB)`;
    sel.appendChild(opt);
  }
  sel.onchange = () => {
    if (sel.value) loadLogUrl(sel.value);
  };
  return { staticMode, defaultUrl: logs[0].url };
}

// ---------------------------------------------------------------------------
// Hangar 3D Miniature Showroom & Custom STL / OBJ Loader
// ---------------------------------------------------------------------------

function currentHangarSlotKey() {
  return hangarScope === "global" ? hangarUnit : `${hangarScope}:${hangarUnit}`;
}

function getHangarPreviewColor() {
  if (hangarScope !== "global") {
    return store.factionColors?.[hangarScope] || FACTIONS[hangarScope]?.color || "#3b82f6";
  }
  return "#3b82f6";
}

function buildAndApplyCustomRecord(rec) {
  const baseUnit = rec.slotKey.includes(":") ? rec.slotKey.split(":")[1] : rec.slotKey;
  const slotDef = UNIT_SLOT_MAP[baseUnit] || { targetExtent: 1.1 };
  const mesh = parseModelFile(rec.filename, rec.buffer, {
    targetExtent: slotDef.targetExtent,
    upAxis: rec.upAxis || "z",
    yawSteps: rec.yawSteps || 0,
    scaleMult: rec.scaleMult || 1.0,
  });
  renderer.setCustomMesh(rec.slotKey, mesh);
  return mesh;
}

async function restoreSavedCustomModels() {
  const rows = await customModelStore.listAll();
  for (const rec of rows) {
    try {
      customRecords.set(rec.slotKey, rec);
      buildAndApplyCustomRecord(rec);
    } catch (err) {
      console.warn("Failed to restore custom model", rec.slotKey, err);
    }
  }
}

function openHangarModal() {
  hangarOpen = true;
  document.getElementById("hangar-modal").classList.add("open");
  if (!previewRenderer) {
    previewRenderer = new MiniPreviewRenderer(document.getElementById("hangar-canvas"));
  }
  previewRenderer.start();
  renderHangarUi();
}

function closeHangarModal() {
  hangarOpen = false;
  document.getElementById("hangar-modal").classList.remove("open");
  if (previewRenderer) previewRenderer.stop();
}

function renderHangarUi() {
  if (!hangarOpen || !renderer) return;

  // Mode buttons
  document.getElementById("btn-style-real").classList.toggle("active-toggle", renderer.modelStyle === "ti4_real");
  document.getElementById("btn-style-proc").classList.toggle("active-toggle", renderer.modelStyle === "procedural");

  // Faction scope pills
  const fPills = document.getElementById("hangar-faction-pills");
  const scopes = [{ id: "global", label: "Global (Todas)", color: "#38bdf8" }];
  for (const [fid, fdef] of Object.entries(FACTIONS)) {
    scopes.push({ id: fid, label: fdef.short, color: store.factionColors?.[fid] || fdef.color });
  }
  fPills.innerHTML = scopes.map(sc => {
    const active = sc.id === hangarScope;
    const hasOverrides = sc.id !== "global" && [...customRecords.keys()].some(k => k.startsWith(`${sc.id}:`));
    return `<button data-scope="${sc.id}" class="${active ? "active-toggle" : ""}" style="border-color:${active ? "#f5c542" : sc.color}">
      <span class="faction-dot" style="background:${sc.color}"></span>${esc(sc.label)}${hasOverrides ? " ★" : ""}
    </button>`;
  }).join("");
  fPills.querySelectorAll("button").forEach(b => {
    b.onclick = () => {
      hangarScope = b.dataset.scope;
      renderHangarUi();
    };
  });

  // Unit grid
  const uGrid = document.getElementById("hangar-unit-grid");
  uGrid.innerHTML = UNIT_SLOTS.map(u => {
    const slotKey = hangarScope === "global" ? u.key : `${hangarScope}:${u.key}`;
    const isCustom = customRecords.has(slotKey) || (hangarScope === "global" && customRecords.has(u.key));
    const mesh = renderer.getActiveMeshData(slotKey);
    const tris = mesh?.meta?.tris ?? Math.floor((mesh?.indices?.length || 0) / 3);
    return `<button class="hangar-unit-btn${u.key === hangarUnit ? " active" : ""}" data-unit="${u.key}">
      <strong style="font-size:11px;">${esc(u.label)}</strong>
      <div class="u-meta">
        <span>${tris.toLocaleString()} tris</span>
        ${isCustom ? `<span class="hangar-custom-tag">STL</span>` : ""}
      </div>
    </button>`;
  }).join("");
  uGrid.querySelectorAll("button").forEach(b => {
    b.onclick = () => {
      hangarUnit = b.dataset.unit;
      renderHangarUi();
    };
  });

  // Update 3D turntable preview
  const slotKey = currentHangarSlotKey();
  const activeMesh = renderer.getActiveMeshData(slotKey);
  const unitDef = UNIT_SLOT_MAP[hangarUnit];
  const scopeLabel = hangarScope === "global" ? "GLOBAL" : FACTIONS[hangarScope]?.short.toUpperCase() || hangarScope.toUpperCase();
  document.getElementById("hangar-slot-badge").textContent = `${scopeLabel} • ${unitDef?.label || hangarUnit}`;
  document.getElementById("hangar-mesh-title").textContent =
    `${unitDef?.label || hangarUnit}${hangarScope !== "global" ? ` (${FACTIONS[hangarScope]?.short || hangarScope})` : ""}`;
  if (activeMesh) {
    const tris = activeMesh.meta?.tris ?? Math.floor(activeMesh.indices.length / 3);
    const src = activeMesh.meta?.source || (renderer.modelStyle === "ti4_real" ? "TI4-TTPG" : "Procedural");
    document.getElementById("hangar-mesh-stats").textContent = `${tris.toLocaleString()} tris • ${src}`;
    if (previewRenderer) previewRenderer.setMesh(activeMesh, getHangarPreviewColor());
  }

  // Custom slot tweak controls
  const rec = customRecords.get(slotKey);
  const ctlBox = document.getElementById("hangar-custom-controls");
  if (rec) {
    ctlBox.style.display = "block";
    document.getElementById("hangar-custom-fname").textContent = `Custom activo: ${rec.filename}`;
    document.getElementById("btn-hangar-upaxis").textContent = `Eje: ${rec.upAxis === "z" ? "Z-Up (STL)" : "Y-Up (OBJ)"}`;
    document.getElementById("btn-hangar-yaw").textContent = `↻ Proa: ${(rec.yawSteps || 0) * 90}°`;
    document.getElementById("hangar-slot-scale").value = rec.scaleMult || 1.0;
    document.getElementById("hangar-slot-scale-val").textContent = `${Number(rec.scaleMult || 1.0).toFixed(2)}×`;
  } else {
    ctlBox.style.display = "none";
  }

  // Curated Thingiverse & Printables references list
  const refBox = document.getElementById("hangar-refs-list");
  if (!refBox.dataset.built) {
    refBox.dataset.built = "1";
    refBox.innerHTML = COMMUNITY_MODEL_REFERENCES.map(grp => `
      <div class="hangar-ref-group">
        <h5>${esc(grp.group)}</h5>
        <div style="font-size:10px;color:var(--muted);margin-bottom:4px;">${esc(grp.desc)}</div>
        ${grp.items.map(it => {
          const dot = it.faction ? `<span class="faction-dot" style="background:${FACTIONS[it.faction]?.color || "#38bdf8"};margin-right:6px;"></span>` : "";
          return `<a class="hangar-ref-link" href="${esc(it.url)}" target="_blank" rel="noopener noreferrer">
            <span style="display:flex;align-items:center;">${dot}${esc(it.title)}</span>
            <span style="color:var(--accent);font-size:10px;">Abrir ↗</span>
          </a>`;
        }).join("")}
      </div>
    `).join("");
  }
}

async function handleCustomModelFile(file) {
  if (!file) return;
  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".stl") && !lower.endsWith(".obj")) {
    alert("Formato no soportado. Usa un archivo .stl o .obj.");
    return;
  }
  try {
    const buffer = await file.arrayBuffer();
    const slotKey = currentHangarSlotKey();
    const rec = {
      slotKey,
      filename: file.name,
      buffer,
      upAxis: lower.endsWith(".stl") ? "z" : "y",
      yawSteps: 0,
      scaleMult: 1.0,
      savedAt: Date.now(),
    };
    buildAndApplyCustomRecord(rec);
    customRecords.set(slotKey, rec);
    await customModelStore.save(rec);
    renderHangarUi();
  } catch (err) {
    alert("Error cargando modelo 3D: " + err.message);
  }
}

async function main() {
  const canvas = document.getElementById("gl-canvas");
  renderer = new GalaxyRenderer3D(canvas, {
    onSelectSystem: sid => {
      selectedSystemId = sid;
      switchRightTab("inspector");
      if (currentFrame) renderInspector(currentFrame.stateAfter);
    },
    onHoverSystem: sid => renderHoverCard(sid),
    onFrameHud: perf => updateHudPositions(perf),
    onModelsReady: () => {
      if (hangarOpen) renderHangarUi();
    },
  });
  await renderer.init();
  await restoreSavedCustomModels();

  // Hangar 3D / STL Modal bindings
  document.getElementById("btn-hangar").onclick = openHangarModal;
  document.getElementById("btn-close-hangar").onclick = closeHangarModal;
  document.getElementById("hangar-modal").onclick = e => {
    if (e.target.id === "hangar-modal") closeHangarModal();
  };
  document.getElementById("btn-style-real").onclick = () => {
    renderer.setModelStyle("ti4_real");
    renderHangarUi();
  };
  document.getElementById("btn-style-proc").onclick = () => {
    renderer.setModelStyle("procedural");
    renderHangarUi();
  };
  document.getElementById("hangar-global-scale").oninput = e => {
    const val = Number(e.target.value);
    document.getElementById("hangar-global-scale-val").textContent = `${val.toFixed(2)}×`;
    renderer.setMiniScale(val);
  };
  document.getElementById("hangar-file-input").onchange = async e => {
    const f = e.target.files?.[0];
    if (f) await handleCustomModelFile(f);
    e.target.value = "";
  };
  const dropzone = document.getElementById("hangar-dropzone");
  dropzone.addEventListener("dragover", e => { e.preventDefault(); e.stopPropagation(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", async e => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove("dragover");
    const f = e.dataTransfer?.files?.[0];
    if (f) await handleCustomModelFile(f);
  });
  document.getElementById("btn-hangar-upaxis").onclick = async () => {
    const rec = customRecords.get(currentHangarSlotKey());
    if (!rec) return;
    rec.upAxis = rec.upAxis === "z" ? "y" : "z";
    buildAndApplyCustomRecord(rec);
    await customModelStore.save(rec);
    renderHangarUi();
  };
  document.getElementById("btn-hangar-yaw").onclick = async () => {
    const rec = customRecords.get(currentHangarSlotKey());
    if (!rec) return;
    rec.yawSteps = ((rec.yawSteps || 0) + 1) % 4;
    buildAndApplyCustomRecord(rec);
    await customModelStore.save(rec);
    renderHangarUi();
  };
  document.getElementById("hangar-slot-scale").oninput = async e => {
    const rec = customRecords.get(currentHangarSlotKey());
    if (!rec) return;
    rec.scaleMult = Number(e.target.value);
    document.getElementById("hangar-slot-scale-val").textContent = `${rec.scaleMult.toFixed(2)}×`;
    buildAndApplyCustomRecord(rec);
    await customModelStore.save(rec);
    renderHangarUi();
  };
  document.getElementById("btn-hangar-reset-slot").onclick = async () => {
    const sk = currentHangarSlotKey();
    customRecords.delete(sk);
    await customModelStore.remove(sk);
    renderer.setCustomMesh(sk, null);
    renderHangarUi();
  };
  document.getElementById("btn-hangar-clear-all").onclick = async () => {
    if (customRecords.size === 0) return;
    const keys = [...customRecords.keys()];
    customRecords.clear();
    await customModelStore.clearAll();
    for (const k of keys) renderer.setCustomMesh(k, null);
    renderHangarUi();
  };

  // Camera presets
  document.querySelectorAll("[data-cam]").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll("[data-cam]").forEach(b => b.classList.remove("active-toggle"));
      btn.classList.add("active-toggle");
      renderer.setCameraPreset(btn.dataset.cam);
    };
  });

  document.getElementById("btn-autofollow").onclick = e => {
    autoFollow = !autoFollow;
    e.currentTarget.classList.toggle("active-toggle", autoFollow);
  };

  // Visual layer toggles
  const bindToggle = (id, fn) => {
    document.getElementById(id).onclick = e => {
      const on = e.currentTarget.classList.toggle("active-toggle");
      fn(on);
      if (currentFrame) syncView(false);
    };
  };
  bindToggle("toggle-labels", on => (hudOptions.labels = on));
  bindToggle("toggle-fleets", on => (hudOptions.fleets = on));
  bindToggle("toggle-borders", on => (renderer.layers.borders = on));
  bindToggle("toggle-arcs", on => (renderer.layers.arcs = on));
  bindToggle("toggle-pds", on => (renderer.layers.pdsRange = on));
  bindToggle("toggle-seats", on => (renderer.layers.seats = on));

  // Zen mode
  document.getElementById("btn-zen").onclick = e => {
    const zen = document.getElementById("main-grid").classList.toggle("zen-mode");
    e.currentTarget.classList.toggle("active-toggle", zen);
  };

  // Tabs
  document.querySelectorAll(".tab").forEach(tab => {
    tab.onclick = () => switchRightTab(tab.dataset.tab);
  });

  // Modal close
  document.getElementById("btn-close-mat").onclick = closePlayerMat;
  document.getElementById("mat-modal").onclick = e => {
    if (e.target.id === "mat-modal") closePlayerMat();
  };

  // Timeline controls
  document.getElementById("btn-prev").onclick = () => { stopPlayback(); goToFrame(currentIdx - 1, false); };
  document.getElementById("btn-next").onclick = () => { stopPlayback(); goToFrame(currentIdx + 1, true); };
  document.getElementById("btn-play").onclick = togglePlayback;
  document.getElementById("scrubber").oninput = e => { stopPlayback(); goToFrame(Number(e.target.value), false); };
  document.getElementById("speed-select").onchange = () => { if (playTimer) { stopPlayback(); togglePlayback(); } };
  document.getElementById("btn-prev-combat").onclick = () => jumpMarker(store.markers.combat, -1);
  document.getElementById("btn-next-combat").onclick = () => jumpMarker(store.markers.combat, 1);
  document.getElementById("btn-next-vp").onclick = () => jumpMarker(store.markers.vp, 1);
  document.getElementById("btn-next-diplo").onclick = () => jumpMarker(store.markers.diplo, 1);

  document.getElementById("btn-live").onclick = () => {
    if (liveTimer) stopLiveMode();
    else startLiveMode();
  };

  // File load & drag-drop
  document.getElementById("file-input").onchange = async e => {
    const file = e.target.files[0];
    if (file) loadLocalLogFile(file);
  };
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", async e => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".stl") || lower.endsWith(".obj")) {
      if (!hangarOpen) openHangarModal();
      await handleCustomModelFile(file);
    } else {
      loadLocalLogFile(file);
    }
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", e => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "Escape") { closePlayerMat(); closeHangarModal(); }
    else if (e.key === "m" || e.key === "M") { hangarOpen ? closeHangarModal() : openHangarModal(); }
    else if (e.key === "ArrowRight") { stopPlayback(); goToFrame(currentIdx + 1, true); }
    else if (e.key === "ArrowLeft") { stopPlayback(); goToFrame(currentIdx - 1, false); }
    else if (e.key === " ") { e.preventDefault(); togglePlayback(); }
    else if (e.key === "z" || e.key === "Z") document.getElementById("btn-zen").click();
    else if (e.key === "1") renderer.setCameraPreset("table");
    else if (e.key === "2") renderer.setCameraPreset("top");
    else if (e.key === "3") renderer.setCameraPreset("cinematic");
    else if (e.key === "4") renderer.setCameraPreset("mecatol");
  });

  const { staticMode, defaultUrl } = await populateLogPicker();

  // Auto-load ?log=... query parameter (supports &live=1 &frame=N), or auto-open default demo on GitHub Pages
  const params = new URLSearchParams(window.location.search);
  const rawLog = params.get("log");
  const logUrl = rawLog ? safeLogUrl(rawLog) : (staticMode ? defaultUrl : null);
  if (rawLog && !logUrl) {
    console.warn("Ignoring ?log= that is not a same-origin relative .jsonl path:", rawLog);
  }
  const wantLive = params.get("live") === "1" || params.get("live") === "true";
  const startFrame = params.get("frame") ? Number(params.get("frame")) : null;
  if (logUrl) {
    activeLogUrl = logUrl;
    const picker = document.getElementById("log-picker");
    if (picker) picker.value = logUrl;
    if (wantLive && !staticMode) startLiveMode();
    else {
      await loadLogUrl(logUrl);
      if (Number.isFinite(startFrame) && startFrame > 0) {
        goToFrame(startFrame, false);
      }
    }
  }
}

main().catch(err => {
  console.error("Failed to initialize 3D tabletop viewer:", err);
  alert("Error inicializando el visualizador 3D: " + err.message);
});
