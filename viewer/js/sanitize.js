// Untrusted-input helpers for the replay viewer.
//
// Everything read from a .jsonl log (faction ids, system/planet ids, LLM tool names, chat messages,
// reasons, model names, agent labels...) is untrusted: LLMs write parts of it and logs get shared.
// Every log-derived value interpolated into an innerHTML template must go through esc()/upperEsc(),
// colors through isSafeColor()/sanitizeFactionColors(), and log URLs through safeLogUrl().

import { DEFAULT_FACTION_COLORS } from "./catalog.js";

export function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Escaped upper-case label (faction ids, outcomes, ...).
export function upperEsc(str) {
  return esc(String(str ?? "").toUpperCase());
}

const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

export function isSafeColor(c) {
  return typeof c === "string" && HEX_COLOR_RE.test(c);
}

// faction_colors come from the log header and end up in style attributes and WebGL colors: keep only
// #hex values, in a prototype-less map so lookups like colors["__proto__"] are simply undefined.
export function sanitizeFactionColors(raw) {
  const out = Object.create(null);
  for (const [k, v] of Object.entries(DEFAULT_FACTION_COLORS)) out[k] = v;
  if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw)) {
      if (isSafeColor(v)) out[k] = v;
      else console.warn(`Ignoring invalid faction color for ${JSON.stringify(k)}: ${JSON.stringify(v)}`);
    }
  }
  return out;
}

// Only same-origin relative .jsonl paths may be loaded via ?log= or the picker: no absolute URLs,
// protocol-relative `//host`, `javascript:` / `data:` schemes, backslashes or control characters.
// Returns the (trimmed) path to fetch, or null.
export function safeLogUrl(raw, baseHref = globalThis.location?.href) {
  if (typeof raw !== "string" || !baseHref) return null;
  const s = raw.trim();
  if (!s || s.length > 1024) return null;
  if (/[\\\u0000-\u001f\u007f]/.test(s)) return null;
  if (/^[a-z][a-z0-9+.-]*:/i.test(s) || s.startsWith("//")) return null;
  let u, base;
  try {
    base = new URL(baseHref);
    u = new URL(s, base);
  } catch {
    return null;
  }
  if (u.origin !== base.origin) return null;
  if (!/\.jsonl$/i.test(u.pathname)) return null;
  return s;
}
