// Pure helpers for loading / LIVE-tailing .jsonl logs (no DOM: unit-tested from tests/ with node).

// First bytes of the header line (sorted keys: agent_labels, created_utc, engine_config/match_id, ...).
// A LIVE poll whose text starts differently means the file was replaced by another match / re-run.
export const HEADER_FINGERPRINT_CHARS = 2048;

export function fingerprintOf(text) {
  const nl = text.indexOf("\n");
  return text.slice(0, Math.min(nl < 0 ? text.length : nl, HEADER_FINGERPRINT_CHARS));
}

// True when `text` (a fresh fetch of the LIVE log) is no longer the file whose header produced `fingerprint`.
export function isReplacedLog(text, fingerprint) {
  if (!fingerprint) return false;
  const nl = text.indexOf("\n");
  // Header line still being written (shorter than what we saw): only "replaced" if the prefix disagrees.
  const now = fingerprintOf(text);
  if (nl < 0 && now.length < fingerprint.length) return !fingerprint.startsWith(now);
  return now !== fingerprint;
}

// Complete (newline-terminated) lines of text[start:].
// The trailing partial line is included when `includeTail === true` (whole file picked from disk); with "auto"
// (served file that may still be growing) only if it already parses as JSON; with false (LIVE polling) never.
// Returns { lines, end, pending }: `end` = offset up to which text was consumed, `pending` = a partial line remains.
export function sliceCompleteLines(text, start, includeTail) {
  const lastNl = text.lastIndexOf("\n") + 1;
  let end = lastNl;
  if (includeTail === true) end = text.length;
  else if (includeTail === "auto" && lastNl < text.length) {
    try {
      JSON.parse(text.slice(Math.max(lastNl, start)));
      end = text.length;
    } catch {
      end = lastNl;
    }
  }
  if (end < start) end = start;
  const lines = text.slice(start, end).split(/\r?\n/).filter(l => l.trim().length > 0);
  return { lines, end, pending: text.slice(end).trim().length > 0 };
}

// Where the log picker gets its entries from. `fetchFn` = window.fetch (injectable for tests).
// staticMode = no `tibench view` API (GitHub Pages / file://). A local server with an EMPTY logs/ is NOT static,
// so `?log=/logs/x.jsonl&live=1` still starts LIVE and waits for the match file to appear.
export async function probeLogSources(fetchFn) {
  let logs = null;
  let apiAvailable = false;
  try {
    const resp = await fetchFn("/api/logs", { cache: "no-store" });
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data)) {
        apiAvailable = true;
        if (data.length > 0) logs = data;
      }
    }
  } catch {
    // static host (GitHub Pages) or file://
  }
  if (!logs) {
    try {
      const resp = await fetchFn("./demos/manifest.json", { cache: "no-store" });
      if (resp.ok) {
        const data = await resp.json();
        if (Array.isArray(data) && data.length > 0) logs = data;
      }
    } catch {
      // offline / file:// without fetch
    }
  }
  return { logs, staticMode: !apiAvailable };
}
