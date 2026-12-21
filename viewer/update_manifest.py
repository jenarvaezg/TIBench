"""Refresh viewer/demos/manifest.json from the demo logs: file sizes + schema/legacy labels.

Run after adding or regenerating a demo:

    uv run python viewer/update_manifest.py           # rewrite the manifest
    uv run python viewer/update_manifest.py --check   # exit 1 if it is stale (used by the tests)

Entry names are kept. A demo whose header has a legacy ``schema_version`` (1.0) gets ``"legacy": true``: the viewer
labels it "legacy v1.0, no verificable" and ``tibench verify-replay`` reports it as legacy (exit 3) unless
``--allow-legacy``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEMOS = Path(__file__).resolve().parent / "demos"
MANIFEST = DEMOS / "manifest.json"
LEGACY_SCHEMA_VERSIONS = {"1.0"}  # keep in sync with tibench.engine.replay.LEGACY_SCHEMA_VERSIONS


def header_schema(path: Path) -> str:
    with path.open("r", encoding="utf-8") as fh:
        header = json.loads(fh.readline())
    if header.get("record_type") != "match_header":
        raise ValueError(f"{path}: first line is not a match_header")
    return str(header.get("schema_version", "1.0"))


def build_manifest(entries: list[dict]) -> list[dict]:
    out = []
    for entry in entries:
        path = DEMOS / Path(entry["url"]).name
        schema = header_schema(path)
        lf_size = len(path.read_bytes().replace(b"\r\n", b"\n"))
        item = {"name": entry["name"], "url": entry["url"], "size": lf_size, "schema_version": schema}
        if schema in LEGACY_SCHEMA_VERSIONS:
            item["legacy"] = True
        out.append(item)
    return out


def main(argv: list[str]) -> int:
    current = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fresh = build_manifest(current)
    if "--check" in argv:
        if fresh != current:
            print(f"{MANIFEST} is stale; run: python viewer/update_manifest.py", file=sys.stderr)
            return 1
        return 0
    MANIFEST.write_text(json.dumps(fresh, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {MANIFEST} ({len(fresh)} demos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
