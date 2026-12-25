"""Development-only official rules search (tools/rules_rag): index build, search and source hygiene."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "rules_rag"


@pytest.fixture(scope="module")
def tool(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Copy of the tool without an index, so tests never touch the checkout."""
    dst = tmp_path_factory.mktemp("rag") / "rules_rag"
    shutil.copytree(TOOL, dst, ignore=shutil.ignore_patterns("chunks.*", "__pycache__"))
    return dst


def _search(tool: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(tool / "search.py"), *args], capture_output=True, text=True, encoding="utf-8"
    )


def test_first_search_builds_index_and_finds_card(tool: Path) -> None:
    res = _search(tool, "Turn Their Fleets to Dust", "--src", "cards", "--full", "-k", "1")
    assert res.returncode == 0, res.stderr
    assert "non-fighter ships" in res.stdout
    chunks = [json.loads(line) for line in (tool / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {c["src"] for c in chunks} == {"lrr", "faq", "cards", "codex", "te", "pdf-lrr", "pdf-rulebook", "pdf-ltp"}
    assert [c["id"] for c in chunks] == list(range(len(chunks)))


def test_search_without_arguments_is_a_usage_error(tool: Path) -> None:
    res = _search(tool)
    assert res.returncode == 2
    assert "Traceback" not in res.stderr


def test_card_sources_contain_only_official_entries() -> None:
    official = runpy.run_path(str(TOOL / "build_index.py"))["OFFICIAL"]
    files = sorted((TOOL / "sources" / "cards_json").glob("*.json"))
    assert files
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else list(data.values())
        assert {d["source"] for d in items} <= official, f.name
