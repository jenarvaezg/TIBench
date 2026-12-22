"""`tibench view` server (only exposes viewer/ and logs/, survives malformed requests) and CLI arg validation."""

from __future__ import annotations

import http.server
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tibench.cli import _list_match_logs, _make_viewer_handler, main


@pytest.fixture()
def server(tmp_path: Path):
    (tmp_path / "viewer").mkdir()
    (tmp_path / "viewer" / "index.html").write_text("<html></html>")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "m.jsonl").write_text("{}\n")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=secret")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]")
    (tmp_path / "pyproject.toml").write_text("[project]")
    has_symlinks = True
    try:
        (tmp_path / "logs" / "escape").symlink_to(tmp_path / ".env")
    except OSError:
        has_symlinks = False
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_viewer_handler(tmp_path))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", has_symlinks
    srv.shutdown()
    srv.server_close()


def _status(url: str) -> int:
    try:
        with urllib.request.urlopen(url) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


@pytest.mark.parametrize(
    "path",
    ["/.env", "/.git/config", "/pyproject.toml", "/logs/escape", "/viewer/../.env", "/%2e%2e/.env", "/logs/.hidden"],
)
def test_viewer_server_blocks_non_viewer_paths(server: tuple[str, bool], path: str) -> None:
    base_url, has_symlinks = server
    if path == "/logs/escape" and not has_symlinks:
        pytest.skip("OS does not permit unprivileged symlinks")
    assert _status(base_url + path) == 404


@pytest.mark.parametrize("path", ["/viewer/index.html", "/logs/m.jsonl", "/api/logs"])
def test_viewer_server_serves_viewer_and_logs(server: tuple[str, bool], path: str) -> None:
    base_url, _ = server
    assert _status(base_url + path) == 200


# --- robustness: malformed paths, broken files, non-match logs ---------------------------------

@pytest.mark.parametrize("path", ["/viewer/%00", "/logs/%00.jsonl", "/viewer/a%00b/index.html", "/viewer/..%5c..%5c.env"])
def test_viewer_server_malformed_paths_return_404(server: tuple[str, bool], path: str) -> None:
    base_url, _ = server
    assert _status(base_url + path) == 404


def _api_logs(server: str) -> list[dict]:
    with urllib.request.urlopen(server + "/api/logs") as resp:
        return json.loads(resp.read())


def test_api_logs_only_lists_match_logs_and_skips_broken_files(tmp_path: Path) -> None:
    (tmp_path / "viewer").mkdir()
    logs = tmp_path / "logs"
    (logs / "tournament").mkdir(parents=True)
    header = json.dumps({"record_type": "match_header", "match_id": "m"}, separators=(",", ":"))
    (logs / "tournament" / "match_1.jsonl").write_text(header + "\n")
    (logs / "errors.jsonl").write_text('{"error":"boom"}\n')
    (logs / "tournament" / "errors.jsonl").write_text('{"record_type":"error"}\n')
    (logs / "empty.jsonl").write_text("")
    try:
        (logs / "dangling.jsonl").symlink_to(tmp_path / "does_not_exist.jsonl")
        (logs / "outside.jsonl").symlink_to(tmp_path / "secret.jsonl")
    except OSError:
        pass
    (tmp_path / "secret.jsonl").write_text(header + "\n")

    items = _list_match_logs(tmp_path)
    assert [i["name"] for i in items] == ["tournament/match_1.jsonl"]
    assert items[0]["url"] == "/logs/tournament/match_1.jsonl"

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_viewer_handler(tmp_path))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert [i["name"] for i in _api_logs(f"http://127.0.0.1:{srv.server_address[1]}")] == ["tournament/match_1.jsonl"]
    finally:
        srv.shutdown()
        srv.server_close()


# --- CLI argument validation --------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["simulate", "--max-rounds", "0"],
        ["simulate", "--max-rounds", "-3"],
        ["benchmark", "--max-rounds", "0"],
        ["tournament", "--model", "heuristic", "--seeds", "4x"],
        ["tournament", "--model", "heuristic", "--seeds", ","],
        ["tournament", "--model", "heuristic", "--max-rounds", "0"],
        ["view", "--port", "99999"],
    ],
)
def test_cli_rejects_invalid_arguments(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "error:" in err


def test_verify_replay_missing_file_is_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["verify-replay", str(tmp_path / "nope.jsonl")])
    assert rc == 2
    assert "not found" in capsys.readouterr().err


def test_verify_replay_garbage_file_is_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"record_type":"event"}\n')
    rc = main(["verify-replay", str(bad)])
    assert rc == 1
    assert capsys.readouterr().err.strip()


def test_view_port_in_use_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        rc = main(["view", "--no-open", "--port", str(port)])
    assert rc == 2
    assert "cannot listen" in capsys.readouterr().err


def test_view_missing_viewer_bundle_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tibench.cli as cli

    monkeypatch.setattr(cli, "_viewer_root", lambda: tmp_path)
    assert main(["view", "--no-open", "--port", "0"]) == 2
    assert "source checkout" in capsys.readouterr().err


def test_view_log_outside_logs_dir_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tibench.cli import _view_query_for_log

    (tmp_path / "logs").mkdir()
    inside = tmp_path / "logs" / "a b.jsonl"
    inside.write_text("{}\n")
    outside = tmp_path / "x.jsonl"
    outside.write_text("{}\n")
    assert _view_query_for_log(str(inside), tmp_path) == "?log=/logs/a%20b.jsonl"
    assert capsys.readouterr().err == ""
    assert _view_query_for_log(str(outside), tmp_path) == ""
    assert "outside" in capsys.readouterr().err
    assert _view_query_for_log(str(tmp_path / "missing.jsonl"), tmp_path) == ""
    assert "does not exist" in capsys.readouterr().err


def test_objectives_and_laws_have_dedicated_right_tab() -> None:
    """Issue #2: Public objectives and active laws live in their own right-sidebar tab, not stacked under players."""
    viewer = Path(__file__).resolve().parents[1] / "viewer"
    html = (viewer / "index.html").read_text(encoding="utf-8")
    app_js = (viewer / "js" / "app.js").read_text(encoding="utf-8")

    assert 'data-tab="objectives"' in html
    assert 'id="tab-objectives"' in html
    # Removed from left sidebar under #players-list
    assert 'id="objectives-list"' not in html
    assert 'id="laws-list"' not in html
    assert "function renderObjectivesTab(" in app_js
    assert "renderObjectivesTab(st);" in app_js


def test_header_round_uses_played_rounds_helper() -> None:
    """Issue #3: Top header round counter uses store.formatRoundDisplay instead of raw state.max_rounds."""
    viewer = Path(__file__).resolve().parents[1] / "viewer"
    app_js = (viewer / "js" / "app.js").read_text(encoding="utf-8")
    state_js = (viewer / "js" / "state_engine.js").read_text(encoding="utf-8")

    assert "store.formatRoundDisplay(state.round, state.max_rounds)" in app_js
    assert "`${state.round} / ${state.max_rounds}`" not in app_js
    assert "formatRoundDisplay(" in state_js
    assert "getPlayedRounds()" in state_js
