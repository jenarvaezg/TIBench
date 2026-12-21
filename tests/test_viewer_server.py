"""The `tibench view` HTTP server must only expose viewer/ and logs/, never .env or .git."""

from __future__ import annotations

import http.server
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tibench.cli import _make_viewer_handler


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
    (tmp_path / "logs" / "escape").symlink_to(tmp_path / ".env")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_viewer_handler(tmp_path))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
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
def test_viewer_server_blocks_non_viewer_paths(server: str, path: str) -> None:
    assert _status(server + path) == 404


@pytest.mark.parametrize("path", ["/viewer/index.html", "/logs/m.jsonl", "/api/logs"])
def test_viewer_server_serves_viewer_and_logs(server: str, path: str) -> None:
    assert _status(server + path) == 200
