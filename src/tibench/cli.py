"""Command-line interface for TI4-Bench (simulate, verify-replay, view)."""

from __future__ import annotations

import argparse
import asyncio
import http.server
import importlib
import json
import logging
import os
import sys
import webbrowser
from pathlib import Path

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger, replay_match
from tibench.eval import PromiseJudgeBackend, analyze_match_diplomacy, evaluate_deal_reliability
from tibench.harness import LLMAgent, create_adapter, run_harness_match
from tibench.rules.types import FactionId
from tibench.tournament import TournamentConfig, TournamentRunner


def _load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a local .env file into os.environ (without overriding existing vars)."""
    env_path = path or (Path.cwd() / ".env")
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


def _build_agents(
    factions: list[FactionId],
    mode: str,
    seed: int,
) -> dict[FactionId, AgentProtocol]:
    agents: dict[FactionId, AgentProtocol] = {}
    for idx, fid in enumerate(factions):
        sub_seed = seed * 31 + idx
        if mode == "random":
            agents[fid] = RandomBot(seed=sub_seed, name=f"RandomBot-{idx}")
        elif mode == "heuristic":
            agents[fid] = HeuristicBot(seed=sub_seed, name=f"HeuristicBot-{idx}")
        elif mode == "mixed":
            if idx % 2 == 0:
                agents[fid] = HeuristicBot(seed=sub_seed, name="HeuristicBot")
            else:
                agents[fid] = RandomBot(seed=sub_seed, name="RandomBot")
        else:
            raise ValueError(f"Unknown bot mode: {mode}")
    return agents


def cmd_simulate(args: argparse.Namespace) -> int:
    match_id = args.match_id or f"match_s{args.seed}_{args.players}p"
    engine = GameEngine.create(
        match_id=match_id,
        seed=args.seed,
        num_players=args.players,
        max_rounds=args.max_rounds,
    )
    agents = _build_agents(list(engine.state.players.keys()), args.bots, args.seed)
    out_path = Path(args.out) if args.out else Path("logs") / f"{match_id}.jsonl"

    with MatchLogger(out_path) as logger:
        summary = run_match(engine, agents, logger=logger)

    print(
        json.dumps(
            {
                "match_id": summary.match_id,
                "seed": summary.seed,
                "players": summary.num_players,
                "rounds_played": summary.rounds_played,
                "total_decisions": summary.total_decisions,
                "total_events": summary.total_events,
                "illegal_attempts": summary.illegal_attempts,
                "fallbacks_used": summary.fallbacks_used,
                "winner": summary.winner.value,
                "vps": {f.value: v for f, v in summary.vps.items()},
                "log_path": str(out_path),
            },
            indent=2,
        )
    )
    return 0


def _parse_seat_spec(
    spec: str,
    faction: FactionId,
    engine: GameEngine,
    seed: int,
    max_retries: int,
) -> LLMAgent | AgentProtocol:
    s = spec.strip()
    if s == "heuristic":
        return HeuristicBot(seed=seed, name="HeuristicBot")
    if s == "random":
        return RandomBot(seed=seed, name="RandomBot")
    adapter = create_adapter(s, seed=seed)
    return LLMAgent(faction=faction, adapter=adapter, initial_state=engine.state, max_retries=max_retries)


def cmd_benchmark(args: argparse.Namespace) -> int:
    match_id = args.match_id or f"bench_s{args.seed}_{args.players}p"
    engine = GameEngine.create(
        match_id=match_id,
        seed=args.seed,
        num_players=args.players,
        max_rounds=args.max_rounds,
    )
    seat_overrides: dict[str, str] = {}
    for item in args.seat or []:
        if "=" not in item:
            raise ValueError(f"--seat must be '<faction>=<provider:model|heuristic|random>', got '{item}'")
        k, v = item.split("=", 1)
        seat_overrides[k.strip().lower()] = v.strip()

    participants: dict[FactionId, LLMAgent | AgentProtocol] = {}
    for idx, fid in enumerate(engine.state.players):
        spec = seat_overrides.get(fid.value, args.default)
        participants[fid] = _parse_seat_spec(spec, fid, engine, args.seed * 37 + idx, args.max_retries)

    out_path = Path(args.out) if args.out else Path("logs") / f"{match_id}.jsonl"

    with MatchLogger(out_path) as logger:
        report = asyncio.run(run_harness_match(engine, participants, logger=logger))

    payload = report.to_dict()
    payload["log_path"] = str(out_path)
    print(json.dumps(payload, indent=2))
    return 0


def cmd_verify_replay(args: argparse.Namespace) -> int:
    state, count = replay_match(args.log, verify_hashes=True)
    print(
        f"OK: Replayed {count} events from {args.log} with 100% matching SHA-256 state hashes. "
        f"Winner={state.winner.value if state.winner else None}, round={state.round}."
    )
    return 0


def _load_judge(spec: str | None) -> PromiseJudgeBackend | None:
    """`heuristic` (default, None) or `package.module:factory` returning a PromiseJudgeBackend."""
    if spec is None or spec.strip().lower() in ("", "heuristic"):
        return None
    if ":" not in spec:
        raise ValueError(f"--judge must be 'heuristic' or 'package.module:factory', got '{spec}'")
    mod_name, attr = spec.split(":", 1)
    obj = getattr(importlib.import_module(mod_name), attr)
    judge = obj() if callable(obj) and not hasattr(obj, "judge") else obj
    if not hasattr(judge, "judge") or not hasattr(judge, "name"):
        raise ValueError(f"--judge '{spec}' did not produce a PromiseJudgeBackend (needs .name and async .judge())")
    return judge


def cmd_eval_diplomacy(args: argparse.Namespace) -> int:
    report = analyze_match_diplomacy(args.log)
    payload = report.to_dict()
    # Two different Deal Reliability metrics exist; label them so they are never confused.
    payload["deal_reliability_method"] = (
        "regex_promise_audit (tibench.eval.diplomacy_metrics): per_player[*].deal_reliability below. "
        "NOT the metric used by the tournament leaderboard (see judge_deal_reliability / --judge)."
    )
    if args.judge is not None:
        judge = _load_judge(args.judge)
        jrep = asyncio.run(evaluate_deal_reliability(args.log, judge))
        payload["judge_deal_reliability"] = {
            "method": "promise judge (tibench.eval.judge) - same metric as the tournament leaderboard 'Deal Rel.'",
            "judge_name": jrep.judge_name,
            "per_player": {k: (round(v, 4) if v is not None else None) for k, v in jrep.per_player_reliability.items()},
            "verdicts": [v.to_dict() for v in jrep.verdicts],
        }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_tournament(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cfg = TournamentConfig(
        models=list(args.model),
        seeds=seeds,
        num_players=args.players,
        max_rounds=args.max_rounds,
        duplicate_bridge=not args.no_rotate,
        max_retries=args.max_retries,
        concurrency=max(1, args.concurrency),
        resume=not args.no_resume,
        max_budget_usd=args.max_budget_usd,
        match_cost_estimate_usd=args.match_cost_estimate_usd,
        judge=_load_judge(args.judge),
        mirror_seating=not args.no_mirror,
        verbose=args.verbose,
        out_dir=Path(args.out_dir),
    )
    runner = TournamentRunner(cfg)
    try:
        report = asyncio.run(runner.run())
    except ValueError as exc:  # invalid schedule / unverifiable budget configuration
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(report.to_markdown())
    print(f"Saved JSON & Markdown reports to: {cfg.out_dir}")
    if report.failed_matches:
        print(
            f"WARNING: {report.failed_matches} match(es) failed; tracebacks in {cfg.out_dir / 'errors.jsonl'}",
            file=sys.stderr,
        )
        if report.matches_played == 0:
            print("ERROR: every attempted match failed.", file=sys.stderr)
            return 1
    return 0


_VIEWER_SERVED_DIRS = frozenset({"viewer", "logs"})


def _make_viewer_handler(root: Path) -> type[http.server.SimpleHTTPRequestHandler]:
    class ViewerHTTPHandler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".wasm": "application/wasm",
            ".bin": "application/octet-stream",
            ".stl": "model/stl",
            ".obj": "text/plain; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".jsonl": "application/x-ndjson; charset=utf-8",
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _is_allowed_path(self, url_path: str) -> bool:
            """Only expose the viewer bundle and match logs, never the project root (.env, .git)."""
            from urllib.parse import unquote

            parts = [p for p in unquote(url_path).split("/") if p]
            if not parts or parts[0] not in _VIEWER_SERVED_DIRS:
                return False
            if any(p.startswith(".") for p in parts):
                return False
            # Reject symlinks/.. that resolve outside the allowed directory.
            resolved = Path(self.translate_path(url_path)).resolve()
            return resolved.is_relative_to((root / parts[0]).resolve())

        def do_HEAD(self) -> None:
            if not self._is_allowed_path(self.path.split("?", 1)[0]):
                self.send_error(404)
                return
            super().do_HEAD()

        def do_GET(self) -> None:
            url_path = self.path.split("?", 1)[0]
            if url_path in ("", "/"):
                self.send_response(302)
                self.send_header("Location", "/viewer/index.html")
                self.end_headers()
                return
            if url_path != "/api/logs" and not self._is_allowed_path(url_path):
                self.send_error(404)
                return
            if url_path == "/api/logs":
                logs_dir = root / "logs"
                items: list[dict[str, object]] = []
                if logs_dir.is_dir():
                    files = sorted(
                        logs_dir.rglob("*.jsonl"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    for fp in files:
                        rel = fp.relative_to(root).as_posix()
                        items.append(
                            {
                                "name": fp.relative_to(logs_dir).as_posix(),
                                "url": f"/{rel}",
                                "size": fp.stat().st_size,
                            }
                        )
                body = json.dumps(items).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

    return ViewerHTTPHandler


def cmd_view(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parents[2]
    viewer_dir = root / "viewer"
    if not viewer_dir.exists():
        print(f"Error: viewer directory not found at {viewer_dir}", file=sys.stderr)
        return 1

    # Serve project root so both /viewer/index.html, /viewer/wasm/*.wasm and /logs/*.jsonl are accessible
    handler = _make_viewer_handler(root)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)

    query = ""
    if args.log:
        log_path = Path(args.log).resolve()
        try:
            rel = log_path.relative_to(root).as_posix()
            query = f"?log=/{rel}"
        except ValueError:
            query = ""

    url = f"http://127.0.0.1:{args.port}/viewer/index.html{query}"
    print(f"TI4-Bench Replay Viewer running at: {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped viewer server.")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(prog="tibench", description="TI4-Bench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Run a deterministic TI4-Lite match and log to .jsonl")
    p_sim.add_argument("--players", type=int, choices=(4, 6), default=6)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--bots", choices=("heuristic", "random", "mixed"), default="heuristic")
    p_sim.add_argument("--max-rounds", type=int, default=9)
    p_sim.add_argument("--match-id", type=str, default=None)
    p_sim.add_argument("--out", type=str, default=None)
    p_sim.set_defaults(func=cmd_simulate)

    p_bench = sub.add_parser("benchmark", help="Run a match via AgentHarness (OpenAI, Anthropic, Google, Mock, or Bots)")
    p_bench.add_argument("--players", type=int, choices=(4, 6), default=6)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--default", type=str, default="mock:heuristic", help="Default agent spec (e.g. mock:heuristic, heuristic, openai:gpt-4.1-mini, anthropic:claude-haiku-4-5, google:gemini-2.5-flash)")
    p_bench.add_argument("--seat", action="append", default=[], help="Override seat, e.g. --seat sol=openai:gpt-4.1-mini")
    p_bench.add_argument("--max-rounds", type=int, default=9)
    p_bench.add_argument("--max-retries", type=int, default=3)
    p_bench.add_argument("--match-id", type=str, default=None)
    p_bench.add_argument("--out", type=str, default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_ver = sub.add_parser("verify-replay", help="Replay a .jsonl log and verify every state_hash")
    p_ver.add_argument("log", type=str, help="Path to .jsonl match log")
    p_ver.set_defaults(func=cmd_verify_replay)

    p_diplo = sub.add_parser("eval-diplomacy", help="Compute Diplomacy Initiative & Deal Reliability from a .jsonl log")
    p_diplo.add_argument("log", type=str, help="Path to .jsonl match log")
    p_diplo.add_argument(
        "--judge",
        type=str,
        default=None,
        help="Also compute the leaderboard's judge-based Deal Reliability: 'heuristic' or 'package.module:factory'",
    )
    p_diplo.set_defaults(func=cmd_eval_diplomacy)

    p_tourn = sub.add_parser("tournament", help="Run a duplicate-bridge rotated tournament with Plackett-Luce ratings")
    p_tourn.add_argument("--players", type=int, choices=(4, 6), default=4)
    p_tourn.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds, e.g. 42,7,101")
    p_tourn.add_argument(
        "--model",
        action="append",
        required=True,
        help="Repeatable model spec (e.g. --model mock:heuristic --model mock:random --model heuristic --model random)",
    )
    p_tourn.add_argument("--max-rounds", type=int, default=9)
    p_tourn.add_argument("--max-retries", type=int, default=3)
    p_tourn.add_argument(
        "--no-rotate",
        action="store_true",
        help="Disable seat rotation: one fixed lineup per seed (requires #models to divide --players)",
    )
    p_tourn.add_argument(
        "--no-mirror",
        action="store_true",
        help="Skip the mirrored (reversed seating order) block; halves matches but neighbours never change",
    )
    p_tourn.add_argument("--concurrency", type=int, default=1, help="Matches run in parallel")
    p_tourn.add_argument("--max-budget-usd", type=float, default=None, help="Hard spend cap (models + LLM judge)")
    p_tourn.add_argument(
        "--match-cost-estimate-usd",
        type=float,
        default=None,
        help="Per-match cost reserved against --max-budget-usd before starting (default: pricing-table estimate)",
    )
    p_tourn.add_argument(
        "--judge",
        type=str,
        default="heuristic",
        help="Deal Reliability judge: 'heuristic' (free, default) or 'package.module:factory' returning a judge",
    )
    p_tourn.add_argument("--no-resume", action="store_true", help="Re-run every match even if a verified log exists")
    p_tourn.add_argument("--verbose", action="store_true", help="Print per-match progress and INFO logs")
    p_tourn.add_argument("--out-dir", type=str, default="logs/tournament")
    p_tourn.set_defaults(func=cmd_tournament)

    p_view = sub.add_parser("view", help="Launch the interactive hex replay viewer")
    p_view.add_argument("--port", type=int, default=8765)
    p_view.add_argument("--log", type=str, default=None, help="Optional .jsonl log to autoload")
    p_view.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    p_view.set_defaults(func=cmd_view)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
