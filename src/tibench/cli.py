"""Command-line interface for TI4-Bench (simulate, verify-replay, analyze, view)."""

from __future__ import annotations

import argparse
import asyncio
import glob
import http.server
import importlib
import inspect
import json
import logging
import os
import re
import sys
import webbrowser
from pathlib import Path
from urllib.parse import quote, unquote

from tibench.bots import AgentProtocol, HeuristicBot, RandomBot, run_match
from tibench.engine import GameEngine, MatchLogger, ReplayVerificationError
from tibench.engine.replay import LegacySchemaError, verify_log
from tibench.eval import (
    MIN_DEAL_RELIABILITY_SAMPLE,
    PromiseJudgeBackend,
    aggregate_match_analyses,
    analyze_match,
    analyze_match_diplomacy,
    evaluate_deal_reliability,
    find_participant_judge_conflicts,
    format_multi_match_markdown,
    judge_model_identity,
)
from tibench.eval.judge import make_ollama_judge
from tibench.harness import (
    CONTEXT_PROFILES,
    DEFAULT_CONTEXT_PROFILE,
    LLMAgent,
    create_adapter,
    run_harness_match,
)
from tibench.harness.adapters import REASONING_EFFORTS, GenerationSettings, HarnessInfraError
from tibench.harness.options import SCAFFOLDING_MODES
from tibench.mcp.server import McpStdioServer
from tibench.mcp.session import McpMatchConfig, McpMatchSession, validate_mcp_config
from tibench.rules.rulesets import DEFAULT_RULESET, implemented_ruleset_names
from tibench.rules.types import FactionId
from tibench.tournament import TournamentConfig, TournamentRunner
from tibench.tournament.runner import validate_judge

_DOTENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _parse_dotenv_line(raw: str) -> tuple[str, str] | None:
    """Parse one .env line: ``[export ]KEY=VALUE``, optional quotes, ``# comments`` (full-line or inline)."""
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith(("export ", "export\t")):
        line = line[len("export"):].lstrip()
    if "=" not in line:
        return None
    key, val = line.split("=", 1)
    key = key.strip()
    if not _DOTENV_KEY_RE.fullmatch(key):
        return None
    val = val.strip()
    if val[:1] in ("'", '"'):
        quote_char = val[0]
        end = val.find(quote_char, 1)
        # Quoted: '#' inside is literal; anything after the closing quote (e.g. a comment) is ignored.
        val = val[1:end] if end != -1 else val[1:]
    else:
        m = re.search(r"\s#", val)  # inline comment needs whitespace before '#' (keeps "abc#def")
        if m:
            val = val[: m.start()].rstrip()
    return key, val


def _load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a local .env file into os.environ (without overriding existing vars)."""
    env_path = path or (Path.cwd() / ".env")
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_dotenv_line(raw)
        if parsed is None:
            continue
        key, val = parsed
        if val and key not in os.environ:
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
        elif mode == "split":
            # First half of the seats HeuristicBot, second half RandomBot (used for viewer/demos/demo_6p_*).
            if idx < len(factions) // 2:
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
        ruleset=args.ruleset,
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
                "ruleset": engine.state.ruleset,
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


class _BenchmarkConfigError(ValueError):
    """Invalid `benchmark` configuration (reported as a clean error message, exit code 2)."""


def _parse_generation_kv(text: str, where: str) -> GenerationSettings:
    """`max_output_tokens=2000,temperature=0.3,reasoning_effort=low,thinking_budget=1024` -> GenerationSettings."""
    fields: dict[str, object] = {}
    for part in [p for p in text.split(",") if p.strip()]:
        if "=" not in part:
            raise _BenchmarkConfigError(f"{where}: expected key=value, got '{part}'")
        k, v = (x.strip() for x in part.split("=", 1))
        k = k.replace("-", "_")
        try:
            if k == "max_output_tokens" or k == "thinking_budget":
                fields[k] = int(v)
            elif k == "temperature":
                fields[k] = float(v)
            elif k == "reasoning_effort":
                fields[k] = v
            else:
                raise _BenchmarkConfigError(
                    f"{where}: unknown generation setting '{k}' "
                    "(expected max_output_tokens, temperature, reasoning_effort, thinking_budget)"
                )
        except ValueError as exc:
            if isinstance(exc, _BenchmarkConfigError):
                raise
            raise _BenchmarkConfigError(f"{where}: invalid value for {k}: '{v}'") from None
    try:
        return GenerationSettings(**fields)  # type: ignore[arg-type]
    except ValueError as exc:
        raise _BenchmarkConfigError(f"{where}: {exc}") from None


def _parse_seat_spec(
    spec: str,
    faction: FactionId,
    engine: GameEngine,
    seed: int,
    max_retries: int,
    *,
    max_aux_calls: int = 4,
    scaffolding: str = "neutral",
    context_profile: str = DEFAULT_CONTEXT_PROFILE,
    generation: GenerationSettings | None = None,
) -> LLMAgent | AgentProtocol:
    s = spec.strip()
    if s == "heuristic":
        return HeuristicBot(seed=seed, name="HeuristicBot")
    if s == "random":
        return RandomBot(seed=seed, name="RandomBot")
    try:
        adapter = create_adapter(s, seed=seed, generation=generation)
    except ImportError as exc:
        raise _BenchmarkConfigError(
            f"seat {faction.value} ('{s}') needs an optional provider SDK that is not installed ({exc}). "
            "Install it with `uv sync --extra llm`."
        ) from None
    except ValueError as exc:
        raise _BenchmarkConfigError(f"seat {faction.value} ('{s}'): {exc}") from None
    return LLMAgent(
        faction=faction,
        adapter=adapter,
        initial_state=engine.state,
        max_retries=max_retries,
        max_aux_calls_per_turn=max_aux_calls,
        scaffolding=scaffolding,
        context_profile=context_profile,
    )


def _build_benchmark_participants(
    args: argparse.Namespace, engine: GameEngine
) -> dict[FactionId, LLMAgent | AgentProtocol]:
    """Validate --seat / --seat-gen / generation flags and build every seat (raises _BenchmarkConfigError)."""
    seated = {f.value: f for f in engine.state.players}
    valid_factions = sorted(f.value for f in FactionId)

    def _faction_key(raw: str, flag: str, item: str) -> str:
        key = raw.strip().lower()
        if key not in valid_factions:
            raise _BenchmarkConfigError(f"{flag} '{item}': unknown faction '{raw.strip()}' (valid: {valid_factions})")
        if key not in seated:
            raise _BenchmarkConfigError(
                f"{flag} '{item}': faction '{key}' is not seated in this {engine.state.num_players}-player match "
                f"(seated: {sorted(seated)})"
            )
        return key

    seat_overrides: dict[str, str] = {}
    for item in args.seat or []:
        if "=" not in item:
            raise _BenchmarkConfigError(f"--seat must be '<faction>=<provider:model|heuristic|random|first-option>', got '{item}'")
        k, v = item.split("=", 1)
        key = _faction_key(k, "--seat", item)
        if not v.strip():
            raise _BenchmarkConfigError(f"--seat '{item}': empty agent spec")
        if key in seat_overrides:
            raise _BenchmarkConfigError(f"--seat given twice for faction '{key}'")
        seat_overrides[key] = v.strip()

    base_gen = GenerationSettings()
    try:
        base_gen = GenerationSettings(
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            thinking_budget=args.thinking_budget,
        )
    except ValueError as exc:
        raise _BenchmarkConfigError(str(exc)) from None
    seat_gen: dict[str, GenerationSettings] = {}
    for item in args.seat_gen or []:
        if "=" not in item:
            raise _BenchmarkConfigError(f"--seat-gen must be '<faction>=key=value[,key=value]', got '{item}'")
        k, v = item.split("=", 1)
        key = _faction_key(k, "--seat-gen", item)
        seat_gen[key] = _parse_generation_kv(v, f"--seat-gen '{item}'")

    participants: dict[FactionId, LLMAgent | AgentProtocol] = {}
    for idx, fid in enumerate(engine.state.players):
        spec = seat_overrides.get(fid.value, args.default)
        participants[fid] = _parse_seat_spec(
            spec,
            fid,
            engine,
            args.seed * 37 + idx,
            args.max_retries,
            max_aux_calls=getattr(args, "max_aux_calls", 4),
            scaffolding=args.scaffolding,
            context_profile=args.context_profile,
            generation=base_gen.merged(seat_gen.get(fid.value)),
        )
    return participants


def cmd_benchmark(args: argparse.Namespace) -> int:
    match_id = args.match_id or f"bench_s{args.seed}_{args.players}p"
    engine = GameEngine.create(
        match_id=match_id,
        seed=args.seed,
        num_players=args.players,
        max_rounds=args.max_rounds,
        ruleset=args.ruleset,
    )
    try:
        participants = _build_benchmark_participants(args, engine)
    except _BenchmarkConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_path = Path(args.out) if args.out else Path("logs") / f"{match_id}.jsonl"

    try:
        with MatchLogger(out_path) as logger:
            report = asyncio.run(run_harness_match(engine, participants, logger=logger))
    except HarnessInfraError as exc:
        print(f"ERROR: match aborted by an LLM infrastructure failure (no move was played): {exc}", file=sys.stderr)
        return 1

    payload = report.to_dict()
    payload["log_path"] = str(out_path)
    print(json.dumps(payload, indent=2))
    return 0


def cmd_verify_replay(args: argparse.Namespace) -> int:
    """Exit codes: 0 verified, 1 verification failure / malformed or incomplete log, 2 unreadable path,
    3 legacy-schema log (not verifiable with this engine; pass --allow-legacy to accept it)."""
    try:
        report = verify_log(
            args.log,
            verify_hashes=True,
            allow_partial=args.allow_partial,
            allow_legacy=args.allow_legacy,
            resimulate=args.resimulate,
        )
    except FileNotFoundError:
        print(f"ERROR: log file not found: {args.log}", file=sys.stderr)
        return 2
    except IsADirectoryError:
        print(f"ERROR: expected a .jsonl file, got a directory: {args.log}", file=sys.stderr)
        return 2
    except LegacySchemaError as exc:
        print(f"LEGACY: {args.log}: {exc}", file=sys.stderr)
        return 3
    except ReplayVerificationError as exc:
        print(f"FAIL: {args.log}: {exc}", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:  # unreadable file
        print(f"ERROR: could not replay {args.log}: {exc}", file=sys.stderr)
        return 1
    state = report.state
    winner = state.winner.value if state.winner else None
    if report.legacy:
        if report.legacy_mismatch:
            print(
                f"LEGACY (schema {report.schema_version}, accepted by --allow-legacy): {args.log} is not verifiable "
                f"with this engine: {report.legacy_mismatch}. Viewable only."
            )
        else:
            print(
                f"LEGACY OK (schema {report.schema_version}, accepted by --allow-legacy): replayed {report.events} "
                f"events from {args.log}; state hashes match (no hash chain / action log to check). "
                f"Winner={winner}, round={state.round}."
            )
        return 0
    extras = [f"hash chain OK over {report.events} envelopes", f"{report.actions} logged actions"]
    if report.resimulated:
        extras.append("resimulated from engine_config: identical event stream")
    if not report.complete:
        extras.append("PARTIAL log (no GAME_ENDED; --allow-partial)")
    for warning in report.warnings:
        print(f"WARNING: {args.log}: {warning}", file=sys.stderr)
    print(
        f"OK: Replayed {report.events} events from {args.log} with 100% matching SHA-256 state hashes "
        f"({'; '.join(extras)}). Winner={winner}, round={state.round}."
    )
    return 0


def _load_judge(spec: str | None) -> PromiseJudgeBackend | None:
    """`heuristic` (default, None), `ollama:<model>`, or `package.module:factory` returning a PromiseJudgeBackend."""
    if spec is None or spec.strip().lower() in ("", "heuristic"):
        return None
    stripped = spec.strip()
    if stripped.lower().startswith("ollama:"):
        model_id = stripped.split(":", 1)[1].strip()
        if not model_id:
            raise ValueError("--judge 'ollama:<model>' requires a non-empty model name")
        judge = make_ollama_judge(model_id=model_id)
        validate_judge(judge)
        return judge
    if ":" not in stripped:
        raise ValueError(f"--judge must be 'heuristic', 'ollama:<model>', or 'package.module:factory', got '{spec}'")
    mod_name, attr = stripped.split(":", 1)
    try:
        obj = getattr(importlib.import_module(mod_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"--judge '{spec}': cannot import {attr!r} from {mod_name!r} ({exc})") from None
    if inspect.isclass(obj) or (callable(obj) and not hasattr(obj, "judge")):
        # A judge class (instantiated with no arguments) or a factory function returning a judge instance
        try:
            judge = obj()
        except TypeError as exc:
            raise ValueError(f"--judge '{spec}': could not call {attr!r} with no arguments ({exc})") from None
    else:
        judge = obj  # an already-built judge instance
    try:
        validate_judge(judge)
    except ValueError as exc:
        raise ValueError(f"--judge '{spec}' did not produce a PromiseJudgeBackend: {exc}") from None
    return judge


def _resolve_analyze_paths(raw_args: list[str]) -> list[Path]:
    """Expand file paths, directories, and glob patterns into an ordered, deduplicated list of log paths."""
    resolved: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            resolved.append(p)

    for raw in raw_args:
        if glob.has_magic(raw):
            matches = [Path(m) for m in sorted(glob.glob(raw)) if Path(m).is_file()]
            if not matches:
                raise FileNotFoundError(f"no files matched pattern: {raw}")
            # If a glob spans a tournament directory containing errors.jsonl, prefer actual match logs when any exist.
            match_logs = [m for m in matches if _is_match_log(m)]
            for m in (match_logs or matches):
                _add(m)
            continue
        p = Path(raw)
        if p.is_dir():
            match_logs = [f for f in sorted(p.glob("*.jsonl")) if f.is_file() and _is_match_log(f)]
            if not match_logs:
                raise FileNotFoundError(f"no match .jsonl logs found in directory: {raw}")
            for f in match_logs:
                _add(f)
        elif p.is_file():
            _add(p)
        else:
            raise FileNotFoundError(f"log file not found: {raw}")
    return resolved


def cmd_analyze(args: argparse.Namespace) -> int:
    """Analyze one or more match .jsonl logs (VP sources, rejections by code/decision, match summary)."""
    try:
        paths = _resolve_analyze_paths(args.logs)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    reports = []
    for p in paths:
        try:
            reports.append(analyze_match(p))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            print(f"ERROR: could not analyze {p}: {exc}", file=sys.stderr)
            return 1

    if len(reports) == 1:
        if args.json:
            print(json.dumps(reports[0].to_dict(), indent=2))
        else:
            print(reports[0].to_markdown(), end="")
    else:
        if args.json:
            print(
                json.dumps(
                    {"matches": [r.to_dict() for r in reports], "aggregate": aggregate_match_analyses(reports)},
                    indent=2,
                )
            )
        else:
            print(format_multi_match_markdown(reports, include_per_match=args.per_match), end="")
    return 0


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
        participants: list[str] = []
        try:
            with Path(args.log).open("r", encoding="utf-8") as fh:
                hdr = json.loads(fh.readline() or "{}")
            if isinstance(hdr, dict) and isinstance(hdr.get("agent_labels"), dict):
                participants = [str(v) for v in hdr["agent_labels"].values() if v]
        except (OSError, ValueError):
            pass
        conflicts = find_participant_judge_conflicts(judge, participants)
        if conflicts:
            j_id = judge_model_identity(judge) or getattr(judge, "name", "judge")
            print(
                f"WARNING: Deal Reliability judge model '{j_id}' participated in this match ({conflicts}); "
                f"prefer a non-participating judge or '--judge heuristic'.",
                file=sys.stderr,
            )
        jrep = asyncio.run(evaluate_deal_reliability(args.log, judge))
        payload["judge_deal_reliability"] = {
            "method": "promise judge (tibench.eval.judge) - same metric as the tournament leaderboard 'Deal Rel.'",
            "judge_name": jrep.judge_name,
            "judge_model_id": judge_model_identity(judge),
            "judge_participated": bool(conflicts),
            "judge_conflicts": conflicts,
            "min_sample": MIN_DEAL_RELIABILITY_SAMPLE,
            "verdict_summary": jrep.verdict_summary(),
            # n/a (None) below min_sample audited promises; n = audited (kept + broken) promises
            "per_player": {
                k: (round(v, 4) if (v := jrep.reported_reliability(k)) is not None else None)
                for k in jrep.per_player_reliability
            },
            "per_player_n": dict(jrep.per_player_n),
            "verdicts": [v.to_dict() for v in jrep.verdicts],
        }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_tournament(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    seeds = args.seeds
    models = list(args.model)
    if args.aa_sanity:
        if len(set(models)) != 1:
            print("ERROR: --aa-sanity takes exactly one --model (the policy to copy)", file=sys.stderr)
            return 2
        models = [f"{models[0]}#{i}" for i in range(1, args.players + 1)]
    try:
        judge = _load_judge(args.judge)  # validated before any match is played
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    cfg = TournamentConfig(
        models=models,
        seeds=seeds,
        num_players=args.players,
        max_rounds=args.max_rounds,
        ruleset=args.ruleset,
        duplicate_bridge=not args.no_rotate,
        max_retries=args.max_retries,
        max_aux_calls_per_turn=getattr(args, "max_aux_calls", 4),
        scaffolding=args.scaffolding,
        context_profile=args.context_profile,
        generation=GenerationSettings(
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            thinking_budget=args.thinking_budget,
        ),
        concurrency=max(1, args.concurrency),
        resume=not args.no_resume,
        max_budget_usd=args.max_budget_usd,
        match_cost_estimate_usd=args.match_cost_estimate_usd,
        judge_cost_estimate_usd=args.judge_cost_estimate_usd,
        judge=judge,
        aa_sanity=args.aa_sanity,
        allow_participant_judge=args.allow_participant_judge,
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
    if report.rated_matches == 0:
        print(
            "ERROR: no rated match (every match failed, was skipped/aborted by the budget, or had a single "
            "distinct model); no ranking produced.",
            file=sys.stderr,
        )
        return 1
    if report.aa_sanity is not None and not report.aa_sanity.get("passed"):
        print("WARNING: A/A sanity check FAILED: identical policies were separated.", file=sys.stderr)
    return 0


def _positive_int(text: str) -> int:
    try:
        val = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got '{text}'") from None
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
    return val


def _non_negative_int(text: str) -> int:
    try:
        val = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got '{text}'") from None
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _port(text: str) -> int:
    try:
        val = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a TCP port number, got '{text}'") from None
    if not 0 <= val <= 65535:
        raise argparse.ArgumentTypeError(f"port must be in 0..65535, got {val}")
    return val


def _seed_list(text: str) -> list[int]:
    """Comma-separated seeds; repeated seeds are dropped with a warning (they would double-count matches)."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            seeds.append(int(part))
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"seeds must be comma-separated integers (e.g. 42,7,101); '{part}' is not an integer"
            ) from None
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    unique = list(dict.fromkeys(seeds))
    if len(unique) != len(seeds):
        print(f"WARNING: duplicate seeds ignored; using {','.join(map(str, unique))}", file=sys.stderr)
    return unique


_VIEWER_SERVED_DIRS = frozenset({"viewer", "logs"})
_HEADER_SNIFF_BYTES = 4 * 1024 * 1024


def _is_match_log(fp: Path) -> bool:
    """True if the file's first line is a `match_header` record (excludes errors.jsonl etc.)."""
    try:
        with fp.open("rb") as fh:
            first = fh.readline(_HEADER_SNIFF_BYTES)
    except OSError:
        return False
    try:
        rec = json.loads(first)
    except ValueError:
        # Header longer than the sniff window: fall back to a substring check.
        return b'"record_type":"match_header"' in first or b'"record_type": "match_header"' in first
    return isinstance(rec, dict) and rec.get("record_type") == "match_header"


def _list_match_logs(root: Path) -> list[dict[str, object]]:
    """Match logs under root/logs, newest first. Broken symlinks / unreadable / non-match files are skipped."""
    logs_dir = root / "logs"
    if not logs_dir.is_dir():
        return []
    logs_real = logs_dir.resolve()
    entries: list[tuple[float, dict[str, object]]] = []
    for fp in logs_dir.rglob("*.jsonl"):
        try:
            rel_parts = fp.relative_to(logs_dir).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            if not fp.resolve().is_relative_to(logs_real):
                continue  # symlink escaping logs/: the file server would 404 it anyway
            st = fp.stat()
        except (OSError, ValueError):
            continue  # dangling symlink, permission error, ...
        if not _is_match_log(fp):
            continue
        entries.append(
            (
                st.st_mtime,
                {
                    "name": fp.relative_to(logs_dir).as_posix(),
                    "url": "/" + quote(fp.relative_to(root).as_posix(), safe="/"),
                    "size": st.st_size,
                },
            )
        )
    entries.sort(key=lambda e: e[0], reverse=True)
    return [item for _, item in entries]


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
            decoded = unquote(url_path)
            if "\x00" in decoded or "\\" in decoded:
                return False
            parts = [p for p in decoded.split("/") if p]
            if not parts or parts[0] not in _VIEWER_SERVED_DIRS:
                return False
            if any(p.startswith(".") for p in parts):
                return False
            # Reject symlinks/.. that resolve outside the allowed directory.
            try:
                resolved = Path(self.translate_path(url_path)).resolve()
                return resolved.is_relative_to((root / parts[0]).resolve())
            except (OSError, ValueError, RuntimeError):  # NUL bytes, symlink loops, ...
                return False

        def send_head(self):  # type: ignore[override]
            try:
                return super().send_head()
            except (OSError, ValueError):
                self.send_error(404)
                return None

        def do_HEAD(self) -> None:
            if not self._is_allowed_path(self.path.split("?", 1)[0].split("#", 1)[0]):
                self.send_error(404)
                return
            super().do_HEAD()

        def do_GET(self) -> None:
            url_path = self.path.split("?", 1)[0].split("#", 1)[0]
            if url_path in ("", "/"):
                self.send_response(302)
                self.send_header("Location", "/viewer/index.html")
                self.end_headers()
                return
            if url_path != "/api/logs" and not self._is_allowed_path(url_path):
                self.send_error(404)
                return
            if url_path == "/api/logs":
                body = json.dumps(_list_match_logs(root)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

    return ViewerHTTPHandler


def _viewer_root() -> Path:
    """Project root containing viewer/ and logs/ (only exists in a source checkout)."""
    return Path(__file__).resolve().parents[2]


def _view_query_for_log(log: str | None, root: Path) -> str:
    """`?log=/logs/...` for a log the server can serve, else "" (with a warning on stderr)."""
    if not log:
        return ""
    log_path = Path(log).resolve()
    if not log_path.is_file():
        print(f"WARNING: --log {log} does not exist; opening the viewer without it.", file=sys.stderr)
        return ""
    logs_dir = (root / "logs").resolve()
    if not log_path.is_relative_to(logs_dir):
        print(
            f"WARNING: --log {log} is outside {logs_dir}; the viewer server only serves logs/. "
            "Copy it there or load it with the viewer's file picker.",
            file=sys.stderr,
        )
        return ""
    return "?log=" + quote(f"/{log_path.relative_to(root.resolve()).as_posix()}", safe="/")


def cmd_view(args: argparse.Namespace) -> int:
    root = _viewer_root()
    viewer_dir = root / "viewer"
    if not (viewer_dir / "index.html").is_file():
        print(
            f"ERROR: viewer bundle not found at {viewer_dir}. `tibench view` needs a source checkout "
            "(git clone + `uv sync`); the viewer is not shipped in the wheel. "
            "Alternatively serve viewer/ with any static HTTP server.",
            file=sys.stderr,
        )
        return 2

    query = _view_query_for_log(args.log, root)

    # Serve project root so both /viewer/index.html, /viewer/wasm/*.wasm and /logs/*.jsonl are accessible
    handler = _make_viewer_handler(root)
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        print(
            f"ERROR: cannot listen on 127.0.0.1:{args.port} ({exc.strerror or exc}). "
            "Is another viewer running? Pick another port with --port.",
            file=sys.stderr,
        )
        return 2

    port = server.server_address[1]  # the real port (`--port 0` = any free port)
    url = f"http://127.0.0.1:{port}/viewer/index.html{query}"
    print(f"TI4-Bench Replay Viewer running at: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped viewer server.")
    finally:
        server.server_close()
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    """Serve TI4-Bench as an MCP (Model Context Protocol) JSON-RPC 2.0 stdio server (open-class)."""
    # Keep stdout 100% clean for JSON-RPC frames; any diagnostic logging goes to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    opp_overrides: dict[str, str] = {}
    for item in args.opponent or []:
        if "=" not in item:
            print(
                f"ERROR: --opponent must be '<faction>=<spec>', got '{item}'",
                file=sys.stderr,
            )
            return 2
        k, v = item.split("=", 1)
        key = k.strip().lower()
        if key in opp_overrides:
            print(f"ERROR: --opponent given twice for faction '{key}'", file=sys.stderr)
            return 2
        opp_overrides[key] = v.strip()

    mcp_seats: dict[str, str] = {}
    seat_specs = args.seat or []
    for idx, raw_seat in enumerate(seat_specs):
        if "=" in raw_seat:
            k, label = raw_seat.split("=", 1)
            key = k.strip().lower()
            lbl = label.strip()
        else:
            key = raw_seat.strip().lower()
            lbl = args.agent_label if len(seat_specs) == 1 else f"{args.agent_label}-{idx + 1}"
        if key in mcp_seats:
            print(f"ERROR: --seat given twice for faction '{key}'", file=sys.stderr)
            return 2
        mcp_seats[key] = lbl

    cfg = McpMatchConfig(
        players=args.players,
        seed=args.seed,
        seat=next(iter(mcp_seats)) if len(mcp_seats) == 1 else "sol",
        mcp_seats=mcp_seats,
        default_opponent=args.opponents,
        opponent_overrides=opp_overrides,
        max_rounds=args.max_rounds,
        ruleset=args.ruleset,
        scaffolding=args.scaffolding,
        max_aux_calls_per_turn=args.max_aux_calls,
        max_retries_opponents=args.max_retries,
        agent_label=args.agent_label,
        match_id=args.match_id,
        out_path=args.out,
        out_dir=args.out_dir,
    )
    if not args.resume:
        try:
            validate_mcp_config(cfg)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    session = McpMatchSession(default_config=cfg)
    server = McpStdioServer(session, auto_start=args.auto_start, resume_log=args.resume)
    try:
        if args.transport == "http":
            asyncio.run(server.run_http(host=args.host, port=args.port))
        else:
            asyncio.run(server.run_stdio())
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        print(f"ERROR: cannot listen on {args.host}:{args.port} ({exc.strerror or exc})", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(prog="tibench", description="TI4-Bench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Run a deterministic TI4-Lite match and log to .jsonl")
    p_sim.add_argument("--players", type=int, choices=(4, 6), default=6)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument(
        "--bots",
        choices=("heuristic", "random", "mixed", "split"),
        default="heuristic",
        help="mixed: alternate Heuristic/Random by seat; split: first half Heuristic, second half Random",
    )
    p_sim.add_argument("--max-rounds", type=_positive_int, default=9)
    p_sim.add_argument(
        "--ruleset",
        choices=implemented_ruleset_names(),
        default=DEFAULT_RULESET,
        help="Closed ruleset preset (default: lite-1)",
    )
    p_sim.add_argument("--match-id", type=str, default=None)
    p_sim.add_argument("--out", type=str, default=None)
    p_sim.set_defaults(func=cmd_simulate)

    p_bench = sub.add_parser("benchmark", help="Run a match via AgentHarness (OpenAI, Anthropic, Google, Mock, or Bots)")
    p_bench.add_argument("--players", type=int, choices=(4, 6), default=6)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--default", type=str, default="mock:heuristic", help="Default agent spec (e.g. mock:heuristic, heuristic, first-option, openai:gpt-4.1-mini, anthropic:claude-haiku-4-5, google:gemini-2.5-flash)")
    p_bench.add_argument("--seat", action="append", default=[], help="Override seat, e.g. --seat sol=openai:gpt-4.1-mini (faction must be seated)")
    p_bench.add_argument("--max-rounds", type=_positive_int, default=9)
    p_bench.add_argument(
        "--ruleset",
        choices=implemented_ruleset_names(),
        default=DEFAULT_RULESET,
        help="Closed ruleset preset (default: lite-1)",
    )
    p_bench.add_argument("--max-retries", type=_positive_int, default=3, help="Model attempts per decision before the safe fallback (>= 1)")
    p_bench.add_argument(
        "--max-aux-calls",
        type=_non_negative_int,
        default=4,
        help="Auxiliary calls allowed per diplomacy window (inspect_system, lookup_rule, send_message, propose_transaction, update_notes; default 4)",
    )
    p_bench.add_argument(
        "--scaffolding",
        choices=SCAFFOLDING_MODES,
        default="neutral",
        help="neutral (default): canonical option order, no advice tags/hints; assisted: legacy best-first options + hints",
    )
    p_bench.add_argument(
        "--context-profile",
        choices=CONTEXT_PROFILES,
        default=DEFAULT_CONTEXT_PROFILE,
        help="compact (default): last 3 rounds + 12 messages; extended: all round summaries, full visible diplomacy, per-faction deal/combat ledger, and private scratchpad",
    )
    p_bench.add_argument("--max-output-tokens", type=_positive_int, default=None, help="Max output tokens for every LLM seat (default 4096 for API providers)")
    p_bench.add_argument("--temperature", type=float, default=None, help="Sampling temperature for every LLM seat (default: provider default)")
    p_bench.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None, help="Reasoning effort (OpenAI/OpenRouter reasoning models; Anthropic low|medium|high; Gemini 3.x thinking_level / 2.5 mapped budget)")
    p_bench.add_argument("--thinking-budget", type=_non_negative_int, default=None, help="Thinking budget tokens (Gemini; older Anthropic models only - current Claude models reject it)")
    p_bench.add_argument(
        "--seat-gen",
        action="append",
        default=[],
        help="Per-seat generation override, e.g. --seat-gen sol=max_output_tokens=8000,temperature=0.3",
    )
    p_bench.add_argument("--match-id", type=str, default=None)
    p_bench.add_argument("--out", type=str, default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_ver = sub.add_parser(
        "verify-replay",
        help="Replay a .jsonl log and verify seq continuity, every state_hash, the hash chain and GAME_ENDED",
    )
    p_ver.add_argument("log", type=str, help="Path to .jsonl match log")
    p_ver.add_argument(
        "--allow-partial", action="store_true", help="Accept a log without the terminal GAME_ENDED (still running / truncated)"
    )
    p_ver.add_argument(
        "--allow-legacy",
        action="store_true",
        help="Accept legacy schema 1.0 logs: best-effort state-hash replay, exit 0 even if the current engine diverges",
    )
    p_ver.add_argument(
        "--resimulate",
        action="store_true",
        help="Also rebuild the engine from the header and re-run the logged actions; events must be identical",
    )
    p_ver.set_defaults(func=cmd_verify_replay)

    p_analyze = sub.add_parser(
        "analyze",
        help="Analyze .jsonl match log(s): rejections by error code/decision (format vs rules), VP sources, and match summary",
    )
    p_analyze.add_argument(
        "logs",
        nargs="+",
        type=str,
        help="Path(s) to .jsonl match log(s), directory, or glob pattern",
    )
    p_analyze.add_argument("--json", action="store_true", help="Output structured JSON instead of Markdown")
    p_analyze.add_argument(
        "--per-match",
        action="store_true",
        help="When analyzing multiple logs, also append each individual match's full Markdown report",
    )
    p_analyze.set_defaults(func=cmd_analyze)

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
    p_tourn.add_argument("--seeds", type=_seed_list, default=[42], help="Comma-separated seeds, e.g. 42,7,101")
    p_tourn.add_argument(
        "--model",
        action="append",
        required=True,
        help="Repeatable model spec (e.g. --model mock:heuristic --model mock:random --model heuristic --model random)",
    )
    p_tourn.add_argument("--max-rounds", type=_positive_int, default=9)
    p_tourn.add_argument(
        "--ruleset",
        choices=implemented_ruleset_names(),
        default=DEFAULT_RULESET,
        help="Closed ruleset preset (default: lite-1; never mixed in Plackett-Luce ratings)",
    )
    p_tourn.add_argument("--max-retries", type=_positive_int, default=3, help="Model attempts per decision (>= 1)")
    p_tourn.add_argument(
        "--max-aux-calls",
        type=_non_negative_int,
        default=4,
        help="Auxiliary calls allowed per diplomacy window for all LLM seats (default 4; lower to cut API call count)",
    )
    p_tourn.add_argument(
        "--scaffolding",
        choices=SCAFFOLDING_MODES,
        default="neutral",
        help="neutral (default): canonical options, no hints; assisted: legacy best-first options + hints",
    )
    p_tourn.add_argument(
        "--context-profile",
        choices=CONTEXT_PROFILES,
        default=DEFAULT_CONTEXT_PROFILE,
        help="compact (default) or extended (shared across all seats in the tournament; checked on resume)",
    )
    p_tourn.add_argument("--max-output-tokens", type=_positive_int, default=None, help="Override max output tokens for all LLM seats")
    p_tourn.add_argument("--temperature", type=float, default=None, help="Override sampling temperature for all LLM seats")
    p_tourn.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None, help="Override reasoning effort (minimal|low|medium|high) for reasoning models (OpenAI, Anthropic, Gemini)")
    p_tourn.add_argument("--thinking-budget", type=_non_negative_int, default=None, help="Override thinking token budget for reasoning models")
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
    p_tourn.add_argument("--concurrency", type=_positive_int, default=1, help="Matches run in parallel")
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
        help="Deal Reliability judge: 'heuristic' (free, default), 'ollama:<model>', or 'package.module:factory'",
    )
    p_tourn.add_argument(
        "--allow-participant-judge",
        action="store_true",
        help="Allow an LLM Deal Reliability judge whose model also participates in the tournament (warn instead of error)",
    )
    p_tourn.add_argument(
        "--judge-cost-estimate-usd",
        type=float,
        default=None,
        help="LLM-judge spend reserved per match against --max-budget-usd (default: max seen so far)",
    )
    p_tourn.add_argument(
        "--aa-sanity",
        action="store_true",
        help="A/A sanity run: seat --players labelled copies of the single --model and report the rating spread",
    )
    p_tourn.add_argument("--no-resume", action="store_true", help="Re-run every match even if a verified log exists")
    p_tourn.add_argument("--verbose", action="store_true", help="Print per-match progress and INFO logs")
    p_tourn.add_argument("--out-dir", type=str, default="logs/tournament")
    p_tourn.set_defaults(func=cmd_tournament)

    p_view = sub.add_parser("view", help="Launch the interactive hex replay viewer")
    p_view.add_argument("--port", type=_port, default=8765)
    p_view.add_argument("--log", type=str, default=None, help="Optional .jsonl log to autoload")
    p_view.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    p_view.set_defaults(func=cmd_view)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run a stdio MCP (Model Context Protocol) server so Claude Code / Antigravity can play (open-class)",
    )
    p_mcp.add_argument("--players", type=int, choices=(4, 6), default=4)
    p_mcp.add_argument("--seed", type=int, default=42)
    p_mcp.add_argument(
        "--seat",
        action="append",
        default=[],
        help="External MCP seat(s): '<faction>' or '<faction>=<agent_label>' (repeatable for multi-seat HTTP; default: sol)",
    )
    p_mcp.add_argument(
        "--opponents",
        "--default",
        dest="opponents",
        type=str,
        default="heuristic",
        help="Default opponent spec (heuristic, random, first-option, mock:heuristic, ollama:<model>, ...)",
    )
    p_mcp.add_argument(
        "--opponent",
        action="append",
        default=[],
        help="Override one opponent seat, e.g. --opponent hacan=random",
    )
    p_mcp.add_argument("--max-rounds", type=_positive_int, default=9)
    p_mcp.add_argument(
        "--ruleset",
        choices=implemented_ruleset_names(),
        default=DEFAULT_RULESET,
        help="Closed ruleset preset (default: lite-1)",
    )
    p_mcp.add_argument("--max-retries", type=_positive_int, default=3, help="Model retry budget for LLM opponents")
    p_mcp.add_argument(
        "--scaffolding",
        choices=SCAFFOLDING_MODES,
        default="neutral",
        help="neutral (default) or assisted",
    )
    p_mcp.add_argument(
        "--max-aux-calls",
        type=_non_negative_int,
        default=None,
        help="Optional per-turn aux budget for the MCP seat (omit for unbounded read-only inspect/lookup)",
    )
    p_mcp.add_argument(
        "--agent-label",
        type=str,
        default="mcp:external",
        help="Label logged for the MCP seat (e.g. mcp:claude-code, mcp:antigravity)",
    )
    p_mcp.add_argument("--match-id", type=str, default=None)
    p_mcp.add_argument("--out", type=str, default=None, help="Explicit output .jsonl log path")
    p_mcp.add_argument("--out-dir", type=str, default="logs", help="Output directory when --out is omitted")
    p_mcp.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume an incomplete schema 2.0 .jsonl MCP match log deterministically (appends in place)",
    )
    p_mcp.add_argument(
        "--auto-start",
        action="store_true",
        help="Start the match immediately on server boot (otherwise client calls start_match)",
    )
    p_mcp.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport: stdio (default) or local Streamable HTTP (POST /mcp)",
    )
    p_mcp.add_argument("--host", type=str, default="127.0.0.1", help="Bind host for --transport http")
    p_mcp.add_argument("--port", type=_port, default=8766, help="Bind port for --transport http")
    p_mcp.set_defaults(func=cmd_mcp)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
