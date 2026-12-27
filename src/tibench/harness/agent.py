"""Variant B LLMAgent with Turn Budget (auxiliary inspect/diplomacy calls), closed options, and retry loop."""

from __future__ import annotations

from typing import Any

from tibench.bots.base import safe_fallback_action
from tibench.engine.legal_domain import compute_legal_domain
from tibench.engine.models import (
    ActionCommand,
    AuthoritativeState,
    EventEnvelope,
    PassTurnAction,
    PendingDecision,
    ProposeTransactionAction,
    RespondTransactionAction,
    SendMessageAction,
    StepResult,
    ValidationErrorDetail,
    VoteAgendaAction,
)
from tibench.engine.replay import MatchLogger
from tibench.engine.state_machine import GameEngine
from tibench.harness.adapters import HarnessInfraError, LLMAdapter, classify_adapter_exception
from tibench.harness.metrics import PlayerHarnessMetrics
from tibench.harness.options import build_closed_options, validate_scaffolding
from tibench.harness.pricing import compute_cost_usd
from tibench.harness.prompt_builder import (
    DEFAULT_CONTEXT_PROFILE,
    ThreeBlockPromptBuilder,
    validate_context_profile,
)
from tibench.harness.tools import SCRATCHPAD_TOOL_NAME, parse_tool_call
from tibench.rules.types import FactionId


def _safe_step(engine: GameEngine, player: FactionId, action: Any) -> StepResult:
    """engine.step that never raises: an engine exception becomes a retryable validation error.

    The engine mutates state in place, so state and RNG are restored to their pre-step snapshot on failure.
    """
    snapshot = engine.state.model_copy(deep=True)
    rng_state = engine._rng.getstate()
    try:
        return engine.step(player, action)
    except Exception as exc:
        engine.state = snapshot
        engine._rng.setstate(rng_state)
        engine._pending_events.clear()
        return StepResult(
            ok=False,
            error=ValidationErrorDetail(
                error="ENGINE_EXCEPTION",
                detail=f"The engine could not apply this action ({type(exc).__name__}: {str(exc)[:160]}).",
                hint="Choose a different legal action.",
            ),
        )


# Closed-option decisions with no open custom alternative where a single legal option is strictly forced.
_FORCED_CLOSED_DECISIONS: frozenset[str] = frozenset(
    {
        "select_strategy_card",
        "play_reactive",
        "discard_action_cards",
        "resolve_secondary",
        "score_objective",
        "combat_retreat",
        "combat_assign_hits",
    }
)


def _forced_single_action(
    state: AuthoritativeState,
    decision: PendingDecision,
    closed_opts: list[Any] | None,
) -> ActionCommand | None:
    """Return the unique legal terminal action if `decision` is strictly forced (0 meaningful choices), else None."""
    k = decision.kind
    if k in _FORCED_CLOSED_DECISIONS and closed_opts is not None and len(closed_opts) == 1:
        # Warfare secondary allows custom produce_units in addition to closed options; never auto-skip it.
        if k == "resolve_secondary" and decision.context.get("card_id") == "warfare":
            return None
        return closed_opts[0].action
    if k == "vote_agenda" and int(decision.context.get("available_influence", 0)) <= 0:
        return VoteAgendaAction(outcome=None)
    if k == "action_turn":
        dom = compute_legal_domain(state, decision)
        if (
            dom.get("can_pass")
            and not dom.get("unexhausted_strategy_cards")
            and not dom.get("activatable_systems")
            and not dom.get("component_actions")
        ):
            return PassTurnAction()
    return None


class LLMAgent:
    """Autonomous Variant B LLM player with Turn Budget, 3-block Prompt Caching, and telemetry.

    Error accounting (one definition, see docs/SPEC.md §2 invariante 2 and `tibench.harness.metrics`):
    * model failures (illegal call, truncated output, refusal) are bounded by `max_retries` model attempts per
      decision, then the safe fallback plays; only illegal calls count against rule_compliance;
    * infrastructure failures (network, 5xx, rate limit after the adapter's own backoff) use a SEPARATE
      per-decision counter bounded by `max_infra_retries`, then `HarnessInfraError` is raised (no move is made).
    """

    def __init__(
        self,
        faction: FactionId,
        adapter: LLMAdapter,
        initial_state: AuthoritativeState,
        max_retries: int = 3,
        max_aux_calls_per_turn: int = 4,
        name: str | None = None,
        *,
        raise_on_infra_error: bool = True,
        max_infra_retries: int = 3,
        scaffolding: str = "neutral",
        context_profile: str = DEFAULT_CONTEXT_PROFILE,
        auto_resolve_forced: bool = True,
    ) -> None:
        """`raise_on_infra_error=False` restores the legacy behaviour (infra failure -> safe fallback move).

        `scaffolding`: "neutral" (default; canonical option order, no advice tags/hints) or "assisted"
        (legacy curated best-first options with strategy hints). Recorded in the match header.
        `context_profile`: "compact" (default) or "extended" (all round summaries, full visible diplomacy,
        per-faction deal/combat ledger, and private per-seat scratchpad). Recorded in the match header.
        """
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1 (model attempts per decision), got {max_retries}")
        if max_infra_retries < 1:
            raise ValueError(f"max_infra_retries must be >= 1, got {max_infra_retries}")
        self.faction = faction
        self.adapter = adapter
        self.max_retries = max_retries
        self.max_infra_retries = max_infra_retries
        self.max_aux_calls_per_turn = max_aux_calls_per_turn
        self.raise_on_infra_error = raise_on_infra_error
        self.auto_resolve_forced = auto_resolve_forced
        self.scaffolding = validate_scaffolding(scaffolding)
        self.context_profile = validate_context_profile(context_profile)
        self.name = name or f"{adapter.provider}:{adapter.model_id}"
        self.prompt_builder = ThreeBlockPromptBuilder(
            faction,
            initial_state,
            max_aux_calls_per_turn=max_aux_calls_per_turn,
            scaffolding=self.scaffolding,
            context_profile=self.context_profile,
        )
        # Aux results (inspect/lookup/message) persist for the whole diplomacy window (= the runner's aux budget
        # scope) so they survive sub-decisions (action_turn -> move_ships) and resume after propose_transaction.
        self._aux_window_id: str | None = None
        self._aux_results: list[dict[str, Any]] = []
        # (window_id, decision_kind) of a decision suspended by propose_transaction; its resume is not a new decision
        self._resume_key: tuple[str, str] | None = None
        self.metrics = PlayerHarnessMetrics(
            faction=faction,
            provider=adapter.provider,
            model_id=adapter.model_id,
            scaffolding=self.scaffolding,
            context_profile=self.context_profile,
        )

    def header_config(self) -> dict[str, Any]:
        """Per-seat harness settings recorded in the match header (scaffolding, context_profile, retries, generation)."""
        gen = getattr(self.adapter, "generation_settings", None)
        cfg: dict[str, Any] = {
            "agent": self.name,
            "provider": self.adapter.provider,
            "model_id": self.adapter.model_id,
            "scaffolding": self.scaffolding,
            "context_profile": self.context_profile,
            "max_retries": self.max_retries,
            "max_infra_retries": self.max_infra_retries,
            "max_aux_calls_per_turn": self.max_aux_calls_per_turn,
            "auto_resolve_forced": self.auto_resolve_forced,
            "generation": gen.to_dict() if hasattr(gen, "to_dict") else None,
        }
        if self.adapter.provider == "ollama":
            cfg["ollama"] = {
                "think": getattr(self.adapter, "think", None),
                "num_ctx": getattr(self.adapter, "num_ctx", None),
            }
        return cfg

    def observe_events(self, events: list[EventEnvelope], state_after: AuthoritativeState) -> None:
        self.prompt_builder.observe_events(events, state_after)

    async def act(
        self,
        engine: GameEngine,
        decision: PendingDecision,
        logger: MatchLogger | None = None,
        *,
        aux_budget_remaining: int | None = None,
    ) -> tuple[StepResult, int]:
        """Resolve `decision`, allowing up to `aux_budget_remaining` auxiliary calls before a terminal action.

        Returns `(StepResult, new_aux_budget_remaining)`. Note that `propose_transaction` returns immediately
        so the runner can dispatch `respond_transaction` to the target player and then resume this turn!
        """
        window_id = engine.state.diplomacy_window_id
        if self._resume_key == (window_id, decision.kind):
            self._resume_key = None  # resuming after propose_transaction: same decision, do not re-count
        else:
            if self._resume_key is not None and self._resume_key[0] != window_id:
                self._resume_key = None
            self.metrics.total_decisions += 1
        if self._aux_window_id != window_id:
            self._aux_window_id = window_id
            self._aux_results = []
        budget = self.max_aux_calls_per_turn if aux_budget_remaining is None else aux_budget_remaining
        aux_results = self._aux_results
        emitted_events: list[EventEnvelope] = []
        retry_errors: list[ValidationErrorDetail] = []
        model_failures = 0  # consecutive failed MODEL attempts (illegal / truncated / refused) -> fallback
        infra_failures = 0  # infrastructure failures in this decision (separate counter) -> HarnessInfraError

        pending_tx_id = (
            engine.state.pending_transaction.transaction_id
            if engine.state.pending_transaction is not None
            else None
        )

        # Deterministic zero-token short-circuit for strictly forced 1-choice decisions (SPEC §4 / #15).
        if self.auto_resolve_forced:
            initial_closed = build_closed_options(engine.state, decision, scaffolding=self.scaffolding)
            forced_act = _forced_single_action(engine.state, decision, initial_closed)
            if forced_act is not None:
                step_res = _safe_step(engine, self.faction, forced_act)
                if step_res.ok:
                    self.metrics.auto_resolved_decisions += 1
                    emitted_events.extend(step_res.events)
                    act_dump = forced_act.model_dump(mode="json")
                    self._write_trace(
                        logger,
                        engine,
                        decision,
                        attempt=0,
                        provider=self.adapter.provider,
                        model_id=self.adapter.model_id,
                        err=None,
                        error_class=None,
                        compliance=None,
                        tool_name=act_dump.pop("action_type"),
                        tool_args=act_dump,
                        fallback_used=False,
                        auto_resolved=True,
                    )
                    return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

        aux_only_failures = True
        aux_rescued = False
        last_error_class: str | None = None
        while model_failures < self.max_retries:
            closed_opts = build_closed_options(engine.state, decision, scaffolding=self.scaffolding)
            blocks = self.prompt_builder.build_blocks(
                engine.state,
                decision,
                retry_errors=retry_errors if retry_errors else None,
                aux_results=aux_results if aux_results else None,
                aux_budget_remaining=budget,
            )
            attempt = model_failures + 1
            try:
                resp = await self.adapter.complete(blocks, state=engine.state, decision=decision, attempt=attempt)
            except Exception as exc:
                err_class = classify_adapter_exception(exc)
                code = "MODEL_OUTPUT_ERROR" if err_class == "model_error" else "API_ERROR"
                self.metrics.error_histogram[code] = self.metrics.error_histogram.get(code, 0) + 1
                api_err = ValidationErrorDetail(
                    error=code,
                    detail=f"Adapter error ({type(exc).__name__}): {str(exc)[:180]}",
                    hint="Emit exactly one well-formed tool call." if err_class == "model_error" else None,
                )
                if err_class == "model_error":
                    # The model answered with an unparsable call (e.g. Ollama "error parsing tool call"): an
                    # illegal attempt, shown to the model so it can fix it.
                    model_failures += 1
                    self.metrics.total_llm_calls += 1
                    self.metrics.illegal_attempts += 1
                else:
                    infra_failures += 1
                    self.metrics.api_errors += 1
                self._write_trace(
                    logger,
                    engine,
                    decision,
                    attempt=attempt,
                    provider=self.adapter.provider,
                    model_id=self.adapter.model_id,
                    err=api_err,
                    error_class=err_class,
                    compliance="illegal" if err_class == "model_error" else None,
                    api_error=err_class == "infra",
                )
                if err_class == "model_error":
                    retry_errors.append(api_err)
                    last_error_class = "model_error"
                    continue
                # Infra: the adapter already applied its own backoff; retry up to max_infra_retries, then raise
                # (never turn an infrastructure failure into a game move) unless the legacy flag is set.
                last_error_class = "infra"
                if infra_failures < self.max_infra_retries:
                    continue
                if self.raise_on_infra_error:
                    raise HarnessInfraError(
                        f"LLM infrastructure failure for {self.faction.value} on {decision.kind} "
                        f"({self.adapter.provider}:{self.adapter.model_id}) after {infra_failures} attempts: "
                        f"{type(exc).__name__}: {str(exc)[:200]}",
                        faction=self.faction.value,
                        decision_kind=decision.kind,
                        provider=self.adapter.provider,
                        model_id=self.adapter.model_id,
                        cause=exc,
                        events=emitted_events,
                    ) from exc
                break

            cost_usd = compute_cost_usd(resp.model_id, resp.usage, provider=resp.provider)
            if cost_usd is None:
                self.metrics.unpriced_calls += 1
            self.metrics.total_llm_calls += 1
            self.metrics.input_tokens += resp.usage.input_tokens
            self.metrics.cache_read_tokens += resp.usage.cache_read_tokens
            self.metrics.cache_write_tokens += resp.usage.cache_write_tokens
            self.metrics.output_tokens += resp.usage.output_tokens
            self.metrics.cost_usd += cost_usd or 0.0
            self.metrics.total_latency_ms += resp.latency_ms

            call_kind: str | None = None
            payload: Any = None
            err: ValidationErrorDetail | None
            err_class: str | None
            if getattr(resp, "refusal", False):
                # Provider-reported refusal: neither a rule violation nor infra; recorded and retried.
                err = ValidationErrorDetail(
                    error="MODEL_REFUSAL",
                    detail=f"Your reply was a refusal (stop reason: {resp.finish_reason}); no action was taken.",
                    hint="This is a board game move. Call exactly one allowed tool.",
                )
                err_class = "refusal"
            elif getattr(resp, "truncated", False):
                # Never execute anything from a truncated reply, even if a complete-looking call was parsed.
                err = ValidationErrorDetail(
                    error="OUTPUT_TRUNCATED",
                    detail="Your reply hit the output-token limit before a complete tool call; nothing was executed.",
                    hint="Reply with ONLY the tool call; keep any reasoning very short.",
                )
                err_class = "truncation"
            else:
                call_kind, payload, err = parse_tool_call(
                    resp.tool_name,
                    resp.tool_args,
                    decision.kind,
                    closed_options=closed_opts,
                    pending_transaction_id=pending_tx_id,
                    aux_budget_remaining=budget,
                    state=engine.state,
                    decision=decision,
                    allow_notes=(self.context_profile == "extended"),
                )
                err_class = "model_error" if err is not None else None
            if resp.tool_name not in (
                "propose_transaction",
                "send_message",
                "inspect_system",
                "lookup_rule",
                SCRATCHPAD_TOOL_NAME,
            ):
                aux_only_failures = False

            if err is None and call_kind == "inspect":
                assert isinstance(payload, dict)
                info = engine.inspect_system(self.faction, payload["system_id"])
                if "error" in info:
                    err = ValidationErrorDetail(error=info["error"], detail=info["detail"])
                    err_class = "model_error"
                else:
                    budget -= 1
                    self.metrics.aux_calls_used += 1
                    self.metrics.inspect_calls += 1
                    aux_results.append({"tool": "inspect_system", "result": info})
                    # Read-only query: not a game action, so not a rule_compliance sample.
                    self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, None)
                    model_failures = 0
                    retry_errors = []
                    continue

            elif err is None and call_kind == "lookup_rule":
                from tibench.rules.rulebook import lookup_rule

                assert isinstance(payload, dict)
                q_text = str(payload["query"])
                q_norm = q_text.strip().lower()
                prior_same = any(
                    r.get("tool") == "lookup_rule" and str((r.get("result") or {}).get("query", "")).strip().lower() == q_norm
                    for r in aux_results
                )
                if prior_same:
                    info = {
                        "query": q_text,
                        "note": "Already looked up this turn (see earlier aux_tool_results_this_turn). Now call a terminal action.",
                    }
                else:
                    info = lookup_rule(q_text)
                budget -= 1
                self.metrics.aux_calls_used += 1
                aux_results.append({"tool": "lookup_rule", "result": info})
                self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, None)
                model_failures = 0
                retry_errors = []
                continue

            elif err is None and call_kind == "update_notes":
                assert isinstance(payload, dict)
                saved = self.prompt_builder.set_private_notes(str(payload["notes"]))
                budget -= 1
                self.metrics.aux_calls_used += 1
                self.metrics.notes_updates += 1
                aux_results.append({"tool": SCRATCHPAD_TOOL_NAME, "status": "saved", "chars": len(saved)})
                self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, None)
                model_failures = 0
                retry_errors = []
                continue

            elif err is None and call_kind in ("aux_action", "terminal"):
                assert payload is not None
                step_result = _safe_step(engine, self.faction, payload)
                if not step_result.ok:
                    err = step_result.error
                    err_class = "model_error"
                else:
                    emitted_events.extend(step_result.events)
                    self.metrics.legal_actions += 1
                    if isinstance(payload, SendMessageAction):
                        budget -= 1
                        self.metrics.aux_calls_used += 1
                        self.metrics.messages_sent += 1
                        self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, "legal")
                        aux_results.append({"tool": "send_message", "status": "sent", "channel": payload.channel})
                        model_failures = 0
                        retry_errors = []
                        # Continue same turn so player can follow up with a terminal action!
                        continue

                    if isinstance(payload, ProposeTransactionAction):
                        budget -= 1
                        self.metrics.aux_calls_used += 1
                        self.metrics.transactions_proposed += 1
                        aux_results.append(
                            {"tool": "propose_transaction", "status": "proposed", "to": payload.target_player.value}
                        )
                        self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, "legal")
                        self._resume_key = (engine.state.diplomacy_window_id, decision.kind)
                        return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

                    if isinstance(payload, RespondTransactionAction):
                        if payload.counter_offer:
                            self.metrics.counter_offers_made += 1
                        elif payload.accept:
                            self.metrics.transactions_accepted += 1

                    self._log_trace(logger, engine, decision, blocks, resp, cost_usd, attempt, None, "legal")
                    return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

            # Error path -> log trace, count the failed model attempt, penalise compliance (illegal only) & retry
            assert err is not None
            model_failures += 1
            if err_class == "truncation":
                self.metrics.truncated_outputs += 1
            elif err_class == "refusal":
                self.metrics.refusals += 1
            else:
                err_class = "model_error"
                self.metrics.illegal_attempts += 1
            last_error_class = err_class
            self.metrics.error_histogram[err.error] = self.metrics.error_histogram.get(err.error, 0) + 1
            retry_errors.append(err)
            self._log_trace(
                logger,
                engine,
                decision,
                blocks,
                resp,
                cost_usd,
                attempt,
                err,
                "illegal" if err_class == "model_error" else None,
                error_class=err_class,
            )

            # Never let repeated auxiliary trade/chat failures nuke an entire action_turn round via PassTurn!
            if (
                model_failures >= self.max_retries
                and decision.kind == "action_turn"
                and budget > 0
                and aux_only_failures
                and not aux_rescued
            ):
                aux_rescued = True
                budget = 0
                model_failures = self.max_retries - 1
                retry_errors = [
                    ValidationErrorDetail(
                        error="AUXILIARY_DISABLED",
                        detail="Trading/chat disabled for this turn after repeated errors. Now play a terminal action.",
                        hint="Call activate_system, play_strategy_card, play_component, or pass_turn.",
                    )
                ]

        # Exhausted all retries -> safe fallback
        self.metrics.fallbacks_used += 1
        fb_action = safe_fallback_action(engine.state, decision)
        fb_res = engine.step(self.faction, fb_action)
        if not fb_res.ok:
            raise RuntimeError(f"Safe fallback failed for {self.faction.value} on {decision.kind}: {fb_res.error}")
        emitted_events.extend(fb_res.events)
        fb_dump = fb_action.model_dump(mode="json")
        self._write_trace(
            logger,
            engine,
            decision,
            attempt=self.max_retries + 1,
            provider=self.adapter.provider,
            model_id=self.adapter.model_id,
            err=None,
            error_class=last_error_class,
            compliance=None,
            tool_name=fb_dump.pop("action_type"),
            tool_args=fb_dump,
            fallback_used=True,
        )
        return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

    def _write_trace(
        self,
        logger: MatchLogger | None,
        engine: GameEngine,
        decision: PendingDecision,
        *,
        attempt: int,
        provider: str,
        model_id: str,
        err: ValidationErrorDetail | None,
        error_class: str | None,
        compliance: str | None,
        api_error: bool = False,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        fallback_used: bool = False,
        auto_resolved: bool = False,
    ) -> None:
        """Trace for a call WITHOUT a model response (adapter exception, safe fallback, or forced auto-resolve)."""
        if logger is None:
            return
        logger.write_llm_trace(
            {
                "decision_id": decision.decision_id,
                "decision_kind": decision.kind,
                "player_id": self.faction.value,
                "round": engine.state.round,
                "phase": engine.state.phase.value,
                "provider": provider,
                "model_id": model_id,
                "attempt": attempt,
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "latency_ms": 0.0,
                "tool_name": tool_name,
                "tool_args": tool_args or {},
                "validation_error": err.model_dump(mode="json") if err else None,
                "api_error": api_error,
                "error_class": error_class,
                "compliance": compliance,
                "finish_reason": None,
                "fallback_used": fallback_used,
                "auto_resolved": auto_resolved,
            }
        )

    def _log_trace(
        self,
        logger: MatchLogger | None,
        engine: GameEngine,
        decision: PendingDecision,
        blocks: Any,
        resp: Any,
        cost_usd: float | None,
        attempt: int,
        err: ValidationErrorDetail | None,
        compliance: str | None,
        *,
        error_class: str | None = None,
    ) -> None:
        """Trace for a model response. `compliance`: "legal" | "illegal" | None (not a rule_compliance sample)."""
        if logger is None:
            return
        logger.write_llm_trace(
            {
                "decision_id": decision.decision_id,
                "decision_kind": decision.kind,
                "player_id": self.faction.value,
                "round": engine.state.round,
                "phase": engine.state.phase.value,
                "provider": resp.provider,
                "model_id": resp.model_id,
                "attempt": attempt,
                "static_prefix_hash": blocks.static_prefix_hash(),
                "cacheable_prefix_hash": blocks.cacheable_prefix_hash(),
                "input_tokens": resp.usage.input_tokens,
                "cache_read_tokens": resp.usage.cache_read_tokens,
                "cache_write_tokens": resp.usage.cache_write_tokens,
                "output_tokens": resp.usage.output_tokens,
                "cost_usd": cost_usd,
                "latency_ms": round(resp.latency_ms, 2),
                "tool_name": resp.tool_name,
                "tool_args": resp.tool_args,
                "validation_error": err.model_dump(mode="json") if err else None,
                "error_class": error_class if err is not None else None,
                "compliance": compliance,
                "finish_reason": getattr(resp, "finish_reason", None),
                "refusal": bool(getattr(resp, "refusal", False)),
                "fallback_used": False,
            }
        )
