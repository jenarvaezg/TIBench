"""Variant B LLMAgent with Turn Budget (auxiliary inspect/diplomacy calls), closed options, and retry loop."""

from __future__ import annotations

from typing import Any

from tibench.bots.base import safe_fallback_action
from tibench.engine.models import (
    AuthoritativeState,
    EventEnvelope,
    PendingDecision,
    ProposeTransactionAction,
    RespondTransactionAction,
    SendMessageAction,
    StepResult,
    ValidationErrorDetail,
)
from tibench.engine.replay import MatchLogger
from tibench.engine.state_machine import GameEngine
from tibench.harness.adapters import HarnessInfraError, LLMAdapter, classify_adapter_exception
from tibench.harness.metrics import PlayerHarnessMetrics
from tibench.harness.options import build_closed_options
from tibench.harness.pricing import compute_cost_usd
from tibench.harness.prompt_builder import ThreeBlockPromptBuilder
from tibench.harness.tools import parse_tool_call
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


class LLMAgent:
    """Autonomous Variant B LLM player with Turn Budget, 3-block Prompt Caching, and telemetry."""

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
    ) -> None:
        """`raise_on_infra_error=False` restores the legacy behaviour (infra failure -> safe fallback move)."""
        self.faction = faction
        self.adapter = adapter
        self.max_retries = max_retries
        self.max_aux_calls_per_turn = max_aux_calls_per_turn
        self.raise_on_infra_error = raise_on_infra_error
        self.name = name or f"{adapter.provider}:{adapter.model_id}"
        self.prompt_builder = ThreeBlockPromptBuilder(
            faction, initial_state, max_aux_calls_per_turn=max_aux_calls_per_turn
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
        )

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
            self._resume_key = None
            self.metrics.total_decisions += 1
        if self._aux_window_id != window_id:
            self._aux_window_id = window_id
            self._aux_results = []
        budget = self.max_aux_calls_per_turn if aux_budget_remaining is None else aux_budget_remaining
        aux_results = self._aux_results
        emitted_events: list[EventEnvelope] = []
        retry_errors: list[ValidationErrorDetail] = []
        consecutive_errors = 0

        pending_tx_id = (
            engine.state.pending_transaction.transaction_id
            if engine.state.pending_transaction is not None
            else None
        )

        # Loop handles auxiliary calls (budget) + up to max_retries per decision step
        aux_only_failures = True
        aux_rescued = False
        last_error_class: str | None = None
        while consecutive_errors < self.max_retries:
            closed_opts = build_closed_options(engine.state, decision)
            blocks = self.prompt_builder.build_blocks(
                engine.state,
                decision,
                retry_errors=retry_errors if retry_errors else None,
                aux_results=aux_results if aux_results else None,
                aux_budget_remaining=budget,
            )
            try:
                resp = await self.adapter.complete(
                    blocks,
                    state=engine.state,
                    decision=decision,
                    attempt=consecutive_errors + 1,
                )
            except Exception as exc:
                # Infrastructure failure is not a rule violation: counted in api_errors (not illegal_attempts or
                # total_llm_calls) and never shown to the model. Malformed-output exceptions are model errors.
                err_class = classify_adapter_exception(exc)
                consecutive_errors += 1
                code = "MODEL_OUTPUT_ERROR" if err_class == "model_error" else "API_ERROR"
                self.metrics.error_histogram[code] = self.metrics.error_histogram.get(code, 0) + 1
                if err_class == "model_error":
                    self.metrics.total_llm_calls += 1  # the model did answer (unparsably): keeps compliance <= 1
                    self.metrics.illegal_attempts += 1
                else:
                    self.metrics.api_errors += 1
                api_err = ValidationErrorDetail(
                    error=code,
                    detail=f"Adapter error ({type(exc).__name__}): {str(exc)[:180]}",
                    hint="Emit exactly one well-formed tool call." if err_class == "model_error" else None,
                )
                if logger is not None:
                    logger.write_llm_trace(
                        {
                            "decision_id": decision.decision_id,
                            "decision_kind": decision.kind,
                            "player_id": self.faction.value,
                            "round": engine.state.round,
                            "phase": engine.state.phase.value,
                            "provider": self.adapter.provider,
                            "model_id": self.adapter.model_id,
                            "attempt": consecutive_errors,
                            "input_tokens": 0,
                            "cache_read_tokens": 0,
                            "cache_write_tokens": 0,
                            "output_tokens": 0,
                            "cost_usd": 0.0,
                            "latency_ms": 0.0,
                            "tool_name": None,
                            "tool_args": {},
                            "validation_error": api_err.model_dump(mode="json"),
                            "api_error": err_class == "infra",
                            "error_class": err_class,
                            "finish_reason": None,
                            "fallback_used": False,
                        }
                    )
                if err_class == "model_error":
                    retry_errors.append(api_err)  # malformed model output: show it so the model can fix it
                    last_error_class = "model_error"
                    continue
                # Infra: the adapter already applied its own backoff; retry up to max_retries, then raise
                # (never turn an infrastructure failure into a game move) unless the legacy flag is set.
                last_error_class = "infra"
                if consecutive_errors < self.max_retries:
                    continue
                if self.raise_on_infra_error:
                    raise HarnessInfraError(
                        f"LLM infrastructure failure for {self.faction.value} on {decision.kind} "
                        f"({self.adapter.provider}:{self.adapter.model_id}) after {consecutive_errors} attempts: "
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

            call_kind, payload, parse_err = parse_tool_call(
                resp.tool_name,
                resp.tool_args,
                decision.kind,
                closed_options=closed_opts,
                pending_transaction_id=pending_tx_id,
                aux_budget_remaining=budget,
                state=engine.state,
                decision=decision,
            )
            if parse_err is not None and getattr(resp, "truncated", False):
                parse_err = ValidationErrorDetail(
                    error="OUTPUT_TRUNCATED",
                    detail=f"Your reply hit the output-token limit before a complete tool call ({parse_err.error}).",
                    hint="Reply with ONLY the tool call; keep any reasoning very short.",
                )
            if resp.tool_name not in ("propose_transaction", "send_message", "inspect_system", "lookup_rule"):
                aux_only_failures = False

            step_result: StepResult | None = None
            err: ValidationErrorDetail | None = parse_err

            if parse_err is None and call_kind == "inspect":
                assert isinstance(payload, dict)
                info = engine.inspect_system(self.faction, payload["system_id"])
                if "error" in info:
                    err = ValidationErrorDetail(error=info["error"], detail=info["detail"])
                else:
                    budget -= 1
                    self.metrics.aux_calls_used += 1
                    self.metrics.inspect_calls += 1
                    aux_results.append({"tool": "inspect_system", "result": info})
                    self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors + 1, None, False)
                    consecutive_errors = 0
                    retry_errors = []
                    continue

            elif parse_err is None and call_kind == "lookup_rule":
                from tibench.rules.rulebook import lookup_rule

                assert isinstance(payload, dict)
                info = lookup_rule(payload["query"])
                budget -= 1
                self.metrics.aux_calls_used += 1
                aux_results.append({"tool": "lookup_rule", "result": info})
                self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors + 1, None, False)
                consecutive_errors = 0
                retry_errors = []
                continue

            elif parse_err is None and call_kind in ("aux_action", "terminal"):
                assert payload is not None
                step_result = _safe_step(engine, self.faction, payload)  # type: ignore[arg-type]
                if not step_result.ok:
                    err = step_result.error
                else:
                    emitted_events.extend(step_result.events)
                    # Track diplomacy & transaction metrics
                    if isinstance(payload, SendMessageAction):
                        budget -= 1
                        self.metrics.aux_calls_used += 1
                        self.metrics.messages_sent += 1
                        self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors + 1, None, False)
                        aux_results.append({"tool": "send_message", "status": "sent", "channel": payload.channel})
                        consecutive_errors = 0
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
                        self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors + 1, None, False)
                        self._resume_key = (engine.state.diplomacy_window_id, decision.kind)
                        return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

                    if isinstance(payload, RespondTransactionAction):
                        if payload.counter_offer:
                            self.metrics.counter_offers_made += 1
                        elif payload.accept:
                            self.metrics.transactions_accepted += 1

                    self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors + 1, None, False)
                    return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

            # Error path -> log trace, increment compliance penalty (model errors only) & retry
            assert err is not None
            consecutive_errors += 1
            if err.error == "OUTPUT_TRUNCATED":
                last_error_class = "truncation"
                self.metrics.truncated_outputs += 1
            else:
                last_error_class = "model_error"
                self.metrics.illegal_attempts += 1
            self.metrics.error_histogram[err.error] = self.metrics.error_histogram.get(err.error, 0) + 1
            retry_errors.append(err)
            self._log_trace(logger, engine, decision, blocks, resp, cost_usd, consecutive_errors, err, False)

            # Never let repeated auxiliary trade/chat failures nuke an entire action_turn round via PassTurn!
            if (
                consecutive_errors >= self.max_retries
                and decision.kind == "action_turn"
                and budget > 0
                and aux_only_failures
                and not aux_rescued
            ):
                aux_rescued = True
                budget = 0
                consecutive_errors = self.max_retries - 1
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
        if logger is not None:
            fb_dump = fb_action.model_dump(mode="json")
            logger.write_llm_trace(
                {
                    "decision_id": decision.decision_id,
                    "decision_kind": decision.kind,
                    "player_id": self.faction.value,
                    "round": engine.state.round,
                    "phase": engine.state.phase.value,
                    "provider": self.adapter.provider,
                    "model_id": self.adapter.model_id,
                    "attempt": self.max_retries + 1,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "tool_name": fb_dump.pop("action_type"),
                    "tool_args": fb_dump,
                    "validation_error": None,
                    "error_class": last_error_class,
                    "finish_reason": None,
                    "fallback_used": True,
                }
            )
        return StepResult(ok=True, events=emitted_events, next_decision=engine.get_pending_decision()), budget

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
        fallback_used: bool,
    ) -> None:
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
                "error_class": (
                    None
                    if err is None
                    else ("truncation" if err.error == "OUTPUT_TRUNCATED" else "model_error")
                ),
                "finish_reason": getattr(resp, "finish_reason", None),
                "fallback_used": fallback_used,
            }
        )
