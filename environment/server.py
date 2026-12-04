"""
server.py
---------
OpenEnv-compliant HTTP server for the Coalition Market environment.

Gymnasium-style API::

    POST /reset          -> { session_id, observations, info }
    POST /step           -> { observations, rewards, done, info }
    POST /close          -> { closed: true }
    GET  /health         -> { status: "ok", ... }
    GET  /state/{sid}    -> full debug state dump

Each session is one independent episode; sessions run in parallel so training
rollouts do not have to serialise.

Changes from v1
---------------
* ``/reset`` honours ``seed`` and adds ``difficulty`` / ``want_completable``,
  which select a generated, solvability-verified instance.  v1 accepted a seed
  and discarded it, so every episode in every run was the same episode.
* Actions are applied in a **rotated order** each round.  v1 always resolved
  A, B, C, D, which handed A a structural first-mover advantage that nothing
  measured or corrected for.
* Rewards are computed *before* the round counter advances, from a potential
  snapshot taken before any action is applied, so the shaping term lines up
  with the step that earned it.
* Action parsing moved to :mod:`coalition_market.actions`, so the server, the
  training-time format reward and the prompt all read the same definition of
  the action language.  In v1 those were three separate definitions and they
  disagreed.  The parser tolerates the shapes an LLM actually emits -- code
  fences, an ``Action:`` prefix, trailing punctuation, smart quotes -- and
  every rejection is priced by the environment, not by a regex that cannot see
  game state.
* ``/step`` asserts goods conservation after every step and surfaces the
  result in ``info``, so a transfer bug shows up as a failed episode rather
  than as a mysteriously good reward.
"""

from __future__ import annotations

import logging
import os
import sys
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Importable whether the process starts at the project root or inside environment/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from market_state import MarketState  # noqa: E402
from reward import (  # noqa: E402
    RewardBreakdown,
    RubricScorer,
    episode_summary,
    snapshot_potentials,
)

from coalition_market.actions import ParseError, parse_action  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Coalition Market - OpenEnv Server",
    version="2.0.0",
    description=(
        "Multi-agent negotiation environment: four LLM agents trade resources, "
        "form consensual coalitions and race to complete private construction "
        "goals on procedurally generated, solvability-verified instances."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, MarketState] = {}
REWARD_HISTORY: dict[str, dict[str, list[RewardBreakdown]]] = {}

MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "50"))
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "12"))
DEFAULT_DIFFICULTY = float(os.getenv("DIFFICULTY", "0.5"))

scorer = RubricScorer()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class ResetRequest(BaseModel):
    seed: int | None = None
    max_rounds: int | None = None
    difficulty: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="0.0 = every agent can finish, 1.0 = only one can.",
    )
    want_completable: int | None = Field(
        default=None,
        ge=1,
        description="Name the number of winners directly instead of via difficulty.",
    )


class StepRequest(BaseModel):
    session_id: str
    agent_actions: dict[str, str]


class CloseRequest(BaseModel):
    session_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "environment": "coalition_market",
        "version": app.version,
        "active_sessions": len(SESSIONS),
    }


@app.post("/reset")
def reset(req: ResetRequest) -> dict:
    if len(SESSIONS) >= MAX_SESSIONS:
        oldest = next(iter(SESSIONS))
        del SESSIONS[oldest]
        REWARD_HISTORY.pop(oldest, None)

    session_id = uuid.uuid4().hex
    try:
        market = MarketState(
            max_rounds=req.max_rounds or MAX_ROUNDS,
            seed=req.seed,
            difficulty=(
                DEFAULT_DIFFICULTY if req.difficulty is None else req.difficulty
            ),
            want_completable=req.want_completable,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, f"Cannot build that instance: {exc}") from exc

    SESSIONS[session_id] = market
    REWARD_HISTORY[session_id] = {a: [] for a in market.agent_ids}

    log.info(
        "[RESET] session=%s seed=%s difficulty=%s max_completable=%s",
        session_id,
        market.instance.seed,
        market.instance.difficulty,
        market.instance.max_completable,
    )

    return {
        "session_id": session_id,
        "observations": {a: market.public_state_for(a) for a in market.agent_ids},
        "agent_ids": list(market.agent_ids),
        "info": {
            "max_rounds": market.max_rounds,
            # Visible to the evaluator, hidden between agents.
            "goals": dict(market.goals),
            "instance": market.instance.as_dict(),
        },
    }


@app.post("/step")
def step(req: StepRequest) -> dict:
    market = _get_session(req.session_id)

    if market.is_episode_done():
        raise HTTPException(400, "Episode is already done. Call /reset to start a new one.")

    market.begin_step()
    prev_potentials = snapshot_potentials(market)

    # Rotate who moves first so position is not a hidden advantage.
    order = _rotated_order(market.agent_ids, market.current_round)

    action_results: dict[str, dict] = {}
    for agent_id in order:
        raw_action = req.agent_actions.get(agent_id, "pass()")
        success, msg, action_type = apply_action(market, agent_id, raw_action)
        action_results[agent_id] = {
            "action": raw_action,
            "action_type": action_type,
            "success": success,
            "message": msg,
        }

    rewards: dict[str, float] = {}
    reward_details: dict[str, dict] = {}
    for agent_id in market.agent_ids:
        rb = scorer.compute(
            market=market,
            agent_id=agent_id,
            prev_potentials=prev_potentials,
            action_ok=action_results[agent_id]["success"],
        )
        REWARD_HISTORY[req.session_id][agent_id].append(rb)
        rewards[agent_id] = rb.total
        reward_details[agent_id] = rb.to_dict()

    conservation_ok = market.conservation_holds()
    if not conservation_ok:  # pragma: no cover - a bug if it ever fires
        log.error(
            "[CONSERVATION] session=%s round=%s held=%s consumed=%s",
            req.session_id,
            market.current_round,
            market.total_goods(),
            market.consumed,
        )

    market.advance_round()
    done = market.is_episode_done()

    info = {
        "action_results": action_results,
        "reward_details": reward_details,
        "round": market.current_round,
        "resolution_order": list(order),
        "conservation_holds": conservation_ok,
        "done_reason": market.done_reason() if done else None,
    }
    if done:
        info["episode_summary"] = episode_summary(market, REWARD_HISTORY[req.session_id])
        log.info(
            "[DONE] session=%s rounds=%s completions=%s/%s reason=%s",
            req.session_id,
            market.current_round,
            info["episode_summary"]["total_completions"],
            info["episode_summary"]["max_completable"],
            info["episode_summary"]["done_reason"],
        )

    return {
        "session_id": req.session_id,
        "observations": {a: market.public_state_for(a) for a in market.agent_ids},
        "rewards": rewards,
        "done": done,
        "info": info,
    }


@app.post("/close")
def close(req: CloseRequest) -> dict:
    SESSIONS.pop(req.session_id, None)
    REWARD_HISTORY.pop(req.session_id, None)
    log.info("[CLOSE] session=%s", req.session_id)
    return {"closed": True, "session_id": req.session_id}


@app.get("/snapshot/{session_id}")
def get_snapshot(session_id: str) -> dict:
    """Full serializable state snapshot for live GRPO completion scoring."""
    return _get_session(session_id).to_snapshot()


@app.get("/state/{session_id}")
def get_state(session_id: str) -> dict:
    """Debug dump.  Reveals private goals, so it is for evaluators, not agents."""
    market = _get_session(session_id)
    return {
        "session_id": session_id,
        "round": market.current_round,
        "instance": market.instance.as_dict(),
        "inventories": market.inventories,
        "goals": market.goals,
        "completed": market.completed_goals,
        "consumed": market.consumed,
        "total_goods": market.total_goods(),
        "conservation_holds": market.conservation_holds(),
        "trades": {
            tid: {
                "from": t.from_agent,
                "to": t.to_agent,
                "offer": t.offer_goods,
                "ask": t.ask_goods,
                "status": t.status,
                "round_created": t.round_created,
                "round_resolved": t.round_resolved,
            }
            for tid, t in market.trades.items()
        },
        "coalitions": {
            cid: {
                "proposer": c.proposer,
                "members": c.members,
                "awaiting": sorted(c.invited),
                "goal": c.shared_goal,
                "active": c.active,
                "left_by": c.left_by,
            }
            for cid, c in market.coalitions.items()
        },
        "event_log": market.event_log,
    }


# ---------------------------------------------------------------------------
# Action application
# ---------------------------------------------------------------------------


def apply_action(market: MarketState, agent_id: str, raw: str) -> tuple[bool, str, str]:
    """Parse one action string and apply it.

    Returns ``(success, message, action_type)``.  Parsing is delegated to
    :mod:`coalition_market.actions`, which is the same code the training-time
    format reward uses -- in v1 the parser and that reward were separate
    implementations and disagreed on 8 of 22 realistic model outputs.

    ``action_type`` is the verb when one was applied, ``"unparsed"`` when no
    verb could be read and ``"malformed"`` when the verb was clear but its
    arguments were not.  The evaluation harness uses that split to tell "does
    not know the syntax" apart from "chose an illegal move".
    """
    try:
        action = parse_action(raw)
    except ParseError as exc:
        kind = "unparsed" if "no action verb" in str(exc) else "malformed"
        log.debug("[%s] agent=%s action=%r error=%s", kind.upper(), agent_id, raw, exc)
        return False, f"Could not read an action: {exc}", kind

    verb = action.verb
    if verb == "propose_trade":
        ok, msg = market.propose_trade(
            agent_id, action.to_agent or "", action.offer, action.ask
        )
    elif verb == "accept_trade":
        ok, msg = market.accept_trade(agent_id, action.target_id or "")
    elif verb == "reject_trade":
        ok, msg = market.reject_trade(agent_id, action.target_id or "")
    elif verb == "form_coalition":
        ok, msg = market.form_coalition(
            agent_id, list(action.partners), action.description
        )
    elif verb == "accept_coalition":
        ok, msg = market.accept_coalition(agent_id, action.target_id or "")
    elif verb == "reject_coalition":
        ok, msg = market.reject_coalition(agent_id, action.target_id or "")
    elif verb == "leave_coalition":
        ok, msg = market.leave_coalition(agent_id)
    elif verb == "build_project":
        ok, msg = market.build_project(agent_id)
    else:  # pass
        ok, msg = True, "Agent passed this round"

    return ok, msg, verb


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rotated_order(agent_ids: list[str], round_index: int) -> list[str]:
    if not agent_ids:
        return []
    k = round_index % len(agent_ids)
    return list(agent_ids[k:]) + list(agent_ids[:k])


def _get_session(session_id: str) -> MarketState:
    if session_id not in SESSIONS:
        raise HTTPException(404, f"Session '{session_id}' not found. Call /reset first.")
    return SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    log.info("Starting Coalition Market environment server on port %s", port)
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
