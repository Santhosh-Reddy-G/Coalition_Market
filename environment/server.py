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
* The parser tolerates the shapes an LLM actually emits -- code fences, an
  ``Action:`` prefix, trailing punctuation, smart quotes -- and reports a
  typed ``action_type`` of ``unparsed`` when it genuinely cannot read one.
  Every rejection is priced by the environment, not left to a training-time
  regex that cannot see game state.
* ``/step`` asserts goods conservation after every step and surfaces the
  result in ``info``, so a transfer bug shows up as a failed episode rather
  than as a mysteriously good reward.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Importable whether the process starts at the project root or inside environment/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from market_state import MAX_TRADE_QTY, MarketState  # noqa: E402
from reward import (  # noqa: E402
    RewardBreakdown,
    RubricScorer,
    episode_summary,
    snapshot_potentials,
)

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
# Action parsing
# ---------------------------------------------------------------------------

#: Every verb the environment accepts.  Kept here as the single source of truth
#: so the prompt, the training-time format check and the parser cannot drift
#: apart the way they did in v1.
ACTION_VERBS: tuple[str, ...] = (
    "propose_trade",
    "accept_trade",
    "reject_trade",
    "form_coalition",
    "accept_coalition",
    "reject_coalition",
    "leave_coalition",
    "build_project",
    "pass",
)

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
_PREFIX = re.compile(r"^\s*(?:my\s+)?(?:action|answer|response)\s*[:\-]\s*", re.I)
_SMART = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalise_action(raw: str) -> str:
    """Strip the wrappers an instruction-tuned model puts around its answer.

    Code fences, an ``Action:`` lead-in, backticks, surrounding quotes, bullet
    markers, trailing punctuation and smart quotes.  v1 rejected all of these
    as ``unknown`` even though the intent was unambiguous, and the training-time
    format reward disagreed with the parser on 36% of realistic outputs.
    Normalising in one place, used by both, removes the disagreement.
    """
    text = (raw or "").translate(_SMART).strip()
    text = _FENCE.sub("", text).strip()
    # Take the first line that contains a known verb, else the first line.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = next(
            (ln for ln in lines if any(v + "(" in ln for v in ACTION_VERBS)), lines[0]
        )
    text = _PREFIX.sub("", text).strip()
    text = text.strip("`").strip()
    text = re.sub(r"^[-*•]\s*", "", text)
    text = text.strip().strip('"').strip("'").strip()
    text = re.sub(r"[.;,\s]+$", "", text)
    return text


def apply_action(market: MarketState, agent_id: str, raw: str) -> tuple[bool, str, str]:
    """Parse and apply one action string.

    Returns ``(success, message, action_type)``.  ``action_type`` is the verb
    when one was recognised, ``"unparsed"`` when no verb could be read, and
    ``"malformed"`` when the verb was clear but its arguments were not -- a
    distinction the evaluation harness uses to separate "the model does not
    know the syntax" from "the model chose an illegal move".
    """
    text = normalise_action(raw)

    verb = next((v for v in ACTION_VERBS if text.startswith(v + "(")), None)
    if verb is None:
        return False, f"Could not read an action from {raw!r}", "unparsed"
    if not text.endswith(")"):
        return False, f"Unbalanced parentheses in {text!r}", "malformed"

    inner = text[len(verb) + 1 : -1].strip()

    try:
        if verb == "propose_trade":
            to_agent, offer, ask = _parse_propose_trade(inner)
            ok, msg = market.propose_trade(agent_id, to_agent, offer, ask)
        elif verb == "accept_trade":
            ok, msg = market.accept_trade(agent_id, _clean_id(inner))
        elif verb == "reject_trade":
            ok, msg = market.reject_trade(agent_id, _clean_id(inner))
        elif verb == "form_coalition":
            partners, desc = _parse_form_coalition(inner)
            ok, msg = market.form_coalition(agent_id, partners, desc)
        elif verb == "accept_coalition":
            ok, msg = market.accept_coalition(agent_id, _clean_id(inner))
        elif verb == "reject_coalition":
            ok, msg = market.reject_coalition(agent_id, _clean_id(inner))
        elif verb == "leave_coalition":
            ok, msg = market.leave_coalition(agent_id)
        elif verb == "build_project":
            ok, msg = market.build_project(agent_id)
        else:  # pass
            ok, msg = True, "Agent passed this round"
    except ValueError as exc:
        log.debug("[MALFORMED] agent=%s action=%r error=%s", agent_id, raw, exc)
        return False, f"Malformed {verb}: {exc}", "malformed"

    return ok, msg, verb


def _clean_id(s: str) -> str:
    out = s.strip().strip("\"'").lstrip("#").strip()
    if not out:
        raise ValueError("missing id")
    if not re.fullmatch(r"[0-9a-fA-F]{4,32}", out):
        raise ValueError(f"{out!r} is not an id")
    return out.lower()


def _parse_propose_trade(inner: str) -> tuple[str, dict[str, int], dict[str, int]]:
    """``B, {Iron: 1, Coal: 1}, {Stone: 2}`` -> ``("B", {...}, {...})``."""
    if "," not in inner:
        raise ValueError("expected a target agent and two goods bundles")
    to_agent, rest = inner.split(",", 1)
    to_agent = to_agent.strip().strip("\"'")
    to_agent = re.sub(r"^agent\s+", "", to_agent, flags=re.I).strip()
    if to_agent.upper() == "ANY":
        to_agent = "ANY"
    elif len(to_agent) == 1:
        to_agent = to_agent.upper()
    offer, ask = _parse_two_dicts(rest)
    return to_agent, offer, ask


def _parse_form_coalition(inner: str) -> tuple[list[str], str]:
    """``[B, C], share stone for clay`` -> ``(["B", "C"], "share stone for clay")``.

    The description is optional; v1's training-time regex required one and
    penalised its absence while the parser accepted it happily.
    """
    if "[" in inner and "]" in inner:
        start, end = inner.index("["), inner.index("]")
        agents_str = inner[start + 1 : end]
        desc = inner[end + 1 :].lstrip(",").strip()
    else:
        agents_str, _, desc = inner.partition(",")
        desc = desc.strip()
    partners = [
        re.sub(r"^agent\s+", "", a.strip().strip("\"'"), flags=re.I).strip().upper()
        for a in agents_str.split(",")
        if a.strip()
    ]
    if not partners:
        raise ValueError("no partner agents named")
    return partners, desc


def _parse_two_dicts(s: str) -> tuple[dict[str, int], dict[str, int]]:
    """Read two consecutive brace literals, either of which may be empty."""
    dicts: list[dict[str, int]] = []
    depth, current = 0, ""
    for ch in s:
        if ch == "{":
            depth += 1
            current += ch
        elif ch == "}":
            depth -= 1
            current += ch
            if depth == 0:
                dicts.append(_parse_simple_dict(current))
                current = ""
        elif depth > 0:
            current += ch
    if len(dicts) != 2:
        raise ValueError(f"expected 2 goods bundles, found {len(dicts)}")
    return dicts[0], dicts[1]


def _parse_simple_dict(s: str) -> dict[str, int]:
    """``{Iron: 1, Coal: 2}`` or ``{"Iron": 1}`` or ``{}``.

    Quantity validation lives in :class:`MarketState`, which owns the rules;
    this only turns text into a dict and refuses what is not a whole number.
    """
    body = s.strip().lstrip("{").rstrip("}").strip()
    out: dict[str, int] = {}
    if not body:
        return out
    for part in body.split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, val = part.partition(":")
        if not sep:
            raise ValueError(f"expected 'Good: qty', got {part!r}")
        good = key.strip().strip("\"'").title()
        raw_qty = val.strip().strip("\"'")
        if not re.fullmatch(r"-?\d{1,4}", raw_qty):
            raise ValueError(f"quantity for {good} must be a whole number, got {raw_qty!r}")
        qty = int(raw_qty)
        if abs(qty) > MAX_TRADE_QTY * 10:
            raise ValueError(f"quantity for {good} is out of range: {qty}")
        out[good] = out.get(good, 0) + qty
    return out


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
