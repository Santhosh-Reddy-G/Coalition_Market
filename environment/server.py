"""
server.py
---------
OpenEnv-compliant HTTP server for the Coalition Market environment.

Exposes the standard Gymnasium-style API:
  POST /reset          → { session_id, observations: {agent_id: obs} }
  POST /step           → { observations, rewards, done, info }
  POST /close          → { closed: true }
  GET  /health         → { status: "ok", ... }
  GET  /state/{sid}    → full debug state dump

Each session is a full independent episode.  Multiple sessions can run
in parallel (for parallel training rollouts).

Action format (JSON body of /step):
  {
    "session_id": "...",
    "agent_actions": {
      "A": "propose_trade(B, {Iron: 1}, {Stone: 2})",
      "B": "accept_trade(abc123)",
      "C": "form_coalition([A, C], share iron for clay)",
      "D": "build_project()"
    }
  }

Action strings are parsed by parse_action() below.
"""

from __future__ import annotations
import os
import sys
import json
import uuid
import logging
from typing import Dict, Optional
from copy import deepcopy

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Make sure sibling modules are importable whether run from project root or env/
sys.path.insert(0, os.path.dirname(__file__))
from market_state import MarketState, AGENT_IDS
from reward import RubricScorer, episode_summary, RewardBreakdown

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Coalition Market — OpenEnv Server",
    version="1.0.0",
    description="Multi-agent negotiation environment for OpenEnv Hackathon 2026",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store  {session_id → MarketState}
SESSIONS: Dict[str, MarketState] = {}
# Reward history per session: {session_id → {agent_id → [RewardBreakdown]}}
REWARD_HISTORY: Dict[str, Dict[str, list]] = {}

MAX_SESSIONS = 50   # safety cap to prevent memory blowup
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "12"))

scorer = RubricScorer()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    seed: Optional[int] = None
    max_rounds: Optional[int] = None


class StepRequest(BaseModel):
    session_id: str
    agent_actions: Dict[str, str]   # agent_id → action string


class CloseRequest(BaseModel):
    session_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "environment": "coalition_market",
        "version": "1.0.0",
        "active_sessions": len(SESSIONS),
    }


@app.post("/reset")
def reset(req: ResetRequest):
    if len(SESSIONS) >= MAX_SESSIONS:
        # Evict oldest session
        oldest = next(iter(SESSIONS))
        del SESSIONS[oldest]
        REWARD_HISTORY.pop(oldest, None)

    session_id = str(uuid.uuid4())
    market = MarketState(
        max_rounds=req.max_rounds or MAX_ROUNDS,
        seed=req.seed,
    )
    SESSIONS[session_id] = market
    REWARD_HISTORY[session_id] = {a: [] for a in AGENT_IDS}

    log.info(f"[RESET] session={session_id}")

    observations = {a: market.public_state_for(a) for a in AGENT_IDS}
    return {
        "session_id": session_id,
        "observations": observations,
        "agent_ids": AGENT_IDS,
        "info": {
            "max_rounds": market.max_rounds,
            "goals": market.goals,   # visible to evaluator, hidden between agents
        },
    }


@app.post("/step")
def step(req: StepRequest):
    market = _get_session(req.session_id)

    if market.is_episode_done():
        raise HTTPException(400, "Episode is already done. Call /reset to start a new one.")

    # Snapshot pre-step state for reward computation
    pre_snapshots = {}
    for agent_id in AGENT_IDS:
        snap = market.public_state_for(agent_id)
        snap["was_completed"] = market.completed_goals[agent_id]
        pre_snapshots[agent_id] = snap

    # Apply each agent's action
    action_results: Dict[str, dict] = {}
    for agent_id in AGENT_IDS:
        raw_action = req.agent_actions.get(agent_id, "pass()")
        success, msg, action_type = apply_action(market, agent_id, raw_action)
        action_results[agent_id] = {
            "action": raw_action,
            "action_type": action_type,
            "success": success,
            "message": msg,
        }

    # Advance round counter
    market.advance_round()

    # Compute rewards
    rewards: Dict[str, float] = {}
    reward_details: Dict[str, dict] = {}
    for agent_id in AGENT_IDS:
        action_type = action_results[agent_id]["action_type"]
        rb: RewardBreakdown = scorer.compute(
            prev_snapshot=pre_snapshots[agent_id],
            market=market,
            agent_id=agent_id,
            action_type=action_type,
        )
        REWARD_HISTORY[req.session_id][agent_id].append(rb)
        rewards[agent_id] = rb.total
        reward_details[agent_id] = rb.to_dict()

    done = market.is_episode_done()

    # Build new observations
    observations = {a: market.public_state_for(a) for a in AGENT_IDS}

    info = {
        "action_results": action_results,
        "reward_details": reward_details,
        "round": market.current_round,
        "done_reason": _done_reason(market) if done else None,
    }

    if done:
        summary = episode_summary(market, REWARD_HISTORY[req.session_id])
        info["episode_summary"] = summary
        log.info(f"[DONE] session={req.session_id} rounds={market.current_round} "
                 f"completions={summary['total_completions']}")

    log.info(
        f"[STEP] session={req.session_id} round={market.current_round} "
        f"done={done} rewards={{{', '.join(f'{k}:{v:.2f}' for k,v in rewards.items())}}}"
    )

    return {
        "session_id": req.session_id,
        "observations": observations,
        "rewards": rewards,
        "done": done,
        "info": info,
    }


@app.post("/close")
def close(req: CloseRequest):
    if req.session_id in SESSIONS:
        del SESSIONS[req.session_id]
        REWARD_HISTORY.pop(req.session_id, None)
        log.info(f"[CLOSE] session={req.session_id}")
    return {"closed": True, "session_id": req.session_id}


@app.get("/state/{session_id}")
def get_state(session_id: str):
    """Debug endpoint — full state dump for a session."""
    market = _get_session(session_id)
    return {
        "session_id": session_id,
        "round": market.current_round,
        "inventories": market.inventories,
        "goals": market.goals,
        "completed": market.completed_goals,
        "trades": {
            tid: {
                "from": t.from_agent, "to": t.to_agent,
                "offer": t.offer_goods, "ask": t.ask_goods,
                "status": t.status,
            }
            for tid, t in market.trades.items()
        },
        "coalitions": {
            cid: {
                "members": c.members, "goal": c.shared_goal,
                "active": c.active, "betrayed_by": c.betrayed_by,
            }
            for cid, c in market.coalitions.items()
        },
        "event_log": market.event_log,
    }


# ---------------------------------------------------------------------------
# Action parsing
# ---------------------------------------------------------------------------

def apply_action(
    market: MarketState,
    agent_id: str,
    raw: str,
) -> tuple[bool, str, str]:
    """
    Parse and apply an action string.  Returns (success, message, action_type).

    Supported action strings (LLM is instructed to produce these exactly):

      propose_trade(TO, {GOOD: QTY, ...}, {GOOD: QTY, ...})
      accept_trade(TRADE_ID)
      reject_trade(TRADE_ID)
      form_coalition([AGENT, ...], GOAL_DESCRIPTION)
      build_project()
      pass()
    """
    raw = raw.strip()

    try:
        if raw.startswith("propose_trade("):
            return _parse_propose_trade(market, agent_id, raw)

        elif raw.startswith("accept_trade("):
            trade_id = _extract_arg(raw, "accept_trade")
            ok, msg = market.accept_trade(agent_id, trade_id)
            return ok, msg, "accept_trade"

        elif raw.startswith("reject_trade("):
            trade_id = _extract_arg(raw, "reject_trade")
            ok, msg = market.reject_trade(agent_id, trade_id)
            return ok, msg, "reject_trade"

        elif raw.startswith("form_coalition("):
            return _parse_form_coalition(market, agent_id, raw)

        elif raw.startswith("build_project("):
            ok, msg = market.build_project(agent_id)
            return ok, msg, "build_project"

        elif raw.startswith("pass("):
            return True, "Agent passed this round", "pass"

        else:
            return False, f"Unknown action: {raw}", "unknown"

    except Exception as exc:
        log.warning(f"[ACTION PARSE ERROR] agent={agent_id} action={raw!r} error={exc}")
        return False, f"Parse error: {exc}", "error"


def _parse_propose_trade(
    market: MarketState, agent_id: str, raw: str
) -> tuple[bool, str, str]:
    """
    propose_trade(B, {Iron: 1, Coal: 1}, {Stone: 2})
    propose_trade(ANY, {Wood: 2}, {Water: 1})
    """
    inner = raw[len("propose_trade("):-1].strip()
    # Split on first comma to get target agent
    first_comma = inner.index(",")
    to_agent = inner[:first_comma].strip().strip('"\'')
    rest = inner[first_comma + 1:].strip()

    # Find the two dict-like sections
    offer, ask = _parse_two_dicts(rest)
    ok, msg = market.propose_trade(agent_id, to_agent, offer, ask)
    return ok, msg, "propose_trade"


def _parse_form_coalition(
    market: MarketState, agent_id: str, raw: str
) -> tuple[bool, str, str]:
    """
    form_coalition([B, C], share goods to complete our goals)
    """
    inner = raw[len("form_coalition("):-1].strip()
    bracket_end = inner.index("]")
    agents_str = inner[1:bracket_end]
    goal_desc = inner[bracket_end + 1:].lstrip(",").strip()

    partners = [a.strip().strip('"\'') for a in agents_str.split(",") if a.strip()]
    ok, msg = market.form_coalition(agent_id, partners, goal_desc or "mutual benefit")
    return ok, msg, "form_coalition"


def _extract_arg(raw: str, fn_name: str) -> str:
    return raw[len(fn_name) + 1:-1].strip().strip('"\'')


def _parse_two_dicts(s: str) -> tuple[dict, dict]:
    """
    Parse two consecutive dict literals like:
      {Iron: 1, Coal: 1}, {Stone: 2}
    Keys may or may not be quoted.
    """
    dicts = []
    depth = 0
    current = ""
    for ch in s:
        if ch == "{":
            depth += 1
            current += ch
        elif ch == "}":
            depth -= 1
            current += ch
            if depth == 0:
                dicts.append(_parse_simple_dict(current.strip()))
                current = ""
        elif depth > 0:
            current += ch

    if len(dicts) != 2:
        raise ValueError(f"Expected exactly 2 dicts in trade, got {len(dicts)}: {s!r}")
    return dicts[0], dicts[1]


def _parse_simple_dict(s: str) -> dict:
    """
    Parse {Iron: 1, Coal: 2} or {"Iron": 1} → {"Iron": 1, "Coal": 2}
    """
    s = s.strip().lstrip("{").rstrip("}")
    result = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition(":")
        key = key.strip().strip('"\'')
        val = val.strip().strip('"\'')
        result[key] = int(val)
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_session(session_id: str) -> MarketState:
    if session_id not in SESSIONS:
        raise HTTPException(404, f"Session '{session_id}' not found. Call /reset first.")
    return SESSIONS[session_id]


def _done_reason(market: MarketState) -> str:
    if all(market.completed_goals.values()):
        return "all_agents_completed"
    if market.current_round >= market.max_rounds:
        return "max_rounds_reached"
    return "unknown"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    log.info(f"Starting Coalition Market environment server on port {port}")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)