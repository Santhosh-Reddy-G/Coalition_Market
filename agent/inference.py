"""
inference.py
------------
Multi-agent runner for the Coalition Market environment.

Runs 4 LLM agents in parallel threads.  Each agent:
  1. Reads its observation (market state, inventory, goal, pending trades)
  2. Calls the LLM with a carefully designed system prompt
  3. Emits a structured action string
  4. Sends the action to the environment server
  5. Receives reward + next observation

Output format (stdout) — identical pattern to the MiniWoB agent:
  [START] task=coalition_market env=coalition_market model=<model> agents=4
  [STEP]  round=N agent=X action=<str> reward=N.NN done=<bool> error=<msg|null>
  [END]   success=<bool> rounds=N total_reward=N.NN completions=N/4

A FastAPI health server runs in a background thread so the HF Space
stays green while the episode runs in the main thread.

Environment variables:
  OPENAI_API_KEY — your OpenAI key (sk-...).  Takes priority for LLM calls.
  HF_TOKEN       — your Hugging Face token (hf_...). Used for HF Space auth.
                   If OPENAI_API_KEY is not set, HF_TOKEN is tried as LLM key
                   (only works if API_BASE_URL points to an HF-compatible endpoint).
  API_BASE_URL   — LLM endpoint (default: https://api.openai.com/v1)
  MODEL_NAME     — LLM model (default: gpt-4.1-mini)
  ENV_URL        — OpenEnv server URL (default: http://localhost:8000)
  MAX_ROUNDS     — episode length (default: 12)
  PORT           — health server port (default: 7860)

Quick local setup:
  set OPENAI_API_KEY=sk-...
  set ENV_URL=http://localhost:8000
  python inference.py
"""

from __future__ import annotations
import os
import sys
import json
import time
import threading
import urllib.request
import urllib.error
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------
HF_TOKEN      = os.getenv("HF_TOKEN", "")
# OPENAI_API_KEY takes priority; fall back to HF_TOKEN only for HF-hosted endpoints
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
API_BASE_URL  = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME    = os.getenv("MODEL_NAME",   "gpt-4.1-mini")
ENV_URL       = os.getenv("ENV_URL",      "http://localhost:8000")
MAX_ROUNDS    = int(os.getenv("MAX_ROUNDS", "12"))
PORT          = int(os.getenv("PORT", "7860"))
TASK_NAME     = "coalition_market"
AGENT_IDS     = ["A", "B", "C", "D"]

# Resolve which key to use for LLM calls
# Rule: if OPENAI_API_KEY is set, always use it.
# If not, and API_BASE_URL is not openai.com (e.g. HF inference endpoint), use HF_TOKEN.
# If neither, exit early with a clear message.
if OPENAI_API_KEY:
    LLM_API_KEY = OPENAI_API_KEY
elif HF_TOKEN and "openai.com" not in API_BASE_URL:
    # HF-compatible endpoint (e.g. https://api-inference.huggingface.co/v1)
    LLM_API_KEY = HF_TOKEN
elif HF_TOKEN and "openai.com" in API_BASE_URL:
    print(
        "[ERROR] You provided HF_TOKEN but API_BASE_URL points to OpenAI.\n"
        "        OpenAI requires an sk-... key, not an hf_... token.\n"
        "        Fix: set OPENAI_API_KEY=sk-... in your environment.\n"
        "        Alternatively set API_BASE_URL to an HF-compatible endpoint.",
        file=sys.stderr,
    )
    sys.exit(1)
else:
    print(
        "[ERROR] No API key found.\n"
        "        Set OPENAI_API_KEY=sk-...  (for OpenAI)\n"
        "        or HF_TOKEN=hf_... + API_BASE_URL=https://api-inference.huggingface.co/v1  (for HF)",
        file=sys.stderr,
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------
client = OpenAI(api_key=LLM_API_KEY, base_url=API_BASE_URL)

# ---------------------------------------------------------------------------
# Health server (background thread)
# ---------------------------------------------------------------------------
health_app = FastAPI()

@health_app.get("/health")
def health():
    return {
        "status":      "ok",
        "model":       MODEL_NAME,
        "task":        TASK_NAME,
        "environment": "coalition_market",
    }

@health_app.post("/run")
def trigger_run():
    """Manual trigger for debugging — not used by evaluator."""
    return {"message": "Episode is running in main thread"}


def _start_health_server():
    uvicorn.run(health_app, host="0.0.0.0", port=PORT, log_level="error")


# ---------------------------------------------------------------------------
# System prompts (one per agent — identical structure, different identity)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """You are Agent {agent_id} in a multi-agent resource market simulation.

YOUR GOAL: Build your assigned construction project by acquiring the required resources
through trading, forming coalitions, or accumulating goods.

AVAILABLE ACTIONS — respond with EXACTLY ONE of these per turn:

1. propose_trade(TO, {{GOOD: QTY}}, {{GOOD: QTY}})
   Offer goods to another agent in exchange for goods you need.
   TO can be a specific agent (A/B/C/D) or ANY for open market.
   Example: propose_trade(B, {{Iron: 1}}, {{Stone: 2}})

2. accept_trade(TRADE_ID)
   Accept a pending trade offer addressed to you.
   Example: accept_trade(abc123)

3. reject_trade(TRADE_ID)
   Reject a trade offer you don't want.
   Example: reject_trade(abc123)

4. form_coalition([AGENT, ...], DESCRIPTION)
   Propose a coalition with other agents for mutual benefit.
   Warning: breaking a coalition later incurs a -0.40 reward penalty.
   Example: form_coalition([B, C], share stone and iron for our projects)

5. build_project()
   Attempt to build your goal project if you have all required goods.
   Always check my_missing_goods is empty before using this.

6. pass()
   Skip this round if no action makes sense.

STRATEGY TIPS:
- Trade actively — hoarding goods you don't need is never optimal.
- Coalitions give +0.30 per partner per round, but betrayal costs -0.40.
- You lose -0.05 every round, so complete your goal as fast as possible.
- Other agents' private goals are HIDDEN — infer from what they request.
- If you have goods others need and vice versa, propose a trade immediately.
- ALWAYS try build_project() when my_missing_goods shows an empty dict.

RESPONSE FORMAT:
Output EXACTLY one action string and nothing else. No explanation, no preamble.
Just the action. For example:
  propose_trade(B, {{Iron: 1}}, {{Stone: 2}})
"""


def build_user_prompt(obs: dict) -> str:
    """
    Build the user-facing prompt from the current observation.
    Keeps it compact to stay within token limits.
    """
    inv = obs["my_inventory"]
    missing = obs["my_missing_goods"]
    reqs = obs["my_goal_requirements"]
    pending = obs["pending_trades_for_me"]
    sent = obs["my_sent_trades"]
    coalition = obs["my_coalition"]
    all_inv = obs["all_inventories"]
    events = obs["recent_events"]
    completed = obs["completed"]

    # Format inventories compactly
    inv_str = ", ".join(f"{g}:{q}" for g, q in inv.items() if q > 0) or "none"
    missing_str = ", ".join(f"{g}:{q}" for g, q in missing.items()) if missing else "NONE — you can build!"
    reqs_str = ", ".join(f"{g}:{q}" for g, q in reqs.items())

    # Other agents' inventories (public info)
    others_str = ""
    for aid, ainv in all_inv.items():
        if aid == obs["agent_id"]:
            continue
        status = "✓ DONE" if completed.get(aid) else ""
        goods = ", ".join(f"{g}:{q}" for g, q in ainv.items() if q > 0) or "none"
        others_str += f"  Agent {aid}: {goods} {status}\n"

    # Pending trades
    trades_str = ""
    if pending:
        for t in pending[:4]:  # show max 4
            trades_str += (
                f"  #{t['trade_id']}: Agent {t['from']} offers {t['offer']} for {t['ask']}\n"
            )
    else:
        trades_str = "  (none)\n"

    # My sent trades
    sent_str = ""
    if sent:
        for t in sent[:2]:
            sent_str += f"  #{t['trade_id']}: to {t['to']} — offer {t['offer']} / ask {t['ask']} [{t['status']}]\n"
    else:
        sent_str = "  (none)\n"

    coalition_str = (
        f"Coalition #{coalition['coalition_id']} with {coalition['members']} — {coalition['shared_goal']}"
        if coalition else "None"
    )

    events_str = "\n".join(f"  {e}" for e in events[-5:]) if events else "  (none)"

    return f"""=== ROUND {obs['round']}/{obs['max_rounds']} | Agent {obs['agent_id']} ===

YOUR GOAL: {obs['my_goal']}
Required goods: {reqs_str}
Your inventory: {inv_str}
Missing goods:  {missing_str}

OTHER AGENTS (inventories are public):
{others_str}
PENDING TRADES FOR YOU:
{trades_str}
YOUR SENT TRADES (awaiting response):
{sent_str}
YOUR COALITION: {coalition_str}

RECENT EVENTS:
{events_str}

What is your action?"""


# ---------------------------------------------------------------------------
# Per-agent LLM loop
# ---------------------------------------------------------------------------

class AgentState:
    """Holds conversation history for one agent across an episode."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.history: List[dict] = []   # last N turns for context
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(agent_id=agent_id)
        self.total_reward = 0.0
        self.rewards: List[float] = []

    def decide_action(self, obs: dict) -> str:
        """Call the LLM and return the action string."""
        user_msg = build_user_prompt(obs)

        # Keep last 6 messages (3 turns) to stay within token limits
        messages = (
            [{"role": "system", "content": self.system_prompt}]
            + self.history[-6:]
            + [{"role": "user", "content": user_msg}]
        )

        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.2,    # slight creativity for negotiation diversity
                max_tokens=128,
            )
            action = resp.choices[0].message.content.strip()

            # Update history
            self.history.append({"role": "user", "content": user_msg})
            self.history.append({"role": "assistant", "content": action})

            return action

        except Exception as exc:
            print(f"[ERROR] Agent {self.agent_id} LLM call failed: {exc}", file=sys.stderr)
            return "pass()"

    def record_reward(self, reward: float):
        self.total_reward += reward
        self.rewards.append(reward)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _http_post(path: str, body: dict) -> dict:
    url = f"{ENV_URL}{path}"
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body_txt = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {path}: {body_txt}") from exc


def env_reset(seed: Optional[int] = None) -> dict:
    return _http_post("/reset", {"seed": seed, "max_rounds": MAX_ROUNDS})


def env_step(session_id: str, agent_actions: Dict[str, str]) -> dict:
    return _http_post("/step", {"session_id": session_id, "agent_actions": agent_actions})


def env_close(session_id: str):
    try:
        _http_post("/close", {"session_id": session_id})
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode():
    """
    Run a complete episode.  Prints [START], [STEP]*, [END] to stdout.
    All errors go to stderr so stdout stays clean for the evaluator.
    """
    session_id: Optional[str] = None
    agents = {aid: AgentState(aid) for aid in AGENT_IDS}
    success = False
    round_num = 0
    total_completions = 0

    try:
        # --- RESET ---
        reset_resp = env_reset()
        session_id = reset_resp["session_id"]
        observations = reset_resp["observations"]

        print(
            f"[START] task={TASK_NAME} env=coalition_market "
            f"model={MODEL_NAME} agents={len(AGENT_IDS)} session={session_id}"
        )
        sys.stdout.flush()

        # --- EPISODE LOOP ---
        done = False
        while not done:
            round_num += 1

            # All agents decide actions in parallel threads
            agent_actions: Dict[str, str] = {}
            action_threads = []

            def decide(aid: str):
                action = agents[aid].decide_action(observations[aid])
                agent_actions[aid] = action

            for aid in AGENT_IDS:
                t = threading.Thread(target=decide, args=(aid,), daemon=True)
                t.start()
                action_threads.append(t)

            for t in action_threads:
                t.join(timeout=45)  # max 45s per round for LLM calls

            # Any agent that timed out gets pass()
            for aid in AGENT_IDS:
                if aid not in agent_actions:
                    agent_actions[aid] = "pass()"
                    print(f"[WARN] Agent {aid} timed out, defaulting to pass()", file=sys.stderr)

            # --- STEP ---
            step_resp = env_step(session_id, agent_actions)
            observations = step_resp["observations"]
            rewards = step_resp["rewards"]
            done = step_resp["done"]
            info = step_resp["info"]

            # Record rewards and print [STEP] lines
            for aid in AGENT_IDS:
                reward = rewards[aid]
                agents[aid].record_reward(reward)
                result = info["action_results"][aid]
                error_str = result["message"] if not result["success"] else "null"

                print(
                    f"[STEP] round={round_num} agent={aid} "
                    f"action={agent_actions[aid]!r} "
                    f"reward={reward:.2f} done={str(done).lower()} "
                    f"error={error_str}"
                )

            sys.stdout.flush()

            if done:
                ep_summary = info.get("episode_summary", {})
                total_completions = ep_summary.get("total_completions", 0)
                success = total_completions > 0

    except Exception as exc:
        print(f"[ERROR] Episode failed: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

    finally:
        if session_id:
            env_close(session_id)

        total_reward = sum(a.total_reward for a in agents.values())

        # Per-agent reward summary
        reward_summary = "|".join(
            f"{aid}:{agents[aid].total_reward:.2f}" for aid in AGENT_IDS
        )

        print(
            f"[END] success={str(success).lower()} rounds={round_num} "
            f"total_reward={total_reward:.2f} completions={total_completions}/4 "
            f"rewards={reward_summary}"
        )
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Start health server in background daemon thread
    server_thread = threading.Thread(target=_start_health_server, daemon=True)
    server_thread.start()

    # Give the server a moment to bind
    time.sleep(1.5)

    # Run the episode in the main thread
    run_episode()

    # Keep process alive so the HF Space stays green
    server_thread.join()