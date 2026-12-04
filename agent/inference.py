"""
inference.py
------------
Multi-agent runner: four LLM agents play one episode of the Coalition Market.

Output format (stdout), one line per agent-step, for the evaluator::

    [START] task=coalition_market env=coalition_market model=<model> agents=4
    [STEP]  round=N agent=X action=<str> reward=N.NN done=<bool> error=<msg|null>
    [END]   success=<bool> rounds=N completions=N/M reward=N.NN

A FastAPI health server runs in a background thread so a Hugging Face Space
stays green while the episode runs.

What changed from v1
--------------------
**It sends the prompt the model was trained on.**  v1's runner had its own long
system prompt while the training notebook used a different, much shorter one, so
the published adapters were optimised against a prompt this file never sent.
Both now import :mod:`coalition_market.prompt`.

**The prompt no longer tells the model the reward weights.**  v1's included
*"Coalitions give +0.30 per partner per round, but betrayal costs -0.40"* and a
STRATEGY TIPS block.  The standing coalition bonus was the dominant strategy at
45x the value of playing properly, so that line was the exploit in writing.

**The episode loop is the shared one.**  v1 had four separate copies of "loop
until done, collect rewards" that counted differently, so its baseline and its
result were not produced by the same code.  This file now calls
:func:`coalition_market.runner.run_episode` like everything else.

**It reports completions against the provable maximum.**  Four of four is
impossible on a contested instance, so ``success`` is measured against what the
instance can actually yield.

Environment variables
---------------------
``OPENAI_API_KEY``  key for the LLM endpoint; takes priority.
``HF_TOKEN``        used as the key when ``API_BASE_URL`` is not OpenAI.
``API_BASE_URL``    LLM endpoint (default ``https://api.openai.com/v1``).
``MODEL_NAME``      model id (default ``gpt-4.1-mini``).
``ENV_URL``         environment server (default ``http://localhost:7860``).
``MAX_ROUNDS``      episode length (default 12).
``DIFFICULTY``      0.0 to 1.0 (default 0.0: every agent can finish).
``SEED``            instance seed (default 0).
``PORT``            health server port (default 7860).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from fastapi import FastAPI

from coalition_market.llm_policy import LLMPolicy, OpenAICompatibleGenerator
from coalition_market.prompt import render_observation
from coalition_market.runner import EnvClient, HttpEnvClient, run_episode

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HF_TOKEN = os.getenv("HF_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
ENV_URL = os.getenv("ENV_URL", "http://localhost:7860")
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "12"))
DIFFICULTY = float(os.getenv("DIFFICULTY", "0.0"))
SEED = int(os.getenv("SEED", "0"))
PORT = int(os.getenv("PORT", "7860"))
TASK_NAME = "coalition_market"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "WARNING"),
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("inference")


def resolve_api_key() -> str:
    """Pick the credential for the LLM endpoint, or explain what is missing."""
    if OPENAI_API_KEY:
        return OPENAI_API_KEY
    if HF_TOKEN and "openai.com" not in API_BASE_URL:
        return HF_TOKEN
    if HF_TOKEN:
        raise SystemExit(
            "HF_TOKEN is set but API_BASE_URL points at OpenAI, which needs an "
            "sk-... key.\n"
            "  Fix: set OPENAI_API_KEY, or point API_BASE_URL at a "
            "Hugging Face inference endpoint."
        )
    raise SystemExit(
        "No API key found.\n"
        "  Set OPENAI_API_KEY=sk-...  (OpenAI)\n"
        "  or HF_TOKEN=hf_... with API_BASE_URL=<hf endpoint>  (Hugging Face)"
    )


# ---------------------------------------------------------------------------
# Health server
# ---------------------------------------------------------------------------

health_app = FastAPI()


@health_app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "task": TASK_NAME,
        "environment": "coalition_market",
    }


def _serve_health() -> None:
    uvicorn.run(health_app, host="0.0.0.0", port=PORT, log_level="error")


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------


def run(client: EnvClient | None = None) -> int:
    """Play one episode, printing the evaluator's line format to stdout."""
    client = client or HttpEnvClient(ENV_URL)

    policy = LLMPolicy(
        generate=OpenAICompatibleGenerator(
            model=MODEL_NAME,
            base_url=API_BASE_URL,
            api_key=resolve_api_key(),
            temperature=0.2,
            max_tokens=64,
        ),
        # Four independent network calls per round, so overlapping them turns
        # the round latency from the sum into the maximum.
        parallel=True,
        name=MODEL_NAME,
    )

    print(
        f"[START] task={TASK_NAME} env=coalition_market model={MODEL_NAME} "
        f"agents=4 seed={SEED} difficulty={DIFFICULTY}"
    )
    sys.stdout.flush()

    # The runner owns the loop; this wrapper prints each step as it resolves.
    reporting_policy = _StepReporter(policy)

    try:
        result = run_episode(
            client,
            reporting_policy,
            seed=SEED,
            difficulty=DIFFICULTY,
            max_rounds=MAX_ROUNDS,
            render_prompt=render_observation,
        )
    except Exception as exc:
        log.exception("episode failed")
        print(f"[END] success=false rounds=0 completions=0/0 reward=0.00 error={exc}")
        sys.stdout.flush()
        return 1

    for line in reporting_policy.drain(result):
        print(line)

    emission = policy.report()
    print(
        f"[END] success={str(result.completions > 0).lower()} "
        f"rounds={result.rounds} "
        f"completions={result.completions}/{result.max_completable} "
        f"reward={result.total_reward:.2f} "
        f"well_formed={emission['well_formed_rate']:.2f} "
        f"invalid={result.invalid_action_rate:.2f} "
        f"rewards={'|'.join(f'{a}:{r:.2f}' for a, r in result.per_agent_reward.items())}"
    )
    sys.stdout.flush()
    return 0


class _StepReporter:
    """Wraps a policy to remember what it chose, so steps can be printed.

    The runner does not call back per step, and threading a callback through it
    for one caller's logging would complicate the one loop everything shares.
    Recording the choices and reading the per-step detail off the episode
    summary afterwards keeps the runner simple.
    """

    def __init__(self, inner):
        self.inner = inner
        self.chosen: list[dict] = []

    def __call__(self, observations, round_index):
        actions = self.inner(observations, round_index)
        self.chosen.append(dict(actions))
        return actions

    def reset(self) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def drain(self, result) -> list[str]:
        lines = []
        agents = result.summary.get("agents", {})
        for round_index, actions in enumerate(self.chosen, start=1):
            for agent, action in actions.items():
                per_step = agents.get(agent, {}).get("reward_per_step", [])
                reward = per_step[round_index - 1] if round_index <= len(per_step) else 0.0
                done = round_index == len(self.chosen)
                lines.append(
                    f"[STEP] round={round_index} agent={agent} action={action!r} "
                    f"reward={reward:.2f} done={str(done).lower()}"
                )
        return lines


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    threading.Thread(target=_serve_health, daemon=True).start()
    time.sleep(1.5)  # let the health port bind before anything probes it

    exit_code = run()

    # Keep the process alive so a Space stays green after the episode.
    if os.getenv("KEEP_ALIVE", "1") == "1":
        threading.Event().wait()
    raise SystemExit(exit_code)
