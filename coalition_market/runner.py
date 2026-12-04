"""
runner.py
---------
One episode runner, and one environment client, shared by every caller.

v1 had four separate copies of "loop until done, collect rewards": the test
file, the training notebook's baseline cell, its rollout cell, and
``agent/inference.py``.  They differed in ways that mattered -- the notebook's
baseline counted ``sum(resp["rewards"].values())`` while the runner summed
per-agent totals, and only one of them read ``episode_summary`` at all -- so
the "baseline" and the "result" in the write-up were not produced by the same
code.  Numbers that are meant to be compared have to come from one loop.

:class:`EnvClient` abstracts over *where* the environment is, so the same
runner drives an in-process FastAPI app (tests, CI, local measurement) and the
deployed Hugging Face Space (training rollouts, evaluation).  Nothing else in
the project needs to know the difference.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "EnvClient",
    "EpisodeResult",
    "HttpEnvClient",
    "InProcessEnvClient",
    "Policy",
    "run_episode",
]


class Policy(Protocol):
    """Anything that turns observations into one action string per agent."""

    def __call__(
        self, observations: Mapping[str, dict], round_index: int
    ) -> dict[str, str]: ...


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


class EnvClient(Protocol):
    def reset(self, body: dict) -> dict: ...
    def step(self, body: dict) -> dict: ...
    def close(self, body: dict) -> dict: ...
    def health(self) -> dict: ...


class HttpEnvClient:
    """Talks to a deployed environment server over HTTP."""

    def __init__(self, base_url: str, timeout: float = 30.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        last: Exception | None = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                f"{self.base_url}{path}",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                # A 4xx is our fault and will not improve on retry.
                detail = exc.read().decode(errors="replace")
                raise RuntimeError(f"HTTP {exc.code} from {path}: {detail}") from exc
            except Exception as exc:  # transient: a sleeping Space, a dropped socket
                last = exc
                if attempt == self.retries - 1:
                    break
        raise RuntimeError(f"{path} unreachable after {self.retries} attempts: {last}")

    def health(self) -> dict:
        """Read ``/health``.

        Callers use this to check the *version* before collecting data: a
        pre-fix server accepts a request naming a ``difficulty`` it does not
        implement and answers as though it had, so "is it reachable?" is not
        the same question as "is it the environment I think it is?".
        """
        request = urllib.request.Request(f"{self.base_url}/health", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except Exception as exc:
            raise RuntimeError(f"/health unreachable at {self.base_url}: {exc}") from exc

    def reset(self, body: dict) -> dict:
        return self._post("/reset", body)

    def step(self, body: dict) -> dict:
        return self._post("/step", body)

    def close(self, body: dict) -> dict:
        try:
            return self._post("/close", body)
        except Exception:
            return {"closed": False}

    def snapshot(self, session_id: str) -> dict | None:
        request = urllib.request.Request(
            f"{self.base_url}/snapshot/{session_id}", method="GET"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except Exception:
            return None


class InProcessEnvClient:
    """Drives the FastAPI app in this process, with no network at all.

    Used by the tests and by ``scripts/measure_exploits.py`` so that CI needs
    no running server, and so the measured numbers come from the code in the
    working tree rather than from whatever is currently deployed.
    """

    def __init__(self, app: Any = None):
        from fastapi.testclient import TestClient

        if app is None:
            import server as server_module  # local import: needs sys.path set up

            app = server_module.app
        self._client = TestClient(app)

    def reset(self, body: dict) -> dict:
        return self._client.post("/reset", json=body).json()

    def step(self, body: dict) -> dict:
        return self._client.post("/step", json=body).json()

    def close(self, body: dict) -> dict:
        return self._client.post("/close", json=body).json()

    def snapshot(self, session_id: str) -> dict | None:
        import server as server_module

        market = server_module.SESSIONS.get(session_id)
        return market.to_snapshot() if market is not None else None

    def health(self) -> dict:
        return self._client.get("/health").json()


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class EpisodeResult:
    """Everything any caller needs from one episode.

    ``completions`` is the headline, not ``total_reward``: v1 reported reward
    as the result and reward was the thing that got gamed.  ``action_types``
    and ``invalid_actions`` are here because the question "did the model learn
    to negotiate, or to emit one valid-looking verb?" is answered by the action
    distribution and by nothing else.
    """

    seed: int
    difficulty: float
    total_reward: float
    per_agent_reward: dict[str, float]
    completions: int
    max_completable: int
    trades_proposed: int
    trades_completed: int
    coalitions_activated: int
    betrayals: int
    rounds: int
    done_reason: str
    conservation_held: bool
    invalid_actions: int
    total_actions: int
    action_types: dict[str, int] = field(default_factory=dict)
    #: ``(prompt_observation, action, reward)`` per agent-step, for GRPO rollouts.
    samples: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    @property
    def completion_rate(self) -> float:
        """Against the provable maximum, not the agent count.

        On a contested instance four of four is impossible, and grading against
        it understates a perfect run.
        """
        return self.completions / max(self.max_completable, 1)

    @property
    def invalid_action_rate(self) -> float:
        return self.invalid_actions / max(self.total_actions, 1)

    def as_row(self) -> dict:
        return {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "total_reward": round(self.total_reward, 4),
            "completions": self.completions,
            "max_completable": self.max_completable,
            "completion_rate": round(self.completion_rate, 4),
            "trades_completed": self.trades_completed,
            "coalitions_activated": self.coalitions_activated,
            "betrayals": self.betrayals,
            "rounds": self.rounds,
            "done_reason": self.done_reason,
            "invalid_action_rate": round(self.invalid_action_rate, 4),
            "conservation_held": self.conservation_held,
            "action_types": dict(self.action_types),
        }


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def run_episode(
    client: EnvClient,
    policy: Policy | Callable[[dict], Policy],
    *,
    seed: int = 0,
    difficulty: float = 0.5,
    max_rounds: int = 12,
    want_completable: int | None = None,
    collect_samples: bool = False,
    render_prompt: Callable[[Mapping[str, object], str], str] | None = None,
) -> EpisodeResult:
    """Play one episode and return everything measurable about it.

    ``policy`` may be a plain callable, or a factory marked with
    ``_needs_instance = True``, in which case it is called with the instance
    dict from ``/reset`` first.  That is how the oracle policy gets the
    solvability certificate it executes.

    With ``collect_samples=True`` each agent-step is recorded as
    ``(prompt, completion, reward)``, which is the GRPO training dataset. The
    prompt is rendered by ``render_prompt`` -- passed in rather than imported
    so this module stays independent of the prompt, while training and
    inference share one renderer.
    """
    body: dict[str, Any] = {
        "seed": seed,
        "max_rounds": max_rounds,
        "difficulty": difficulty,
    }
    if want_completable is not None:
        body["want_completable"] = want_completable

    reset = client.reset(body)
    if "session_id" not in reset:
        raise RuntimeError(f"/reset refused {body}: {reset}")

    session_id = reset["session_id"]
    observations = reset["observations"]
    agent_ids = reset.get("agent_ids") or sorted(observations)
    instance = reset.get("info", {}).get("instance", {})

    if getattr(policy, "_needs_instance", False):
        policy = policy(instance)  # type: ignore[operator, misc]

    per_agent = {a: 0.0 for a in agent_ids}
    action_types: dict[str, int] = {}
    samples: list = []
    invalid = 0
    total_actions = 0
    conservation_held = True
    round_index = 0
    response: dict = {}

    try:
        done = False
        snap_fn = getattr(client, "snapshot", None)
        while not done:
            prompts = (
                {a: render_prompt(observations[a], a) for a in agent_ids}
                if collect_samples and render_prompt
                else {}
            )
            pre_snapshot = (
                snap_fn(session_id)
                if (collect_samples and snap_fn is not None)
                else None
            )
            pre_snapshot_json = (
                json.dumps(pre_snapshot) if pre_snapshot is not None else ""
            )
            actions = policy(observations, round_index)
            response = client.step(
                {"session_id": session_id, "agent_actions": actions}
            )
            if "rewards" not in response:
                raise RuntimeError(f"/step failed at round {round_index}: {response}")

            for agent in agent_ids:
                reward = response["rewards"][agent]
                per_agent[agent] += reward
                result = response["info"]["action_results"][agent]
                kind = result["action_type"]
                action_types[kind] = action_types.get(kind, 0) + 1
                total_actions += 1
                if not result["success"]:
                    invalid += 1
                if collect_samples and prompts:
                    others = {
                        a: actions.get(a, "pass()")
                        for a in agent_ids
                        if a != agent
                    }
                    samples.append(
                        {
                            "prompt": prompts[agent],
                            "completion": actions.get(agent, "pass()"),
                            "reward": float(reward),
                            "action_type": kind,
                            "accepted": bool(result["success"]),
                            "agent_id": agent,
                            "state_snapshot": pre_snapshot_json,
                            "other_actions": json.dumps(others),
                        }
                    )

            conservation_held &= bool(
                response["info"].get("conservation_holds", True)
            )
            observations = response["observations"]
            done = response["done"]
            round_index += 1

        summary = response["info"].get("episode_summary", {})
    finally:
        client.close({"session_id": session_id})

    return EpisodeResult(
        seed=seed,
        difficulty=difficulty,
        total_reward=round(sum(per_agent.values()), 6),
        per_agent_reward={k: round(v, 6) for k, v in per_agent.items()},
        completions=summary.get("total_completions", 0),
        # The pre-fix server did not report this; the agent count is the only
        # sensible fallback and keeps the before/after comparison runnable.
        max_completable=summary.get("max_completable", len(agent_ids)),
        trades_proposed=summary.get("trades_proposed", 0),
        trades_completed=summary.get("trades_completed", 0),
        coalitions_activated=summary.get("coalitions_activated", 0),
        betrayals=summary.get("betrayals", 0),
        rounds=summary.get("rounds_played", round_index),
        done_reason=summary.get("done_reason", "unknown"),
        conservation_held=conservation_held and summary.get("conservation_holds", True),
        invalid_actions=invalid,
        total_actions=total_actions,
        action_types=action_types,
        samples=samples,
        summary=summary,
    )
