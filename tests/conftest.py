"""
conftest.py
-----------
Shared fixtures: an in-process environment server and an episode runner.

The suite drives the real FastAPI app through ``TestClient`` rather than
calling :class:`MarketState` directly.  That matters: v1's one reward bug that
did *not* bite in production was masked precisely because the server injected a
key the state object never emitted, so a test that bypassed the server would
have reported the wrong thing.  Testing the served path tests what agents see.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (_ROOT, os.path.join(_ROOT, "environment")):
    if path not in sys.path:
        sys.path.insert(0, path)

import server as server_module  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

Policy = Callable[[Mapping[str, dict], int], dict[str, str]]


@dataclass
class EpisodeResult:
    """Everything a test or an eval run needs from one episode."""

    seed: int
    difficulty: float
    total_reward: float
    per_agent_reward: dict[str, float]
    completions: int
    max_completable: int
    trades_completed: int
    coalitions_activated: int
    betrayals: int
    rounds: int
    done_reason: str
    conservation_held: bool
    invalid_actions: int
    action_types: dict[str, int] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)

    @property
    def completion_rate(self) -> float:
        return self.completions / max(self.max_completable, 1)


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(server_module.app) as c:
        yield c


@pytest.fixture
def run_episode(client: TestClient):
    """Return a callable that plays one episode with the given policy."""

    def _run(
        policy_factory: Callable[[dict], Policy] | Policy,
        *,
        seed: int = 0,
        difficulty: float = 0.5,
        max_rounds: int = 12,
        want_completable: int | None = None,
    ) -> EpisodeResult:
        body = {"seed": seed, "max_rounds": max_rounds, "difficulty": difficulty}
        if want_completable is not None:
            body["want_completable"] = want_completable
        reset = client.post("/reset", json=body).json()
        session_id = reset["session_id"]
        observations = reset["observations"]
        instance = reset["info"]["instance"]

        policy = (
            policy_factory(instance)
            if _wants_instance(policy_factory)
            else policy_factory
        )

        agent_ids = reset["agent_ids"]
        per_agent = {a: 0.0 for a in agent_ids}
        action_types: dict[str, int] = {}
        invalid = 0
        conservation_held = True
        round_index = 0
        response: dict = {}

        try:
            done = False
            while not done:
                actions = policy(observations, round_index)
                response = client.post(
                    "/step",
                    json={"session_id": session_id, "agent_actions": actions},
                ).json()
                for a in agent_ids:
                    per_agent[a] += response["rewards"][a]
                    result = response["info"]["action_results"][a]
                    action_types[result["action_type"]] = (
                        action_types.get(result["action_type"], 0) + 1
                    )
                    if not result["success"]:
                        invalid += 1
                conservation_held &= bool(response["info"]["conservation_holds"])
                observations = response["observations"]
                done = response["done"]
                round_index += 1
            summary = response["info"]["episode_summary"]
        finally:
            client.post("/close", json={"session_id": session_id})

        return EpisodeResult(
            seed=seed,
            difficulty=difficulty,
            total_reward=round(sum(per_agent.values()), 6),
            per_agent_reward={k: round(v, 6) for k, v in per_agent.items()},
            completions=summary["total_completions"],
            max_completable=summary["max_completable"],
            trades_completed=summary["trades_completed"],
            coalitions_activated=summary["coalitions_activated"],
            betrayals=summary["betrayals"],
            rounds=summary["rounds_played"],
            done_reason=summary["done_reason"],
            conservation_held=conservation_held and summary["conservation_holds"],
            invalid_actions=invalid,
            action_types=action_types,
            summary=summary,
        )

    return _run


def _wants_instance(obj: object) -> bool:
    """True when the factory needs the instance dict to build its policy."""
    return getattr(obj, "_needs_instance", False)


def needs_instance(fn):
    """Mark a policy factory as requiring the instance dict."""
    fn._needs_instance = True
    return fn
