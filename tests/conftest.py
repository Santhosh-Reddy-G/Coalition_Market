"""
conftest.py
-----------
Fixtures: an in-process environment and the shared episode runner.

The suite drives the real FastAPI app rather than calling :class:`MarketState`
directly, and it does so through the same
:func:`coalition_market.runner.run_episode` that the measurement script,
training rollouts and evaluation use.  Both choices are deliberate.

Driving the served path matters because v1's one reward bug that did *not*
bite in production was masked precisely by the server injecting a key the state
object never emitted -- a test that bypassed the server would have reported the
wrong thing.

Sharing the runner matters because v1 had four copies of the episode loop that
counted differently, so the "baseline" and the "result" in its write-up were
not produced by the same code.
"""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (_ROOT, os.path.join(_ROOT, "environment")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from coalition_market.runner import (  # noqa: E402
    EpisodeResult,
    InProcessEnvClient,
    run_episode,
)

__all__ = ["EpisodeResult", "client", "run_episode"]


@pytest.fixture(scope="session")
def env_client() -> InProcessEnvClient:
    return InProcessEnvClient()


@pytest.fixture(scope="session")
def client(env_client: InProcessEnvClient):
    """The raw TestClient, for the few tests that poke an endpoint directly."""
    return env_client._client


@pytest.fixture(name="run_episode")
def run_episode_fixture(env_client: InProcessEnvClient):
    """``run_episode(policy, seed=..., difficulty=...) -> EpisodeResult``."""

    def _run(policy, **kwargs) -> EpisodeResult:
        return run_episode(env_client, policy, **kwargs)

    return _run
