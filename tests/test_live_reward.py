"""Tests for MarketState snapshot round-tripping and live per-completion reward_env."""

from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "environment"), os.path.join(_ROOT, "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from market_state import MarketState  # noqa: E402
from train import make_reward_functions  # noqa: E402

from coalition_market.config import load_config  # noqa: E402
from coalition_market.prompt import render_observation  # noqa: E402
from coalition_market.runner import InProcessEnvClient, run_episode  # noqa: E402


def test_snapshot_roundtrip_preserves_state():
    m = MarketState(max_rounds=12, seed=42, difficulty=0.0)
    a0, a1 = m.agent_ids[0], m.agent_ids[1]
    # Give a0 a trade and a coalition invite so both dicts are non-empty.
    inv0 = m.inventories[a0]
    good = next(g for g, q in inv0.items() if q > 0)
    ok, _ = m.propose_trade(a0, a1, {good: 1}, {})
    assert ok
    ok, _ = m.form_coalition(a0, [a1], "test")
    assert ok
    m.advance_round()

    snap = m.to_snapshot()
    restored = MarketState.from_snapshot(snap)

    assert restored.current_round == m.current_round
    assert restored.inventories == m.inventories
    assert restored.goals == m.goals
    assert restored.completed_goals == m.completed_goals
    assert restored.consumed == m.consumed
    assert restored.coalition_membership == m.coalition_membership
    assert set(restored.trades.keys()) == set(m.trades.keys())
    assert set(restored.coalitions.keys()) == set(m.coalitions.keys())
    assert restored.conservation_holds()


def test_live_reward_env_matches_rollout_and_differentiates_completions():
    client = InProcessEnvClient()

    def scripted(obs, round_index):
        return {a: "pass()" for a in obs}

    result = run_episode(
        client,
        scripted,
        seed=0,
        difficulty=0.0,
        max_rounds=3,
        collect_samples=True,
        render_prompt=render_observation,
    )
    samples = result.samples
    assert len(samples) == 12
    assert all(s.get("state_snapshot") for s in samples)

    config = load_config()
    functions = make_reward_functions(config)
    reward_env = next(fn for fn in functions if fn.__name__ == "reward_env")

    # 1. Re-scoring the recorded completion reproduces the exact server reward.
    head = samples[:4]
    live_scores = reward_env(
        [[{"role": "assistant", "content": s["completion"]}] for s in head],
        reward=[s["reward"] for s in head],
        agent_id=[s["agent_id"] for s in head],
        state_snapshot=[s["state_snapshot"] for s in head],
        other_actions=[s["other_actions"] for s in head],
    )
    for got, expected in zip(live_scores, [s["reward"] for s in head], strict=True):
        assert got == pytest.approx(expected)

    # 2. Different completions for the same prompt produce distinct rewards
    #    (non-zero within-group variance for GRPO).
    s0 = samples[0]
    group_completions = [
        [{"role": "assistant", "content": "pass()"}],
        [{"role": "assistant", "content": "build_project()"}],  # illegal on turn 1
    ]
    group_scores = reward_env(
        group_completions,
        reward=[s0["reward"], s0["reward"]],
        agent_id=[s0["agent_id"], s0["agent_id"]],
        state_snapshot=[s0["state_snapshot"], s0["state_snapshot"]],
        other_actions=[s0["other_actions"], s0["other_actions"]],
    )
    assert group_scores[0] == pytest.approx(-0.05)
    assert group_scores[1] == pytest.approx(-0.10)
    assert group_scores[0] != group_scores[1]
