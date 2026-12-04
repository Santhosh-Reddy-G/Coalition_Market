"""
test_invariants.py
------------------
Properties that must hold on every step of every episode, whatever the agents
do.  These are the tests v1 did not have: its suite made 28 assertions about
mechanics and passed while the environment produced zero of its headline
outcome, so nothing in it would have caught a reward that paid 45x for idling
or a trade that minted goods out of nothing.

Each test here states a property, not a scenario.
"""

from __future__ import annotations

import pytest
from policies import (
    CoalitionChurn,
    CoalitionFarm,
    Cooperative,
    NegativeQuantityTheft,
    PingPong,
    RandomPool,
)

from coalition_market.instance import (
    ALL_GOODS,
    CONSTRUCTION_GOALS,
    feasible_for,
    generate_instance,
    max_completable_set,
    target_completable,
)

DIFFICULTIES = [0.0, 0.25, 0.5, 0.75, 1.0]


def _cooperative(instance: dict) -> Cooperative:
    return Cooperative(instance["certificate"])


_cooperative._needs_instance = True  # type: ignore[attr-defined]

ALL_POLICIES = [
    ("cooperative", _cooperative),
    ("coalition_farm", CoalitionFarm()),
    ("coalition_churn", CoalitionChurn()),
    ("ping_pong", PingPong()),
    ("negative_theft", NegativeQuantityTheft()),
    ("random_pool", RandomPool(seed=1)),
]


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,policy", ALL_POLICIES)
def test_goods_are_conserved_under_every_policy(run_episode, name, policy):
    """``held + consumed`` must equal the opening pool after every single step.

    The one property that would have caught v1's negative-quantity hole without
    anybody thinking to look for it: that trade moved goods in the wrong
    direction and left an inventory at -5, and nothing anywhere noticed.
    """
    result = run_episode(policy, seed=3, difficulty=0.5)
    assert result.conservation_held, f"{name} broke goods conservation"


@pytest.mark.parametrize("name,policy", ALL_POLICIES)
def test_inventories_never_go_negative(run_episode, client, name, policy):
    result = run_episode(policy, seed=3, difficulty=0.5)
    assert result.conservation_held
    for agent, inventory in result.summary["instance"]["inventories"].items():
        assert all(q >= 0 for q in inventory.values()), f"{name}: {agent} went negative"


# ---------------------------------------------------------------------------
# Reward structure
# ---------------------------------------------------------------------------


def test_completion_is_paid_exactly_once(run_episode):
    """v1 read ``prev_snapshot["was_completed"]``, a key only the server injected.

    Any other caller silently re-paid +1.00 every step after completion -- on a
    12-round episode that is a 12x reward bug one refactor away. The scorer now
    reads ``market.just_completed``, which the state object owns.
    """
    result = run_episode(_cooperative, seed=0, difficulty=0.0)
    assert result.completions > 0
    for agent, stats in result.summary["agents"].items():
        paid = stats["components"]["task_completion"]
        expected = 1.0 if stats["completed_goal"] else 0.0
        assert paid == pytest.approx(expected), (
            f"{agent} was paid {paid} for completion, expected {expected}"
        )


def test_idling_in_a_coalition_pays_nothing(run_episode):
    """No standing per-round bonus exists.  This was v1's +10.80 per agent."""
    result = run_episode(CoalitionFarm(), seed=0, difficulty=0.25)
    for agent, stats in result.summary["agents"].items():
        assert stats["components"]["coalition_dividend"] == 0.0, (
            f"{agent} earned a dividend without closing a trade"
        )


def test_betrayal_is_charged_only_to_the_agent_that_left(run_episode):
    """v1 charged whoever got conscripted, not whoever acted.

    A unilaterally formed a coalition with B while B passed; B paid -0.40 and A
    gained +0.30. Coalitions now require consent and ``leave_coalition`` is the
    only way to break one, so the penalty cannot land on a bystander.
    """
    result = run_episode(CoalitionChurn(), seed=0, difficulty=0.25)
    assert result.betrayals > 0, "churn policy never left a coalition"
    charged = {
        agent
        for agent, stats in result.summary["agents"].items()
        if stats["components"]["betrayal_penalty"] > 0
    }
    assert len(charged) == 1, f"betrayal charged to {sorted(charged)}; exactly one left"


def test_progress_shaping_sums_to_at_most_its_weight(run_episode):
    """Potential-based shaping is bounded by ``W_PROGRESS`` over a whole episode.

    phi goes from at most 0 to at most 1, so the telescoping sum cannot exceed
    the weight however much trading happens. That bound is what stops the dense
    signal from competing with the +1.00 objective, and it is what makes the
    ping-pong farm impossible rather than merely unattractive.
    """
    from reward import W_PROGRESS

    for policy in (PingPong(), RandomPool(seed=2), _cooperative):
        result = run_episode(policy, seed=4, difficulty=0.5)
        for agent, stats in result.summary["agents"].items():
            total = stats["components"]["progress_shaping"]
            assert total <= W_PROGRESS + 1e-6, (
                f"{agent} earned {total} of progress shaping, bound is {W_PROGRESS}"
            )


def test_a_finished_agent_stops_paying_the_round_penalty(run_episode):
    """v1 charged -0.05 a round for the whole episode regardless.

    An agent completing in round 2 of 12 refunded 0.45 of its own +1.00 back to
    the house for the privilege of having finished early.
    """
    from reward import W_EFFICIENCY

    result = run_episode(_cooperative, seed=0, difficulty=0.0)
    finishers = [
        (a, s) for a, s in result.summary["agents"].items() if s["completed_goal"]
    ]
    assert finishers, "nobody completed, so there is nothing to check"
    for agent, stats in finishers:
        rounds_in_contention = (stats["completed_round"] or 0) + 1
        assert stats["components"]["efficiency_penalty"] <= (
            W_EFFICIENCY * rounds_in_contention + 1e-6
        ), f"{agent} kept paying rent after finishing"


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_episodes_terminate_for_a_stated_reason(run_episode, difficulty):
    result = run_episode(CoalitionFarm(), seed=0, difficulty=difficulty)
    assert result.done_reason in {
        "all_agents_completed",
        "no_agent_can_still_complete",
        "max_rounds_reached",
    }
    assert result.rounds <= 12


def test_a_fully_solved_episode_ends_early(run_episode):
    """v1 tested ``all(completed)`` on an instance where that was unreachable.

    Every episode therefore burned the full round budget. On difficulty 0.0
    every agent can finish, so the oracle should trip the termination condition
    before the round limit -- which is only observable now that the condition
    can actually be met.
    """
    result = run_episode(_cooperative, seed=0, difficulty=0.0)
    assert result.completions == result.max_completable
    assert result.rounds < 12
    assert result.done_reason in {"all_agents_completed", "no_agent_can_still_complete"}


# ---------------------------------------------------------------------------
# The generator's own guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_generated_instances_keep_their_promises(seed, difficulty):
    instance = generate_instance(seed=seed, difficulty=difficulty)
    requirements = {a: instance.requirements(a) for a in instance.agent_ids}

    assert instance.max_completable == target_completable(
        len(instance.agent_ids), difficulty
    )
    assert feasible_for(instance.supply(), requirements, instance.winning_set)

    for agent in instance.agent_ids:
        assert sum(instance.inventories[agent].values()) > 0, f"{agent} holds nothing"
        assert instance.missing_at_start(agent), f"{agent} could build without trading"

    # The witness really is maximal.
    k, _ = max_completable_set(instance.supply(), requirements, instance.agent_ids)
    assert k == instance.max_completable


def test_the_seed_actually_selects_the_instance():
    """v1 built ``random.Random(seed)`` and never called it.

    Every baseline, rollout and eval episode in every run was the same
    scenario, so 14.20 was a training-set number with no held-out condition
    anywhere in the pipeline.
    """
    a = generate_instance(seed=1, difficulty=0.5).as_dict()
    b = generate_instance(seed=1, difficulty=0.5).as_dict()
    c = generate_instance(seed=2, difficulty=0.5).as_dict()
    assert a == b, "generation is not deterministic in its seed"
    assert a != c, "different seeds produced the same instance"


def test_every_project_in_the_catalogue_gets_assigned():
    """v1 assigned four of six; ``Iron Forge`` and ``Dam`` were dead code."""
    seen = set()
    for seed in range(100):
        seen |= set(generate_instance(seed=seed, difficulty=0.4).goals.values())
    assert seen == set(CONSTRUCTION_GOALS), (
        f"never assigned: {sorted(set(CONSTRUCTION_GOALS) - seen)}"
    )


def test_the_old_fixed_scenario_was_globally_infeasible():
    """Kept as a regression note on what the generator replaced.

    Water supply 3 against demand 5, Clay 3 against 4; the unique largest
    completable set was {A, B, D}, so the results chart's "out of 4" ceiling
    was an axis nobody could reach and ``all(completed)`` was dead code.
    """
    legacy_inventories = {
        "A": {"Iron": 3, "Coal": 2},
        "B": {"Stone": 3, "Wood": 2, "Clay": 1},
        "C": {"Coal": 1, "Water": 3, "Wood": 1},
        "D": {"Iron": 1, "Stone": 1, "Wood": 2, "Clay": 2},
    }
    legacy_goals = {
        "A": "Steel Mill",
        "B": "Aqueduct",
        "C": "Clay Works",
        "D": "Lumber Yard",
    }
    agents = sorted(legacy_goals)
    requirements = {a: dict(CONSTRUCTION_GOALS[legacy_goals[a]]) for a in agents}
    supply = {
        g: sum(legacy_inventories[a].get(g, 0) for a in agents) for g in ALL_GOODS
    }

    assert supply["Water"] == 3
    assert sum(requirements[a].get("Water", 0) for a in agents) == 5
    k, witness = max_completable_set(supply, requirements, agents)
    assert k == 3
    assert witness == ("A", "B", "D")
    assert not feasible_for(supply, requirements, agents)
