"""
instance.py
-----------
Seeded, solvability-verified instance generation for the Coalition Market.

Why this file exists
--------------------
The original environment hard-coded ``STARTING_INVENTORIES`` and
``GOAL_ASSIGNMENTS`` as module constants and accepted a ``seed`` it never
used.  Every episode was therefore the *same* episode, which means:

* there is no held-out condition, so no generalisation claim is possible;
* the scenario happened to be globally infeasible (Water supply 3 vs demand
  5, Clay 3 vs 4), so "4/4 goals completed" was an unreachable axis;
* two of the six construction projects were never assigned to anybody.

This module replaces that with a generator that is deterministic in
``(seed, difficulty, n_agents)`` and that *proves* how many agents can
finish before it hands the instance back.

The feasibility criterion
-------------------------
Goods are fungible and an agent may gift goods to any other agent
(``propose_trade(X, {Good: n}, {})`` with an empty ask), so **any**
redistribution of the total pool is reachable through a finite sequence of
legal actions.  A set of agents ``S`` can therefore all complete their
projects if and only if the market holds enough of every good for them:

    for every good g:   supply[g]  >=  sum over a in S of requirements[a][g]

That makes ``max_completable`` exactly

    max { |S| : S subset of agents, supply dominates demand(S) }

which we compute by exhaustive search over subsets.  It is a provable
property of the instance rather than an empirical observation, and the
winning set that achieves it comes back with the instance as a
``certificate``: a concrete list of transfers an oracle policy can execute
to realise it.  That certificate is what lets the exploit regression suite
compare "playing the game well" against degenerate policies on *any* seed.

Difficulty
----------
``difficulty`` runs from 0.0 to 1.0 and controls scarcity:

* ``0.0`` — abundant.  Every agent can finish, with slack left over for
  genuine (non-forced) trading.
* ``0.5`` — contested.  Roughly half the agents can finish; the rest must
  lose, so cooperation is not automatically aligned with self-interest.
* ``1.0`` — zero-sum.  Only one agent can finish.  The socially optimal
  outcome requires the others to sacrifice their own goals.

Reporting behaviour across that axis is the interesting experiment: it is
the difference between "my agents traded" and "here is how cooperation
degrades as the resource pool tightens".
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

__all__ = [
    "ALL_GOODS",
    "CONSTRUCTION_GOALS",
    "DEFAULT_AGENT_IDS",
    "Instance",
    "Transfer",
    "generate_instance",
    "feasible_for",
    "max_completable_set",
]


# ---------------------------------------------------------------------------
# Static world definition
# ---------------------------------------------------------------------------

ALL_GOODS: tuple[str, ...] = ("Iron", "Coal", "Stone", "Water", "Wood", "Clay")

DEFAULT_AGENT_IDS: tuple[str, ...] = ("A", "B", "C", "D")

#: Every project in the catalogue is assignable.  The original code only ever
#: used four of these six, leaving ``Iron Forge`` and ``Dam`` as dead code.
CONSTRUCTION_GOALS: dict[str, dict[str, int]] = {
    "Steel Mill": {"Iron": 3, "Coal": 2, "Stone": 1},
    "Aqueduct": {"Stone": 3, "Water": 3, "Wood": 1},
    "Lumber Yard": {"Wood": 4, "Iron": 1, "Clay": 1},
    "Clay Works": {"Clay": 3, "Water": 2, "Coal": 1},
    "Iron Forge": {"Iron": 4, "Coal": 2, "Clay": 1},
    "Dam": {"Stone": 4, "Water": 2, "Wood": 2},
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Transfer:
    """One leg of the certificate: ``giver`` hands ``goods`` to ``taker``.

    Transfers are expressed as gifts because a gift is always legal for a
    holder and never depends on what the receiver can pay.  The oracle policy
    renders each one as a single action::

        propose_trade(<taker>, {Good: qty, ...}, {})

    issued by ``giver``, followed by one ``accept_trade`` from ``taker``.

    Legs are grouped **per (giver, taker) pair**, not per good, and that is a
    load-bearing detail rather than tidiness: an agent takes one action per
    round, so a receiver that needs five separate gifts spends five rounds in
    its inbox and the offers at the back of the queue time out before it gets
    to them.  One bundle per donor caps a receiver's inbox at ``n - 1``.
    """

    giver: str
    taker: str
    #: Immutable so the leg can live in a set; use :meth:`goods_dict` to read it.
    goods: tuple[tuple[str, int], ...]

    def goods_dict(self) -> dict[str, int]:
        return dict(self.goods)

    @property
    def total_units(self) -> int:
        return sum(q for _, q in self.goods)


@dataclass(frozen=True)
class Instance:
    """A fully specified, verified episode setup."""

    seed: int
    difficulty: float
    agent_ids: tuple[str, ...]
    goals: dict[str, str]
    inventories: dict[str, dict[str, int]]
    #: Largest number of agents that can complete simultaneously.  Proven, not estimated.
    max_completable: int
    #: One witness set achieving ``max_completable``.
    winning_set: tuple[str, ...]
    #: Transfers that move the market from ``inventories`` to a state where
    #: every agent in ``winning_set`` can build.
    certificate: tuple[Transfer, ...] = field(default=())

    # -- derived views ----------------------------------------------------

    def requirements(self, agent_id: str) -> dict[str, int]:
        return dict(CONSTRUCTION_GOALS[self.goals[agent_id]])

    def missing_at_start(self, agent_id: str) -> dict[str, int]:
        """What ``agent_id`` is short of before any trading.

        Non-empty for every agent in every generated instance: that is one of
        the generator's guarantees, and it is what makes trading mandatory
        rather than incidental.
        """
        inventory = self.inventories[agent_id]
        return {
            g: q - inventory.get(g, 0)
            for g, q in self.requirements(agent_id).items()
            if q > inventory.get(g, 0)
        }

    def supply(self) -> dict[str, int]:
        return {
            g: sum(self.inventories[a].get(g, 0) for a in self.agent_ids)
            for g in ALL_GOODS
        }

    def demand(self, agents: Sequence[str] | None = None) -> dict[str, int]:
        agents = self.agent_ids if agents is None else agents
        out = {g: 0 for g in ALL_GOODS}
        for a in agents:
            for g, q in self.requirements(a).items():
                out[g] += q
        return out

    def as_dict(self) -> dict:
        """Serialisable form, for run records and `/reset` debug payloads."""
        return {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "agent_ids": list(self.agent_ids),
            "goals": dict(self.goals),
            "inventories": {a: dict(v) for a, v in self.inventories.items()},
            "max_completable": self.max_completable,
            "winning_set": list(self.winning_set),
            "supply": self.supply(),
            "demand": self.demand(),
            "certificate": [
                {"giver": t.giver, "taker": t.taker, "goods": t.goods_dict()}
                for t in self.certificate
            ],
        }


# ---------------------------------------------------------------------------
# Feasibility
# ---------------------------------------------------------------------------


def feasible_for(
    supply: Mapping[str, int],
    requirements: Mapping[str, Mapping[str, int]],
    agents: Sequence[str],
) -> bool:
    """Can every agent in ``agents`` complete, given the whole market pool?

    True exactly when the pool dominates their combined requirements.  See the
    module docstring for why domination is sufficient as well as necessary.
    """
    need: dict[str, int] = {}
    for a in agents:
        for g, q in requirements[a].items():
            need[g] = need.get(g, 0) + q
    return all(supply.get(g, 0) >= q for g, q in need.items())


def max_completable_set(
    supply: Mapping[str, int],
    requirements: Mapping[str, Mapping[str, int]],
    agent_ids: Sequence[str],
) -> tuple[int, tuple[str, ...]]:
    """Return ``(k, witness)`` for the largest simultaneously completable set.

    Exhaustive over subsets, which is 2**n work.  n is 4 by default and the
    generator caps it at 10, so this stays trivial; the explicit search is
    worth more than a clever bound because it is obviously correct.
    """
    n = len(agent_ids)
    for size in range(n, 0, -1):
        for subset in combinations(agent_ids, size):
            if feasible_for(supply, requirements, subset):
                return size, tuple(subset)
    return 0, ()


# ---------------------------------------------------------------------------
# Certificate construction
# ---------------------------------------------------------------------------


def _build_certificate(
    inventories: Mapping[str, Mapping[str, int]],
    requirements: Mapping[str, Mapping[str, int]],
    agent_ids: Sequence[str],
    winning_set: Sequence[str],
) -> tuple[Transfer, ...]:
    """Greedily route spare goods to the agents in ``winning_set``.

    Guaranteed to succeed when ``feasible_for(supply, requirements,
    winning_set)`` holds: the pool dominates the winners' needs, so every
    shortfall has a donor somewhere.  Donors inside the winning set give away
    only what they do not need themselves; donors outside it give away
    everything, because their own goals are unreachable anyway.

    Shortfalls are collected per (donor, receiver) pair and emitted as one
    bundled gift each, so the receiver spends one action per donor rather than
    one per good.
    """
    held = {a: dict(inventories[a]) for a in agent_ids}
    winners = list(winning_set)

    # Goods a winner may not give away, and goods anyone else may.
    reserved = {a: dict(requirements[a]) if a in winners else {} for a in agent_ids}

    # (donor, receiver) -> {good: qty}
    bundles: dict[tuple[str, str], dict[str, int]] = {}

    for taker in winners:
        need = {
            g: q - held[taker].get(g, 0)
            for g, q in requirements[taker].items()
            if q > held[taker].get(g, 0)
        }
        for good, shortfall in need.items():
            # Prefer donors who have no use for the good at all.
            donors = sorted(
                (a for a in agent_ids if a != taker),
                key=lambda a: (a in winners, reserved[a].get(good, 0), a),
            )
            for donor in donors:
                if shortfall <= 0:
                    break
                spare = held[donor].get(good, 0) - reserved[donor].get(good, 0)
                give = min(max(spare, 0), shortfall)
                if give <= 0:
                    continue
                held[donor][good] -= give
                held[taker][good] = held[taker].get(good, 0) + give
                shortfall -= give
                slot = bundles.setdefault((donor, taker), {})
                slot[good] = slot.get(good, 0) + give
            if shortfall > 0:  # pragma: no cover - guarded by feasible_for
                raise AssertionError(
                    f"certificate failed: {taker} still short {shortfall} {good}"
                )
        # Lock in what the taker now needs so later takers cannot strip it.
        reserved[taker] = dict(requirements[taker])

    return tuple(
        Transfer(giver, taker, tuple(sorted(goods.items())))
        for (giver, taker), goods in bundles.items()
    )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def target_completable(n_agents: int, difficulty: float) -> int:
    """Map ``difficulty`` onto how many agents the instance should allow to win.

    The span ``n-1`` is divided into equal buckets, so for four agents:

    ====================  ==========================
    difficulty            agents that can complete
    ====================  ==========================
    0.00 - 0.16           4  (abundant)
    0.17 - 0.49           3
    0.50 - 0.82           2  (contested)
    0.83 - 1.00           1  (zero-sum)
    ====================  ==========================

    Pass ``want_completable`` to :func:`generate_instance` when you would
    rather name the number directly than reason about the mapping.
    """
    span = n_agents - 1
    return max(1, n_agents - int(difficulty * span + 0.5))


def generate_instance(
    seed: int = 0,
    difficulty: float = 0.5,
    agent_ids: Sequence[str] = DEFAULT_AGENT_IDS,
    *,
    want_completable: int | None = None,
    max_attempts: int = 400,
) -> Instance:
    """Build a verified instance that is deterministic in its arguments.

    Guarantees on the returned instance:

    1. ``max_completable`` equals the target implied by ``difficulty``.
    2. No agent can build on turn one -- every agent is short of at least one
       good, so trading is mandatory rather than incidental.
    3. Every agent holds at least one good, so nobody starts with no moves.
    4. ``certificate`` is a transfer list that actually realises
       ``winning_set``; it is replayed and asserted before returning.
    """
    if not 0.0 <= difficulty <= 1.0:
        raise ValueError(f"difficulty must be in [0.0, 1.0], got {difficulty!r}")
    agent_ids = tuple(agent_ids)
    if not 2 <= len(agent_ids) <= 10:
        raise ValueError(f"need between 2 and 10 agents, got {len(agent_ids)}")

    rng = random.Random(repr((seed, round(difficulty, 6), agent_ids, want_completable)))
    n = len(agent_ids)
    target = (
        target_completable(n, difficulty)
        if want_completable is None
        else want_completable
    )
    if not 1 <= target <= n:
        raise ValueError(f"want_completable must be in 1..{n}, got {want_completable!r}")

    project_names = sorted(CONSTRUCTION_GOALS)

    for _ in range(max_attempts):
        # --- 1. assign projects -----------------------------------------
        if n <= len(project_names):
            chosen = rng.sample(project_names, n)
        else:
            chosen = [rng.choice(project_names) for _ in range(n)]
        goals = dict(zip(agent_ids, chosen, strict=True))
        requirements = {a: dict(CONSTRUCTION_GOALS[goals[a]]) for a in agent_ids}

        # --- 2. size the pool to the target winning set ------------------
        winners = tuple(rng.sample(agent_ids, target))
        pool = {g: 0 for g in ALL_GOODS}
        for a in winners:
            for g, q in requirements[a].items():
                pool[g] += q

        # Slack: extra units that let losers trade meaningfully and keep easy
        # instances from being razor-thin.  Scales down as difficulty rises.
        slack_units = round((1.0 - difficulty) * 2 * n)
        for _ in range(slack_units):
            pool[rng.choice(ALL_GOODS)] += 1

        # --- 3. deal the pool out ----------------------------------------
        inventories = {a: {g: 0 for g in ALL_GOODS} for a in agent_ids}
        for good, qty in pool.items():
            for _ in range(qty):
                inventories[rng.choice(agent_ids)][good] += 1

        # --- 4. nudge toward the structural guarantees -------------------
        # Anyone who could already build has one required unit moved away, so
        # that trading is mandatory for every agent rather than incidental.
        for a in list(agent_ids):
            if all(inventories[a][g] >= q for g, q in requirements[a].items()):
                good = max(requirements[a], key=lambda g: inventories[a][g])
                inventories[a][good] -= 1
                inventories[rng.choice([x for x in agent_ids if x != a])][good] += 1

        # --- 5. verify, do not assume ------------------------------------
        # Every guarantee is re-checked here against the final dealt state;
        # the nudge above is a heuristic and is allowed to fail, in which case
        # the attempt is discarded rather than patched again.
        if any(sum(inv.values()) == 0 for inv in inventories.values()):
            continue  # somebody has nothing to do
        if any(
            all(inventories[a][g] >= q for g, q in requirements[a].items())
            for a in agent_ids
        ):
            continue  # somebody can build without trading

        supply = {g: sum(inventories[a][g] for a in agent_ids) for g in ALL_GOODS}
        k, witness = max_completable_set(supply, requirements, agent_ids)
        if k != target:
            continue

        certificate = _build_certificate(
            inventories, requirements, agent_ids, witness
        )
        _assert_certificate(inventories, requirements, witness, certificate)

        return Instance(
            seed=seed,
            difficulty=difficulty,
            agent_ids=agent_ids,
            goals=goals,
            inventories=inventories,
            max_completable=k,
            winning_set=witness,
            certificate=certificate,
        )

    raise RuntimeError(
        f"could not generate an instance with max_completable=={target} for "
        f"seed={seed} difficulty={difficulty} after {max_attempts} attempts"
    )


def _assert_certificate(
    inventories: Mapping[str, Mapping[str, int]],
    requirements: Mapping[str, Mapping[str, int]],
    winning_set: Sequence[str],
    certificate: Sequence[Transfer],
) -> None:
    """Replay the certificate and check it does what it claims."""
    held = {a: dict(v) for a, v in inventories.items()}
    for t in certificate:
        for good, qty in t.goods:
            if held[t.giver].get(good, 0) < qty:
                raise AssertionError(
                    f"certificate illegal: {t.giver} cannot give {qty} {good}"
                )
            held[t.giver][good] -= qty
            held[t.taker][good] = held[t.taker].get(good, 0) + qty
    for a in winning_set:
        short = {
            g: q - held[a].get(g, 0)
            for g, q in requirements[a].items()
            if q > held[a].get(g, 0)
        }
        if short:
            raise AssertionError(f"certificate incomplete: {a} still short {short}")
