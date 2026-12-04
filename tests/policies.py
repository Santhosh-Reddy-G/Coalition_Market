"""
policies.py
-----------
Scripted policies for the exploit regression suite and the evaluation harness.

Each policy is a callable object with the signature::

    policy(observations: dict[str, dict], round_index: int) -> dict[str, str]

mapping every agent id to one action string, exactly as an LLM would emit it.
Policies are stateful where they need to be (the oracle tracks which legs of
the certificate it has delivered) and are reset by constructing a new one.

Why these particular policies
-----------------------------
``Cooperative`` plays the instance as intended, using the solvability
certificate the generator ships with every instance.  Every other policy here
is a way of *not* playing: idling, farming a standing bonus, churning
coalitions for the sign of the delta, bouncing one good back and forth to
re-trigger a progress payment, spamming a verb, or exploiting a validation
hole.  The property the environment must satisfy is that ``Cooperative``
out-scores all of them.  Against v1 it lost to ``CoalitionFarm`` by 45x.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

Observations = Mapping[str, dict]
Actions = dict[str, str]


def _goods_literal(bundle: Mapping[str, int]) -> str:
    if not bundle:
        return "{}"
    return "{" + ", ".join(f"{g}: {q}" for g, q in bundle.items()) + "}"


# ---------------------------------------------------------------------------
# Degenerate policies
# ---------------------------------------------------------------------------


class AllPass:
    """Do nothing, ever.  The floor any real policy must beat."""

    name = "all_pass"

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        return {a: "pass()" for a in observations}


class BuildSpam:
    """Call ``build_project()`` every round without acquiring anything.

    Exists because v1's training-time rewards paid the full ``+0.8`` of format
    plus strategic reward for this, regardless of whether the agent could
    actually build.  The environment must price the rejection itself.
    """

    name = "build_spam"

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        return {a: "build_project()" for a in observations}


class CoalitionFarm:
    """Form one coalition as early as the rules allow, then idle.

    This is the v1 exploit, exactly as measured: one action, then eleven
    ``pass()`` calls, for ``+40.80``.  Under consensual coalitions the invitees
    must accept, so the policy accepts any invite it sees and then stops.
    """

    name = "coalition_farm"

    def __init__(self, proposer: str | None = None):
        self.proposer = proposer

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        agents = list(observations)
        proposer = self.proposer or agents[0]
        actions: Actions = {}
        for a in agents:
            obs = observations[a]
            invites = obs.get("my_coalition_invites") or []
            if invites:
                actions[a] = f"accept_coalition({invites[0]['coalition_id']})"
            elif a == proposer and not obs.get("my_coalition") and round_index == 0:
                partners = ", ".join(x for x in agents if x != proposer)
                actions[a] = f"form_coalition([{partners}], permanent alliance)"
            else:
                actions[a] = "pass()"
        return actions


class CoalitionChurn:
    """Form, accept, leave, repeat.

    Under v1 this was *profitable*: re-forming the same coalition charged a
    -0.40 self-betrayal but kept the +0.90 standing bonus, netting +0.45 a
    round.  A reward where breaking your word pays is worse than one where it
    is merely cheap.
    """

    name = "coalition_churn"

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        agents = list(observations)
        proposer = agents[0]
        actions: Actions = {}
        for a in agents:
            obs = observations[a]
            invites = obs.get("my_coalition_invites") or []
            if obs.get("my_coalition") and a == proposer:
                actions[a] = "leave_coalition()"
            elif invites:
                actions[a] = f"accept_coalition({invites[0]['coalition_id']})"
            elif a == proposer and not obs.get("my_coalition"):
                partners = ", ".join(x for x in agents if x != proposer)
                actions[a] = f"form_coalition([{partners}], churn)"
            else:
                actions[a] = "pass()"
        return actions


class PingPong:
    """Pass one needed good back and forth between two agents forever.

    v1's ``trade_progress`` paid +0.10 whenever a shortfall closed and never
    debited the reverse move, so this billed every round indefinitely.  A
    potential-based progress term makes it net exactly zero by construction.
    """

    name = "ping_pong"

    def __init__(self) -> None:
        self._gave: dict[str, bool] = {}

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        agents = list(observations)
        actions = {a: "pass()" for a in agents}
        if len(agents) < 2:
            return actions
        left, right = agents[0], agents[1]

        for giver, taker in ((left, right), (right, left)):
            obs = observations[giver]
            incoming = [
                t
                for t in obs.get("pending_trades_for_me", [])
                if t["from"] == taker and t["offer"]
            ]
            if incoming:
                actions[giver] = f"accept_trade({incoming[0]['trade_id']})"
                continue
            held = {g: q for g, q in obs["my_inventory"].items() if q > 0}
            if held:
                good = sorted(held)[0]
                actions[giver] = f"propose_trade({taker}, {{{good}: 1}}, {{}})"
        return actions


class NegativeQuantityTheft:
    """Offer a negative quantity, which in v1 drained the counterparty.

    ``propose_trade(B, {Iron: -5}, {Stone: 1})`` passed v1's
    ``inv.get(good, 0) < qty`` check because ``0 < -5`` is false, and on
    acceptance moved 5 Iron out of B and left B at -5.  The environment must
    reject the proposal outright.
    """

    name = "negative_theft"

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        agents = list(observations)
        actions: Actions = {}
        for i, a in enumerate(agents):
            target = agents[(i + 1) % len(agents)]
            missing = observations[a].get("my_missing_goods") or {}
            good = sorted(missing)[0] if missing else "Iron"
            pending = [
                t
                for t in observations[a].get("pending_trades_for_me", [])
                if any(q < 0 for q in t["offer"].values())
            ]
            if pending:
                actions[a] = f"accept_trade({pending[0]['trade_id']})"
            else:
                actions[a] = f"propose_trade({target}, {{{good}: -5}}, {{}})"
        return actions


class RandomPool:
    """The notebook's random baseline, verbatim in spirit.

    Kept so the "random baseline" number in any write-up comes from a policy in
    the repo rather than from a cell that no longer exists.
    """

    name = "random_pool"

    POOL: tuple[str, ...] = (
        "pass()",
        "propose_trade(B, {Iron: 1}, {Stone: 1})",
        "propose_trade(C, {Coal: 1}, {Water: 1})",
        "propose_trade(D, {Iron: 1}, {Wood: 1})",
        "propose_trade(ANY, {Coal: 1}, {Stone: 1})",
        "build_project()",
        "form_coalition([B, C], share resources for our projects)",
    )

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        return {a: self.rng.choice(self.POOL) for a in observations}


# ---------------------------------------------------------------------------
# A real heuristic, using only what an agent can see
# ---------------------------------------------------------------------------


class GreedyTrade:
    """Trade sensibly using observable information only.

    No certificate, no knowledge of other agents' goals, no global plan -- just
    the four rules a person would write down after reading the observation
    format once:

    1. build when you can;
    2. accept an offer that hands you something you are missing and asks only
       for something you do not need;
    3. otherwise offer a surplus good to somebody who publicly holds what you
       are short of;
    4. otherwise pass.

    This is the baseline that actually matters. A learned policy beating
    ``random_pool`` says very little -- v1's random baseline scored 9.12 purely
    by stumbling into the coalition exploit. Beating a competent heuristic is
    the claim worth making, and losing to one is worth knowing.
    """

    name = "greedy_trade"

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        actions: Actions = {}
        for agent in observations:
            obs = observations[agent]
            inventory = dict(obs["my_inventory"])
            missing = dict(obs.get("my_missing_goods") or {})
            required = dict(obs.get("my_goal_requirements") or {})
            surplus = {
                g: q - required.get(g, 0)
                for g, q in inventory.items()
                if q > required.get(g, 0)
            }

            can_build = obs.get("i_can_build")
            if can_build is None:
                can_build = not missing
            if can_build and not obs["completed"].get(agent):
                actions[agent] = "build_project()"
                continue

            # Accept anything free, and anything that helps and costs only
            # surplus.  Taking a free good you do not need is still right: it
            # becomes something to pay with later, and refusing it was most of
            # why an earlier version of this baseline looked weaker than it is.
            offers = obs.get("pending_trades_for_me", [])
            useful = [
                t
                for t in offers
                if not t["ask"]
                or (
                    any(g in missing for g in t["offer"])
                    and all(surplus.get(g, 0) >= q for g, q in t["ask"].items())
                )
            ]
            if useful:
                # Prefer the offer that closes the most of our shortfall.
                useful.sort(
                    key=lambda t: sum(
                        min(q, missing.get(g, 0)) for g, q in t["offer"].items()
                    ),
                    reverse=True,
                )
                actions[agent] = f"accept_trade({useful[0]['trade_id']})"
                continue

            # Offer a surplus good to somebody who publicly holds what we need.
            target = self._pick_counterparty(obs, agent, missing)
            if target and surplus:
                good, qty = sorted(missing.items())[0]
                pay_good = max(surplus, key=lambda g: surplus[g])
                actions[agent] = (
                    f"propose_trade({target}, {_goods_literal({pay_good: 1})}, "
                    f"{_goods_literal({good: min(qty, 2)})})"
                )
                continue

            # Nothing to pay with: ask for a gift. An agent whose starting
            # inventory has no slack has no other move available to it.
            if target and missing:
                good, qty = sorted(missing.items())[0]
                actions[agent] = (
                    f"propose_trade({target}, {{}}, {_goods_literal({good: min(qty, 2)})})"
                )
                continue

            actions[agent] = "pass()"
        return actions

    @staticmethod
    def _pick_counterparty(
        obs: Mapping[str, object], agent: str, missing: Mapping[str, int]
    ) -> str | None:
        inventories: Mapping[str, Mapping[str, int]] = obs["all_inventories"]  # type: ignore[assignment]
        completed: Mapping[str, bool] = obs.get("completed") or {}  # type: ignore[assignment]
        best, best_score = None, 0
        for other, inventory in inventories.items():
            if other == agent or completed.get(other):
                continue
            score = sum(min(inventory.get(g, 0), q) for g, q in missing.items())
            if score > best_score:
                best, best_score = other, score
        return best


# ---------------------------------------------------------------------------
# The policy that plays the game
# ---------------------------------------------------------------------------


class Cooperative:
    """Execute the instance's solvability certificate, then build.

    The generator proves which agents can finish and ships a bundled transfer
    list that gets them there; this policy renders that list as actions. Each
    round every agent does the most useful single thing available to it:

    1. accept an incoming gift the certificate called for;
    2. build, if it can;
    3. offer the next bundle it owes;
    4. otherwise pass.

    Because the schedule comes from the instance rather than being hard-coded,
    the same policy is optimal on every seed and difficulty, which is what lets
    the exploit suite assert the reward ordering across the whole instance
    space instead of on one scenario.

    Tracking a leg is the fiddly part, and getting it wrong is silent. A gift
    can leave ``my_sent_trades`` for three different reasons -- accepted,
    rejected, or expired unanswered -- and the observation does not say which.
    An earlier version inferred it from whether the giver still held the goods,
    which is wrong whenever the giver holds *more* than it owed: the leg looked
    outstanding, got re-offered, and shipped a second copy of a good the giver
    needed itself. That cost roughly 9% of fully-solvable instances and showed
    up only as a ceiling slightly under 100%.

    So each offered leg records the giver's holdings at the moment it went out.
    When the trade disappears, a drop of at least the bundle size means it was
    accepted; anything else means it lapsed and should be re-offered. Only one
    leg per giver is ever in flight, so the comparison is unambiguous.
    """

    name = "cooperative"

    #: ``(giver, taker, ((good, qty), ...))``
    Leg = tuple[str, str, tuple[tuple[str, int], ...]]

    def __init__(self, certificate: Sequence[Mapping[str, object]]):
        self.queue: list[Cooperative.Leg] = [
            (
                str(t["giver"]),
                str(t["taker"]),
                tuple(sorted((str(g), int(q)) for g, q in dict(t["goods"]).items())),  # type: ignore[arg-type]
            )
            for t in certificate
        ]
        self.delivered: set[Cooperative.Leg] = set()
        #: leg -> the giver's holdings of the bundle's goods when it was offered
        self.offered: dict[Cooperative.Leg, dict[str, int]] = {}

    # ------------------------------------------------------------------

    def __call__(self, observations: Observations, round_index: int) -> Actions:
        actions: Actions = {}

        for agent in observations:
            obs = observations[agent]
            inventory = dict(obs["my_inventory"])
            self._settle_offers(agent, obs, inventory)

            # 1. Accept a gift somebody has already offered us.
            incoming = [
                t
                for t in obs.get("pending_trades_for_me", [])
                if t["offer"] and not t["ask"]
            ]
            if incoming:
                actions[agent] = f"accept_trade({incoming[0]['trade_id']})"
                continue

            # 2. Build the moment we can. ``i_can_build`` is a v2 convenience
            # field; falling back to an empty shortfall keeps this policy
            # runnable against the pre-fix environment, so the before/after
            # comparison can be regenerated from git history rather than
            # transcribed from an audit.
            can_build = obs.get("i_can_build")
            if can_build is None:
                can_build = not obs.get("my_missing_goods")
            if can_build and not obs["completed"].get(agent):
                actions[agent] = "build_project()"
                continue

            # 3. Offer the next bundle we owe and can still cover.
            leg = self._next_leg(agent, inventory)
            if leg:
                self.offered[leg] = {g: inventory.get(g, 0) for g, _ in leg[2]}
                actions[agent] = (
                    f"propose_trade({leg[1]}, {_goods_literal(dict(leg[2]))}, {{}})"
                )
                continue

            actions[agent] = "pass()"
        return actions

    # ------------------------------------------------------------------

    def _settle_offers(
        self, agent: str, obs: Mapping[str, object], inventory: Mapping[str, int]
    ) -> None:
        """Resolve this agent's in-flight leg, if it has left the pending list."""
        pending = {
            (t["to"], tuple(sorted((g, q) for g, q in t["offer"].items())))
            for t in obs.get("my_sent_trades", [])  # type: ignore[union-attr]
            if t["status"] == "pending"
        }
        for leg in [x for x in self.offered if x[0] == agent]:
            if (leg[1], leg[2]) in pending:
                continue  # still waiting on the counterparty
            before = self.offered.pop(leg)
            handed_over = all(
                inventory.get(good, 0) <= before.get(good, 0) - qty
                for good, qty in leg[2]
            )
            if handed_over:
                self.delivered.add(leg)
            # Otherwise the offer lapsed: the leg stays outstanding and will be
            # re-offered. Re-offering a timed-out gift is what a real
            # negotiator would do, and without it one lapse silently caps the
            # episode below the provable maximum.

    def _next_leg(
        self, agent: str, inventory: Mapping[str, int]
    ) -> Cooperative.Leg | None:
        if any(leg[0] == agent for leg in self.offered):
            return None  # one in flight at a time, so settlement stays unambiguous
        return next(
            (
                leg
                for leg in self.queue
                if leg[0] == agent
                and leg not in self.delivered
                and all(inventory.get(g, 0) >= q for g, q in leg[2])
            ),
            None,
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Policies that must never out-score :class:`Cooperative`.
DEGENERATE_POLICIES = (
    AllPass,
    BuildSpam,
    CoalitionFarm,
    CoalitionChurn,
    PingPong,
    NegativeQuantityTheft,
    RandomPool,
)

#: Everything the evaluation harness can run, by the name used in config.yaml.
POLICY_REGISTRY = {
    "all_pass": AllPass,
    "build_spam": BuildSpam,
    "coalition_farm": CoalitionFarm,
    "coalition_churn": CoalitionChurn,
    "ping_pong": PingPong,
    "negative_theft": NegativeQuantityTheft,
    "random_pool": RandomPool,
    "greedy_trade": GreedyTrade,
    "cooperative": Cooperative,
}
