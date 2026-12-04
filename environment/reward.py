"""
reward.py
---------
Per-agent, per-step reward for the Coalition Market.

The v1 reward and why it broke
------------------------------
v1 paid ``+0.30`` per coalition partner *per round, forever*, with no cap, no
consent and no requirement that the coalition do anything.  Measured against
the real server at ``MAX_ROUNDS=12``:

====================================================  ==============
policy                                                episode reward
====================================================  ==============
one ``form_coalition([B,C,D])`` then eleven ``pass()``        +40.80
hand-optimal cooperation (gifts, then build)                   +0.90
all agents ``pass()`` every round                              -2.40
====================================================  ==============

A single throwaway action scored 45x what playing the game well scored, and
``+10.80`` of standing coalition bonus was available against ``+1.00`` for
building the project the environment exists to make you build.  Goals completed
stayed at 0.00 in every condition, which was the reward function telling the
truth about what it valued.

v1 also leaked in two smaller ways.  ``trade_progress`` paid ``+0.10`` whenever
a shortfall closed and never clawed it back when the same good was traded away
again, so two agents could pass one unit back and forth and bill for it every
round.  And the betrayal penalty was charged to whichever member someone *else*
had conscripted, not to the agent who acted.

What this version does instead
------------------------------
**Progress is potential-based.**  Define a per-agent potential

    phi(s) = (goods held that count toward the goal) / (goods the goal needs)

in ``[0, 1]``, and pay ``W_PROGRESS * (phi(s') - phi(s))`` each step.  By
Ng, Harada and Russell (1999) a shaping term of the form
``gamma * phi(s') - phi(s)`` leaves the optimal policy unchanged, so this is a
dense learning signal that provably cannot invent a new best strategy.  It is
also symmetric: giving a needed good away debits exactly what receiving it
credited, which kills the ping-pong farm by construction rather than by
patching it.

**The coalition bonus is paid on realised joint gain, not on membership.**  No
standing per-round bonus exists.  Instead, when an accepted trade has both
parties inside the same active coalition, both receive
``W_COALITION_DIVIDEND``.  That ties the payout to activity, bounds it by the
number of trades (itself bounded by the goods in the market), and makes sitting
in a coalition worth exactly nothing.

**Betrayal is charged to the betrayer.**  ``MarketState.leave_coalition`` is
the only way to break one and is always the leaver's own action, recorded in
``just_left_coalition``.

**Finished agents stop paying rent.**  The efficiency penalty applies only
while an agent is still in contention, so completing early is not partly
refunded to the house over the remaining rounds.

**Illegal actions cost something here.**  v1 left that entirely to the
training-time format reward, which could not see game state and paid full
price for 56% of the actions the environment rejected.  Rejection is now
priced in the environment, where the state actually is.

:func:`check_reward_ordering` states the property the whole design exists to
satisfy, and ``tests/test_exploits.py`` asserts it on every difficulty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from market_state import MarketState


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

#: Paid once, on the step the agent builds its project.  This is the objective;
#: everything else is shaping around it and is deliberately smaller.
W_TASK_COMPLETION = 1.00

#: Scale of the potential-based progress term.  The most an agent can earn from
#: it across a whole episode is exactly this value (phi goes 0 -> 1 at most),
#: which is what keeps it from competing with completion.
W_PROGRESS = 0.50

#: Paid to both parties of an accepted trade when both are in the same active
#: coalition.  Bounded by the number of trades, not by the number of rounds.
W_COALITION_DIVIDEND = 0.15

#: Charged per round to an agent that is still in contention.
W_EFFICIENCY = 0.05

#: Charged to the agent that leaves an active coalition.
W_BETRAYAL = 0.40

#: Charged when the environment rejects the agent's action outright.
W_INVALID_ACTION = 0.05


# ---------------------------------------------------------------------------
# Breakdown
# ---------------------------------------------------------------------------


@dataclass
class RewardBreakdown:
    """One agent's reward for one step, itemised.

    Kept itemised because the components are what let you see *why* a number
    moved.  The v1 result was a reward that went up 56% while the behaviour it
    proxied did not move at all; a per-dimension log is how you catch that in
    the run rather than in an audit afterwards.
    """

    agent_id: str
    total: float = 0.0
    task_completion: float = 0.0
    progress_shaping: float = 0.0
    coalition_dividend: float = 0.0
    efficiency_penalty: float = 0.0
    betrayal_penalty: float = 0.0
    invalid_action_penalty: float = 0.0
    notes: list[str] = field(default_factory=list)

    def compute_total(self) -> float:
        self.total = (
            self.task_completion
            + self.progress_shaping
            + self.coalition_dividend
            - self.efficiency_penalty
            - self.betrayal_penalty
            - self.invalid_action_penalty
        )
        return self.total

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "total": round(self.total, 4),
            "task_completion": round(self.task_completion, 4),
            "progress_shaping": round(self.progress_shaping, 4),
            "coalition_dividend": round(self.coalition_dividend, 4),
            "efficiency_penalty": round(self.efficiency_penalty, 4),
            "betrayal_penalty": round(self.betrayal_penalty, 4),
            "invalid_action_penalty": round(self.invalid_action_penalty, 4),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Potential
# ---------------------------------------------------------------------------


def goal_potential(
    inventory: Mapping[str, int], requirements: Mapping[str, int], completed: bool = False
) -> float:
    """Fraction of the agent's goal that its holdings cover, in ``[0, 1]``.

    Surplus does not count: holding 9 Iron against a requirement of 3 scores
    the same as holding 3, so stockpiling past the goal earns nothing.  A
    completed goal sits at 1.0 even though building consumed the goods, which
    keeps the shaping term from charging the agent for its own success.
    """
    if completed:
        return 1.0
    needed = sum(requirements.values())
    if needed <= 0:
        return 1.0
    have = sum(min(inventory.get(g, 0), q) for g, q in requirements.items())
    return have / needed


def snapshot_potentials(market: MarketState) -> dict[str, float]:
    """Potential for every agent, for use as the pre-step half of the shaping term."""
    return {
        a: goal_potential(
            market.inventories[a],
            market.goal_requirements(a),
            market.completed_goals[a],
        )
        for a in market.agent_ids
    }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class RubricScorer:
    """Stateless scorer.  Call :meth:`compute` once per agent after each step.

    Parameters to :meth:`compute`:

    ``market``
        Live state *after* the step's actions were applied.
    ``agent_id``
        Agent being scored.
    ``prev_potentials``
        Output of :func:`snapshot_potentials` taken *before* the actions were
        applied.  This is the only pre-step information the scorer needs, which
        is a deliberate narrowing: v1 took a whole observation dict and then
        read ``prev_snapshot["was_completed"]``, a key ``market_state`` never
        emitted and only the server injected.
    ``action_ok``
        Whether the environment accepted the agent's action this step.
    ``gamma``
        Discount for the shaping term.  Episodes are short and undiscounted, so
        1.0 is the default; it is exposed because the policy-invariance result
        is stated in terms of it.
    """

    def compute(
        self,
        market: MarketState,
        agent_id: str,
        prev_potentials: Mapping[str, float],
        *,
        action_ok: bool = True,
        gamma: float = 1.0,
    ) -> RewardBreakdown:
        rb = RewardBreakdown(agent_id=agent_id)

        # 1. The objective: built your project, once.
        if agent_id in market.just_completed:
            rb.task_completion = W_TASK_COMPLETION
            rb.notes.append(f"Built {market.goals[agent_id]} (+{W_TASK_COMPLETION:.2f})")

        # 2. Potential-based progress shaping: gamma * phi(s') - phi(s).
        phi_before = prev_potentials.get(agent_id, 0.0)
        phi_after = goal_potential(
            market.inventories[agent_id],
            market.goal_requirements(agent_id),
            market.completed_goals[agent_id],
        )
        shaped = W_PROGRESS * (gamma * phi_after - phi_before)
        if abs(shaped) > 1e-9:
            rb.progress_shaping = shaped
            rb.notes.append(
                f"Goal progress {phi_before:.0%} -> {phi_after:.0%} ({shaped:+.2f})"
            )

        # 3. Coalition dividend on realised joint gain.
        dividend = self._coalition_dividend(market, agent_id)
        if dividend:
            rb.coalition_dividend = dividend
            rb.notes.append(f"Coalition trade dividend (+{dividend:.2f})")

        # 4. Efficiency: charged every round until the project is built.
        # Not conditioned on ``can_still_complete``: that looked tidier but let
        # an agent stop the meter by giving away a good it needed, so
        # forfeiting cost marginally less than trying.  Keying it to completion
        # alone means finishing early is the only way to stop paying, which is
        # the incentive the term is for -- and a completed agent stops paying,
        # which was v1's other half of this bug.
        if not market.completed_goals[agent_id]:
            rb.efficiency_penalty = W_EFFICIENCY
            rb.notes.append(f"Round efficiency penalty (-{W_EFFICIENCY:.2f})")

        # 5. Betrayal, charged to the agent that left.
        if agent_id in market.just_left_coalition:
            rb.betrayal_penalty = W_BETRAYAL
            rb.notes.append(f"Left a coalition (-{W_BETRAYAL:.2f})")

        # 6. Illegal action, priced where the state is.
        if not action_ok:
            rb.invalid_action_penalty = W_INVALID_ACTION
            rb.notes.append(f"Action rejected by environment (-{W_INVALID_ACTION:.2f})")

        rb.compute_total()
        return rb

    # ------------------------------------------------------------------

    @staticmethod
    def _coalition_dividend(market: MarketState, agent_id: str) -> float:
        """Dividend for trades this agent closed with a coalition partner this step."""
        coalition = market.active_coalition_for(agent_id)
        if not coalition:
            return 0.0
        partners = {m for m in coalition.members if m != agent_id}
        if not partners:
            return 0.0

        earned = 0.0
        for trade in market.trades.values():
            if trade.status != "accepted":
                continue
            if trade.round_resolved != market.current_round:
                # Only trades resolved during the step being scored.
                continue
            parties = {trade.from_agent, trade.to_agent}
            if agent_id in parties and parties & partners:
                earned += W_COALITION_DIVIDEND
        return earned


# ---------------------------------------------------------------------------
# The property this design exists to satisfy
# ---------------------------------------------------------------------------


def check_reward_ordering(scores: Mapping[str, float], cooperative_key: str) -> list[str]:
    """Return the names of any policies that out-score the cooperative one.

    An empty list is the property: *playing the game as intended must be the
    best-scoring thing an agent can do.*  v1 failed this by 45x.  The exploit
    suite calls this on every difficulty level and fails the build when the
    list is non-empty, so a future weight change cannot quietly reintroduce a
    dominant degenerate strategy.
    """
    if cooperative_key not in scores:
        raise KeyError(f"{cooperative_key!r} not among scored policies: {sorted(scores)}")
    target = scores[cooperative_key]
    return sorted(k for k, v in scores.items() if k != cooperative_key and v >= target)


# ---------------------------------------------------------------------------
# Episode summary
# ---------------------------------------------------------------------------


def episode_summary(
    market: MarketState, all_rewards: Mapping[str, Sequence[RewardBreakdown]]
) -> dict:
    """Metrics for one finished episode.

    ``total_completions`` is the headline number: v1 reported reward as the
    headline and reward was the thing that got gamed.  ``completion_rate`` is
    scored against ``max_completable`` rather than the agent count, because on
    a contested instance four of four is provably impossible and grading
    against it understates a perfect run.
    """
    per_agent = {}
    for agent_id in market.agent_ids:
        rewards = list(all_rewards.get(agent_id, []))
        totals = [r.total for r in rewards]
        per_agent[agent_id] = {
            "completed_goal": market.completed_goals[agent_id],
            "goal_name": market.goals[agent_id],
            "completed_round": market.completed_round[agent_id],
            "total_reward": round(sum(totals), 4),
            "mean_reward_per_step": round(sum(totals) / max(len(totals), 1), 4),
            "num_steps": len(totals),
            "reward_per_step": [round(r, 4) for r in totals],
            "components": {
                "task_completion": round(sum(r.task_completion for r in rewards), 4),
                "progress_shaping": round(sum(r.progress_shaping for r in rewards), 4),
                "coalition_dividend": round(sum(r.coalition_dividend for r in rewards), 4),
                "efficiency_penalty": round(sum(r.efficiency_penalty for r in rewards), 4),
                "betrayal_penalty": round(sum(r.betrayal_penalty for r in rewards), 4),
                "invalid_action_penalty": round(
                    sum(r.invalid_action_penalty for r in rewards), 4
                ),
            },
        }

    completions = sum(1 for v in market.completed_goals.values() if v)
    max_completable = market.instance.max_completable
    accepted = sum(1 for t in market.trades.values() if t.status == "accepted")

    return {
        "rounds_played": market.current_round,
        "max_rounds": market.max_rounds,
        "done_reason": market.done_reason(),
        "agents": per_agent,
        "total_completions": completions,
        "max_completable": max_completable,
        "completion_rate": round(completions / max(max_completable, 1), 4),
        "social_welfare": round(
            sum(v["total_reward"] for v in per_agent.values()), 4
        ),
        "coalitions_proposed": len(market.coalitions),
        "coalitions_activated": sum(
            1 for c in market.coalitions.values() if c.active or c.left_by
        ),
        "betrayals": sum(len(c.left_by) for c in market.coalitions.values()),
        "trades_proposed": len(market.trades),
        "trades_completed": accepted,
        "conservation_holds": market.conservation_holds(),
        "instance": market.instance.as_dict(),
        "event_log": list(market.event_log),
    }
