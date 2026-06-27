"""
reward.py
---------
Multi-dimensional reward / Rubric scorer for the Coalition Market.

Rewards are computed per-agent after every step, giving the training
loop a rich gradient signal rather than a sparse end-of-episode 0/1.

Rubric dimensions
-----------------
1. task_completion  : +1.00 when the agent builds its goal project
2. coalition_bonus  : +0.30 per active coalition partner (scaled)
3. efficiency       : -0.05 per round elapsed (encourages fast solving)
4. betrayal_penalty : -0.40 when the agent betrays a coalition this step
5. trade_progress   : +0.10 when a trade directly provides a missing good

Total range: roughly -0.60 … +1.60 per step (unbounded upward for
             multi-partner coalitions, but typical range is -0.10 … +1.30)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from market_state import MarketState


# ---------------------------------------------------------------------------
# Reward weights — tweak these to change agent behaviour
# ---------------------------------------------------------------------------

W_TASK_COMPLETION  = 1.00
W_COALITION_BONUS  = 0.30   # per active partner in coalition
W_EFFICIENCY       = 0.05   # deducted each round
W_BETRAYAL         = 0.40   # deducted when agent breaks coalition
W_TRADE_PROGRESS   = 0.10   # per missing good received via trade this step


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class RewardBreakdown:
    agent_id: str
    total: float = 0.0
    task_completion: float = 0.0
    coalition_bonus: float = 0.0
    efficiency_penalty: float = 0.0
    betrayal_penalty: float = 0.0
    trade_progress: float = 0.0
    notes: List[str] = field(default_factory=list)

    def compute_total(self) -> float:
        self.total = (
            self.task_completion
            + self.coalition_bonus
            - self.efficiency_penalty
            - self.betrayal_penalty
            + self.trade_progress
        )
        return self.total

    def to_dict(self) -> dict:
        return {
            "agent_id":          self.agent_id,
            "total":             round(self.total, 4),
            "task_completion":   round(self.task_completion, 4),
            "coalition_bonus":   round(self.coalition_bonus, 4),
            "efficiency_penalty":round(self.efficiency_penalty, 4),
            "betrayal_penalty":  round(self.betrayal_penalty, 4),
            "trade_progress":    round(self.trade_progress, 4),
            "notes":             self.notes,
        }


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class RubricScorer:
    """
    Stateless scorer — call compute() after every env.step().

    Parameters
    ----------
    prev_state_snapshot : dict
        A snapshot of the relevant pre-step data (inventories, coalitions).
        Pass the result of market_state.public_state_for(agent_id) BEFORE
        the action is applied.
    market_state : MarketState
        The live state AFTER the action has been applied.
    agent_id : str
        Agent being scored.
    action_type : str
        The action the agent took this step (for contextual bonuses).
    """

    def compute(
        self,
        prev_snapshot: dict,
        market: "MarketState",
        agent_id: str,
        action_type: str,
    ) -> RewardBreakdown:
        rb = RewardBreakdown(agent_id=agent_id)

        # 1. Task completion (one-time reward)
        if market.completed_goals[agent_id] and not prev_snapshot.get("was_completed", False):
            rb.task_completion = W_TASK_COMPLETION
            rb.notes.append(f"Built {market.goals[agent_id]} (+{W_TASK_COMPLETION})")

        # 2. Coalition bonus (ongoing, scaled by partner count)
        coalition = market.active_coalition_for(agent_id)
        if coalition:
            partners = len(coalition.members) - 1  # exclude self
            bonus = W_COALITION_BONUS * partners
            rb.coalition_bonus = bonus
            rb.notes.append(f"Coalition bonus: {partners} partner(s) (+{bonus:.2f})")

        # 3. Efficiency penalty (every round)
        rb.efficiency_penalty = W_EFFICIENCY
        rb.notes.append(f"Round efficiency penalty (-{W_EFFICIENCY})")

        # 4. Betrayal penalty — check if agent broke a coalition this step
        betrayal_detected = self._check_betrayal(prev_snapshot, market, agent_id)
        if betrayal_detected:
            rb.betrayal_penalty = W_BETRAYAL
            rb.notes.append(f"Betrayal penalty (-{W_BETRAYAL})")

        # 5. Trade progress — did agent receive goods they were missing?
        progress = self._check_trade_progress(prev_snapshot, market, agent_id)
        if progress > 0:
            rb.trade_progress = W_TRADE_PROGRESS * progress
            rb.notes.append(f"Received {progress} needed good(s) via trade (+{rb.trade_progress:.2f})")

        rb.compute_total()
        return rb

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_betrayal(
        self,
        prev_snapshot: dict,
        market: "MarketState",
        agent_id: str,
    ) -> bool:
        """Return True if agent was in a coalition before the step but broke it."""
        had_coalition = prev_snapshot.get("my_coalition") is not None
        if not had_coalition:
            return False

        prev_cid = prev_snapshot["my_coalition"]["coalition_id"]
        if prev_cid not in market.coalitions:
            return False

        coalition = market.coalitions[prev_cid]
        # Betrayal = coalition is now inactive AND this agent caused it
        return (not coalition.active) and (coalition.betrayed_by == agent_id)

    def _check_trade_progress(
        self,
        prev_snapshot: dict,
        market: "MarketState",
        agent_id: str,
    ) -> int:
        """
        Count how many previously-missing goods the agent now has
        enough of, compared to the pre-step snapshot.
        """
        prev_missing = prev_snapshot.get("my_missing_goods", {})
        curr_missing = market.missing_goods(agent_id)

        resolved = 0
        for good, qty in prev_missing.items():
            if qty > 0 and curr_missing.get(good, 0) == 0:
                resolved += 1
        return resolved


# ---------------------------------------------------------------------------
# Episode summary
# ---------------------------------------------------------------------------

def episode_summary(market: "MarketState", all_rewards: Dict[str, List[RewardBreakdown]]) -> dict:
    """
    Produce a clean summary after episode ends.
    Used for logging, the README reward plots, and the [END] line.
    """
    per_agent = {}
    for agent_id in market.completed_goals:
        rewards = all_rewards.get(agent_id, [])
        totals = [r.total for r in rewards]
        per_agent[agent_id] = {
            "completed_goal": market.completed_goals[agent_id],
            "goal_name": market.goals[agent_id],
            "total_reward": round(sum(totals), 4),
            "mean_reward_per_step": round(sum(totals) / max(len(totals), 1), 4),
            "num_steps": len(totals),
            "reward_per_step": [round(r, 4) for r in totals],
        }

    return {
        "rounds_played": market.current_round,
        "max_rounds": market.max_rounds,
        "agents": per_agent,
        "total_completions": sum(1 for v in market.completed_goals.values() if v),
        "coalitions_formed": len(market.coalitions),
        "betrayals": sum(1 for c in market.coalitions.values() if c.betrayed_by),
        "trades_completed": sum(1 for t in market.trades.values() if t.status == "accepted"),
        "event_log": market.event_log,
    }