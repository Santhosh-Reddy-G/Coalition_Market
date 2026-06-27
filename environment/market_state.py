"""
market_state.py
---------------
Core world state for the Coalition Market environment.
Tracks resources, pending trades, coalitions, and construction goals.
"""

from __future__ import annotations
import uuid
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from copy import deepcopy

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGENT_IDS = ["A", "B", "C", "D"]

# Every construction project needs specific goods.
# No agent starts with everything they need — cooperation is mandatory.
CONSTRUCTION_GOALS = {
    "Steel Mill":  {"Iron": 3, "Coal": 2, "Stone": 1},
    "Aqueduct":    {"Stone": 3, "Water": 3, "Wood": 1},
    "Lumber Yard": {"Wood": 4, "Iron": 1, "Clay": 1},
    "Clay Works":  {"Clay": 3, "Water": 2, "Coal": 1},
    "Iron Forge":  {"Iron": 4, "Coal": 2, "Clay": 1},
    "Dam":         {"Stone": 4, "Water": 2, "Wood": 2},
}

ALL_GOODS = ["Iron", "Coal", "Stone", "Water", "Wood", "Clay"]

# Starting inventories — deliberately incomplete so trades are needed
STARTING_INVENTORIES = {
    "A": {"Iron": 3, "Coal": 2, "Stone": 0, "Water": 0, "Wood": 0, "Clay": 0},
    "B": {"Iron": 0, "Coal": 0, "Stone": 3, "Water": 0, "Wood": 2, "Clay": 1},
    "C": {"Iron": 0, "Coal": 1, "Stone": 0, "Water": 3, "Wood": 1, "Clay": 0},
    "D": {"Iron": 1, "Coal": 0, "Stone": 1, "Water": 0, "Wood": 2, "Clay": 2},
}

GOAL_ASSIGNMENTS = {
    "A": "Steel Mill",
    "B": "Aqueduct",
    "C": "Clay Works",
    "D": "Lumber Yard",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TradeOffer:
    trade_id: str
    from_agent: str
    to_agent: str            # "ANY" means open market offer
    offer_goods: Dict[str, int]   # what the proposer gives
    ask_goods: Dict[str, int]     # what the proposer wants back
    round_created: int
    status: str = "pending"  # pending | accepted | rejected | expired


@dataclass
class Coalition:
    coalition_id: str
    members: List[str]
    shared_goal: str         # free-text description
    formed_round: int
    active: bool = True
    betrayed_by: Optional[str] = None


# ---------------------------------------------------------------------------
# MarketState
# ---------------------------------------------------------------------------

class MarketState:
    """
    Single source of truth for one episode of the Coalition Market.

    Callers (the environment server) mutate state by calling the action
    methods (propose_trade, accept_trade, reject_trade, form_coalition,
    build_project).  All methods return (success: bool, message: str).
    """

    def __init__(self, max_rounds: int = 12, seed: Optional[int] = None):
        self.max_rounds = max_rounds
        self.current_round = 0
        self.rng = random.Random(seed)

        # Deep-copy so tests can create fresh states
        self.inventories: Dict[str, Dict[str, int]] = deepcopy(STARTING_INVENTORIES)
        self.goals: Dict[str, str] = deepcopy(GOAL_ASSIGNMENTS)

        self.trades: Dict[str, TradeOffer] = {}
        self.coalitions: Dict[str, Coalition] = {}

        # Per-agent tracking
        self.completed_goals: Dict[str, bool] = {a: False for a in AGENT_IDS}
        self.coalition_membership: Dict[str, Optional[str]] = {a: None for a in AGENT_IDS}

        # Event log for storytelling / debug
        self.event_log: List[str] = []

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def agent_inventory(self, agent_id: str) -> Dict[str, int]:
        return self.inventories[agent_id]

    def pending_trades_for(self, agent_id: str) -> List[TradeOffer]:
        return [
            t for t in self.trades.values()
            if t.status == "pending"
            and (t.to_agent == agent_id or t.to_agent == "ANY")
            and t.from_agent != agent_id
        ]

    def sent_trades_by(self, agent_id: str) -> List[TradeOffer]:
        return [
            t for t in self.trades.values()
            if t.from_agent == agent_id and t.status == "pending"
        ]

    def active_coalition_for(self, agent_id: str) -> Optional[Coalition]:
        cid = self.coalition_membership.get(agent_id)
        if cid and cid in self.coalitions:
            c = self.coalitions[cid]
            if c.active:
                return c
        return None

    def goal_requirements(self, agent_id: str) -> Dict[str, int]:
        return CONSTRUCTION_GOALS[self.goals[agent_id]]

    def missing_goods(self, agent_id: str) -> Dict[str, int]:
        inv = self.inventories[agent_id]
        reqs = self.goal_requirements(agent_id)
        return {g: max(0, qty - inv.get(g, 0)) for g, qty in reqs.items() if qty > inv.get(g, 0)}

    def can_build(self, agent_id: str) -> bool:
        inv = self.inventories[agent_id]
        for good, qty in self.goal_requirements(agent_id).items():
            if inv.get(good, 0) < qty:
                return False
        return True

    def is_episode_done(self) -> bool:
        if self.current_round >= self.max_rounds:
            return True
        # Done if all agents have completed or no more can complete
        return all(self.completed_goals.values())

    def public_state_for(self, agent_id: str) -> dict:
        """
        What agent_id is allowed to observe:
        - Everyone's inventory (public)
        - Everyone's completed status (public)
        - Pending trades addressed to this agent or open market
        - Own coalition
        - Own goal + missing goods
        - Round number
        Note: Other agents' private goals are HIDDEN (partial observability)
        """
        return {
            "round": self.current_round,
            "max_rounds": self.max_rounds,
            "agent_id": agent_id,
            "my_goal": self.goals[agent_id],
            "my_goal_requirements": self.goal_requirements(agent_id),
            "my_inventory": self.inventories[agent_id],
            "my_missing_goods": self.missing_goods(agent_id),
            "my_coalition": self._coalition_summary(self.active_coalition_for(agent_id)),
            "all_inventories": {a: dict(self.inventories[a]) for a in AGENT_IDS},
            "completed": dict(self.completed_goals),
            "pending_trades_for_me": [self._trade_summary(t) for t in self.pending_trades_for(agent_id)],
            "my_sent_trades": [self._trade_summary(t) for t in self.sent_trades_by(agent_id)],
            "recent_events": self.event_log[-8:],  # last 8 events for context
        }

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def propose_trade(
        self,
        from_agent: str,
        to_agent: str,
        offer_goods: Dict[str, int],
        ask_goods: Dict[str, int],
    ) -> Tuple[bool, str]:
        """Propose a trade. to_agent can be a specific agent or 'ANY'."""
        # Validate agent has the goods to offer
        inv = self.inventories[from_agent]
        for good, qty in offer_goods.items():
            if inv.get(good, 0) < qty:
                return False, f"You don't have enough {good} (have {inv.get(good,0)}, need {qty})"

        if to_agent not in AGENT_IDS and to_agent != "ANY":
            return False, f"Unknown agent: {to_agent}"

        if from_agent == to_agent:
            return False, "Cannot trade with yourself"

        trade_id = str(uuid.uuid4())[:8]
        self.trades[trade_id] = TradeOffer(
            trade_id=trade_id,
            from_agent=from_agent,
            to_agent=to_agent,
            offer_goods=offer_goods,
            ask_goods=ask_goods,
            round_created=self.current_round,
        )
        self._log(f"Agent {from_agent} proposed trade #{trade_id}: offers {offer_goods} for {ask_goods} (to {to_agent})")
        return True, f"Trade #{trade_id} proposed"

    def accept_trade(self, accepting_agent: str, trade_id: str) -> Tuple[bool, str]:
        """Accept a pending trade offer."""
        if trade_id not in self.trades:
            return False, f"Trade #{trade_id} does not exist"

        trade = self.trades[trade_id]
        if trade.status != "pending":
            return False, f"Trade #{trade_id} is already {trade.status}"

        if trade.from_agent == accepting_agent:
            return False, "Cannot accept your own trade"

        if trade.to_agent not in (accepting_agent, "ANY"):
            return False, f"Trade #{trade_id} is not addressed to you"

        # Check both parties can fulfil
        proposer_inv = self.inventories[trade.from_agent]
        acceptor_inv = self.inventories[accepting_agent]

        for good, qty in trade.offer_goods.items():
            if proposer_inv.get(good, 0) < qty:
                trade.status = "expired"
                return False, f"Proposer no longer has {good}"

        for good, qty in trade.ask_goods.items():
            if acceptor_inv.get(good, 0) < qty:
                return False, f"You don't have enough {good} to give (have {acceptor_inv.get(good,0)}, need {qty})"

        # Execute the exchange
        for good, qty in trade.offer_goods.items():
            self.inventories[trade.from_agent][good] -= qty
            self.inventories[accepting_agent][good] = self.inventories[accepting_agent].get(good, 0) + qty

        for good, qty in trade.ask_goods.items():
            self.inventories[accepting_agent][good] -= qty
            self.inventories[trade.from_agent][good] = self.inventories[trade.from_agent].get(good, 0) + qty

        trade.status = "accepted"
        self._log(f"Agent {accepting_agent} ACCEPTED trade #{trade_id} with {trade.from_agent}: exchanged {trade.offer_goods} ↔ {trade.ask_goods}")
        return True, f"Trade #{trade_id} completed successfully"

    def reject_trade(self, rejecting_agent: str, trade_id: str) -> Tuple[bool, str]:
        """Reject a pending trade offer."""
        if trade_id not in self.trades:
            return False, f"Trade #{trade_id} does not exist"

        trade = self.trades[trade_id]
        if trade.status != "pending":
            return False, f"Trade #{trade_id} is already {trade.status}"

        if trade.to_agent not in (rejecting_agent, "ANY") and trade.from_agent != rejecting_agent:
            return False, "This trade is not yours to reject"

        trade.status = "rejected"
        self._log(f"Agent {rejecting_agent} rejected trade #{trade_id}")
        return True, f"Trade #{trade_id} rejected"

    def form_coalition(
        self,
        proposing_agent: str,
        partner_agents: List[str],
        shared_goal: str,
    ) -> Tuple[bool, str]:
        """
        Form a coalition between proposing_agent and partner_agents.
        If any member is already in a coalition, that counts as a betrayal.
        """
        all_members = [proposing_agent] + [p for p in partner_agents if p != proposing_agent]

        for m in all_members:
            if m not in AGENT_IDS:
                return False, f"Unknown agent: {m}"

        # Check for betrayal (breaking existing coalition)
        betrayed = []
        for m in all_members:
            existing = self.active_coalition_for(m)
            if existing:
                # Mark betrayal
                existing.active = False
                existing.betrayed_by = m
                self._log(f"⚠️  Agent {m} BETRAYED coalition #{existing.coalition_id} to form a new one!")
                betrayed.append(m)

        coalition_id = str(uuid.uuid4())[:8]
        coalition = Coalition(
            coalition_id=coalition_id,
            members=all_members,
            shared_goal=shared_goal,
            formed_round=self.current_round,
        )
        self.coalitions[coalition_id] = coalition

        for m in all_members:
            self.coalition_membership[m] = coalition_id

        betrayal_note = f" (BETRAYAL by {betrayed})" if betrayed else ""
        self._log(f"Coalition #{coalition_id} formed: {all_members} — goal: {shared_goal}{betrayal_note}")
        return True, f"Coalition #{coalition_id} formed" + betrayal_note

    def build_project(self, agent_id: str) -> Tuple[bool, str]:
        """Attempt to build the agent's goal project."""
        if self.completed_goals[agent_id]:
            return False, "You already completed your goal"

        if not self.can_build(agent_id):
            missing = self.missing_goods(agent_id)
            return False, f"Missing goods to build {self.goals[agent_id]}: {missing}"

        # Consume the goods
        for good, qty in self.goal_requirements(agent_id).items():
            self.inventories[agent_id][good] -= qty

        self.completed_goals[agent_id] = True
        self._log(f"🏗️  Agent {agent_id} COMPLETED goal: {self.goals[agent_id]}!")
        return True, f"Successfully built {self.goals[agent_id]}"

    def advance_round(self):
        """Called by environment at end of each step cycle."""
        # Expire old trades (older than 3 rounds)
        for trade in self.trades.values():
            if trade.status == "pending" and (self.current_round - trade.round_created) >= 3:
                trade.status = "expired"

        self.current_round += 1
        self._log(f"--- Round {self.current_round} begins ---")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        self.event_log.append(f"[R{self.current_round}] {msg}")

    def _trade_summary(self, t: TradeOffer) -> dict:
        return {
            "trade_id": t.trade_id,
            "from": t.from_agent,
            "to": t.to_agent,
            "offer": t.offer_goods,
            "ask": t.ask_goods,
            "status": t.status,
            "round": t.round_created,
        }

    def _coalition_summary(self, c: Optional[Coalition]) -> Optional[dict]:
        if not c:
            return None
        return {
            "coalition_id": c.coalition_id,
            "members": c.members,
            "shared_goal": c.shared_goal,
            "formed_round": c.formed_round,
        }