"""
market_state.py
---------------
Core world state for the Coalition Market environment.

Tracks resources, pending trades, coalitions and construction goals for one
episode, and enforces the rules that make the episode a game rather than a
scoreboard.

What changed from v1, and why
-----------------------------
**Instances are generated, not hard-coded.**  v1 accepted a ``seed`` and never
used it, so every episode was identical and ``max_completable`` was silently 3
of 4 (Water and Clay were in global deficit).  State now comes from
:mod:`coalition_market.instance`, which samples a scenario per seed and proves
how many agents can finish before handing it over.

**Quantities are validated.**  v1 checked ``inv.get(good, 0) < qty``, which is
false for any negative quantity, so ``propose_trade(B, {Iron: -5}, {Stone: 1})``
moved 5 Iron *out* of the counterparty and left them at -5.  Quantities are now
positive bounded integers over known goods, and :meth:`total_goods` plus
``consumed`` give callers a conservation invariant to assert against.

**Coalitions require consent.**  v1 let one agent unilaterally conscript
others, which (a) made the coalition bonus free and (b) charged the betrayal
penalty to whoever got dragged in rather than to whoever acted.  Forming is now
two-phase: a proposer issues an invite, each invitee accepts, and the coalition
activates only when everyone has.  The single way to break one is
:meth:`leave_coalition`, which is always the leaver's own action, so betrayal is
attributed to the agent who committed it.

**Episodes end when they are over.**  v1's ``is_episode_done`` tested
``all(completed)``, which an infeasible instance made unreachable, so every
episode burned the full round budget and finished agents kept paying the
per-round efficiency penalty.  Termination now also fires when no undecided
agent can still complete, which is checkable from the remaining pool.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from coalition_market.instance import (
    ALL_GOODS,
    CONSTRUCTION_GOALS,
    DEFAULT_AGENT_IDS,
    Instance,
    generate_instance,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Kept as a module attribute for backward compatibility with callers that
#: imported it from here.  The authoritative list lives in the instance module.
AGENT_IDS: list[str] = list(DEFAULT_AGENT_IDS)

#: Largest quantity a single trade leg may name.  Bounded so that a malformed
#: or adversarial action cannot create an absurd offer, and so the parser has a
#: cheap sanity ceiling.
MAX_TRADE_QTY = 20

#: A pending trade expires this many rounds after it was created.  Set above
#: the agent count so that a popular receiver, which can accept only one offer
#: per round, can work through a full inbox before the oldest offer lapses.
TRADE_TTL_ROUNDS = 5

#: A coalition invite nobody has accepted expires after this many rounds.
INVITE_TTL_ROUNDS = 3


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TradeOffer:
    trade_id: str
    from_agent: str
    to_agent: str  # "ANY" means open market offer
    offer_goods: dict[str, int]  # what the proposer gives
    ask_goods: dict[str, int]  # what the proposer wants back
    round_created: int
    status: str = "pending"  # pending | accepted | rejected | expired
    round_resolved: int | None = None


@dataclass
class Coalition:
    coalition_id: str
    proposer: str
    members: list[str]  # proposer + everyone who has accepted
    invited: set[str]  # still to answer
    shared_goal: str
    formed_round: int
    active: bool = False  # True once every invitee has accepted
    dissolved_round: int | None = None
    left_by: list[str] = field(default_factory=list)

    @property
    def pending(self) -> bool:
        return not self.active and self.dissolved_round is None and bool(self.invited)


# ---------------------------------------------------------------------------
# MarketState
# ---------------------------------------------------------------------------


class MarketState:
    """Single source of truth for one episode of the Coalition Market.

    Callers (the environment server) mutate state through the action methods,
    each of which returns ``(success, message)`` and never raises on bad agent
    input -- malformed actions are rejected with a reason the agent can read.
    """

    def __init__(
        self,
        max_rounds: int = 12,
        seed: int | None = None,
        *,
        difficulty: float = 0.5,
        want_completable: int | None = None,
        agent_ids: Sequence[str] = DEFAULT_AGENT_IDS,
        instance: Instance | None = None,
    ):
        self.max_rounds = max_rounds
        self.current_round = 0

        self.instance: Instance = instance or generate_instance(
            seed=0 if seed is None else seed,
            difficulty=difficulty,
            agent_ids=agent_ids,
            want_completable=want_completable,
        )
        self.agent_ids: list[str] = list(self.instance.agent_ids)

        self.inventories: dict[str, dict[str, int]] = deepcopy(
            self.instance.inventories
        )
        self.goals: dict[str, str] = dict(self.instance.goals)

        self.trades: dict[str, TradeOffer] = {}
        self.coalitions: dict[str, Coalition] = {}

        self.completed_goals: dict[str, bool] = {a: False for a in self.agent_ids}
        self.completed_round: dict[str, int | None] = {
            a: None for a in self.agent_ids
        }
        self.coalition_membership: dict[str, str | None] = {
            a: None for a in self.agent_ids
        }

        #: Goods destroyed by completed projects.  ``total_goods() + consumed``
        #: is invariant for the whole episode; the test suite asserts it after
        #: every step.
        self.consumed: dict[str, int] = {g: 0 for g in ALL_GOODS}
        self._initial_total: dict[str, int] = self.total_goods()

        #: Agents who completed during the step currently being resolved.
        #: Lets the scorer pay the completion bonus exactly once without the
        #: server having to inject a ``was_completed`` key that this class
        #: never emitted -- the fragile coupling that made v1's one-time
        #: reward one refactor away from paying every step.
        self.just_completed: set[str] = set()
        #: Agents who left a coalition during the step being resolved.
        self.just_left_coalition: set[str] = set()

        self.event_log: list[str] = []

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def agent_inventory(self, agent_id: str) -> dict[str, int]:
        return self.inventories[agent_id]

    def total_goods(self) -> dict[str, int]:
        """Goods currently held across the whole market."""
        return {
            g: sum(self.inventories[a].get(g, 0) for a in self.agent_ids)
            for g in ALL_GOODS
        }

    def conservation_holds(self) -> bool:
        """``held + consumed`` must equal the opening pool, always."""
        held = self.total_goods()
        return all(
            held[g] + self.consumed[g] == self._initial_total[g] for g in ALL_GOODS
        )

    def pending_trades_for(self, agent_id: str) -> list[TradeOffer]:
        return [
            t
            for t in self.trades.values()
            if t.status == "pending"
            and (t.to_agent == agent_id or t.to_agent == "ANY")
            and t.from_agent != agent_id
        ]

    def sent_trades_by(self, agent_id: str) -> list[TradeOffer]:
        return [
            t
            for t in self.trades.values()
            if t.from_agent == agent_id and t.status == "pending"
        ]

    def active_coalition_for(self, agent_id: str) -> Coalition | None:
        cid = self.coalition_membership.get(agent_id)
        if cid and cid in self.coalitions:
            c = self.coalitions[cid]
            if c.active:
                return c
        return None

    def invites_for(self, agent_id: str) -> list[Coalition]:
        return [c for c in self.coalitions.values() if c.pending and agent_id in c.invited]

    def goal_requirements(self, agent_id: str) -> dict[str, int]:
        return dict(CONSTRUCTION_GOALS[self.goals[agent_id]])

    def missing_goods(self, agent_id: str) -> dict[str, int]:
        inv = self.inventories[agent_id]
        return {
            g: qty - inv.get(g, 0)
            for g, qty in self.goal_requirements(agent_id).items()
            if qty > inv.get(g, 0)
        }

    def can_build(self, agent_id: str) -> bool:
        inv = self.inventories[agent_id]
        return all(
            inv.get(good, 0) >= qty
            for good, qty in self.goal_requirements(agent_id).items()
        )

    def can_still_complete(self, agent_id: str) -> bool:
        """Could this agent still finish, if every other agent cooperated fully?

        True when the goods left in the market cover what the agent is short
        of.  Because any holder may gift to any agent, this is exactly the
        reachability test -- no search required.
        """
        if self.completed_goals[agent_id]:
            return False
        pool = self.total_goods()
        return all(pool.get(g, 0) >= q for g, q in self.goal_requirements(agent_id).items())

    def is_episode_done(self) -> bool:
        if self.current_round >= self.max_rounds:
            return True
        # Over when nobody is still in contention: each agent has either built
        # its project or can no longer build it.
        return all(
            self.completed_goals[a] or not self.can_still_complete(a)
            for a in self.agent_ids
        )

    def done_reason(self) -> str:
        if all(self.completed_goals.values()):
            return "all_agents_completed"
        if all(
            self.completed_goals[a] or not self.can_still_complete(a)
            for a in self.agent_ids
        ):
            return "no_agent_can_still_complete"
        if self.current_round >= self.max_rounds:
            return "max_rounds_reached"
        return "running"

    def public_state_for(self, agent_id: str) -> dict:
        """What ``agent_id`` is allowed to observe.

        Public: everyone's inventory, everyone's completion status, the round.
        Private to this agent: its own goal and shortfall, trades addressed to
        it, its coalition and invites.  Other agents' goals stay hidden, which
        is the partial observability the environment is built around.
        """
        return {
            "round": self.current_round,
            "max_rounds": self.max_rounds,
            "agent_id": agent_id,
            "my_goal": self.goals[agent_id],
            "my_goal_requirements": self.goal_requirements(agent_id),
            "my_inventory": dict(self.inventories[agent_id]),
            "my_missing_goods": self.missing_goods(agent_id),
            "my_coalition": self._coalition_summary(self.active_coalition_for(agent_id)),
            "my_coalition_invites": [
                self._coalition_summary(c) for c in self.invites_for(agent_id)
            ],
            "all_inventories": {a: dict(self.inventories[a]) for a in self.agent_ids},
            "completed": dict(self.completed_goals),
            "i_can_build": self.can_build(agent_id),
            "i_can_still_complete": self.can_still_complete(agent_id),
            "pending_trades_for_me": [
                self._trade_summary(t) for t in self.pending_trades_for(agent_id)
            ],
            "my_sent_trades": [
                self._trade_summary(t) for t in self.sent_trades_by(agent_id)
            ],
            "recent_events": self.event_log[-8:],
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_bundle(self, bundle: Mapping[str, int], label: str) -> str | None:
        """Return an error message if ``bundle`` is not a legal goods bundle.

        Rejects unknown goods, non-integers, booleans (``True`` is an ``int``
        in Python and would otherwise sail through), zero, negatives and
        anything above :data:`MAX_TRADE_QTY`.  The negative case is the one
        that mattered: v1 accepted it and let an agent drain a counterparty.
        """
        for good, qty in bundle.items():
            if good not in ALL_GOODS:
                return f"Unknown good in {label}: {good!r} (valid: {', '.join(ALL_GOODS)})"
            if isinstance(qty, bool) or not isinstance(qty, int):
                return f"{label} quantity for {good} must be a whole number, got {qty!r}"
            if qty <= 0:
                return f"{label} quantity for {good} must be positive, got {qty}"
            if qty > MAX_TRADE_QTY:
                return f"{label} quantity for {good} exceeds the cap of {MAX_TRADE_QTY}"
        return None

    # ------------------------------------------------------------------
    # Trade actions
    # ------------------------------------------------------------------

    def propose_trade(
        self,
        from_agent: str,
        to_agent: str,
        offer_goods: dict[str, int],
        ask_goods: dict[str, int],
    ) -> tuple[bool, str]:
        """Propose a trade.  ``to_agent`` is an agent id or ``"ANY"``.

        Either side may be empty but not both: an empty ask is a gift, an empty
        offer is a request for one.  Gifts matter mechanically -- an agent whose
        starting inventory has no slack can only finish if someone gives it
        goods for nothing, so forbidding them would make some instances
        unsolvable in practice even though the pool covers them.
        """
        if from_agent not in self.agent_ids:
            return False, f"Unknown agent: {from_agent}"
        if to_agent not in self.agent_ids and to_agent != "ANY":
            return False, f"Unknown agent: {to_agent}"
        if from_agent == to_agent:
            return False, "Cannot trade with yourself"

        for bundle, label in ((offer_goods, "offer"), (ask_goods, "ask")):
            err = self._validate_bundle(bundle, label)
            if err:
                return False, err
        if not offer_goods and not ask_goods:
            return False, "A trade must offer something, ask for something, or both"

        inv = self.inventories[from_agent]
        for good, qty in offer_goods.items():
            if inv.get(good, 0) < qty:
                return False, (
                    f"You don't have enough {good} (have {inv.get(good, 0)}, need {qty})"
                )

        trade_id = uuid.uuid4().hex[:8]
        self.trades[trade_id] = TradeOffer(
            trade_id=trade_id,
            from_agent=from_agent,
            to_agent=to_agent,
            offer_goods=dict(offer_goods),
            ask_goods=dict(ask_goods),
            round_created=self.current_round,
        )
        self._log(
            f"Agent {from_agent} proposed trade #{trade_id}: offers {offer_goods or '{}'} "
            f"for {ask_goods or '{}'} (to {to_agent})"
        )
        return True, f"Trade #{trade_id} proposed"

    def accept_trade(self, accepting_agent: str, trade_id: str) -> tuple[bool, str]:
        """Accept a pending trade offer and execute the exchange atomically."""
        if trade_id not in self.trades:
            return False, f"Trade #{trade_id} does not exist"

        trade = self.trades[trade_id]
        if trade.status != "pending":
            return False, f"Trade #{trade_id} is already {trade.status}"
        if trade.from_agent == accepting_agent:
            return False, "Cannot accept your own trade"
        if trade.to_agent not in (accepting_agent, "ANY"):
            return False, f"Trade #{trade_id} is not addressed to you"

        proposer_inv = self.inventories[trade.from_agent]
        acceptor_inv = self.inventories[accepting_agent]

        # Both legs are checked before either is applied, so a trade can never
        # half-execute and leave an inventory negative.
        for good, qty in trade.offer_goods.items():
            if proposer_inv.get(good, 0) < qty:
                trade.status = "expired"
                trade.round_resolved = self.current_round
                trade.round_resolved = self.current_round
                return False, (
                    f"Proposer no longer has {qty} {good}; trade #{trade_id} expired"
                )
        for good, qty in trade.ask_goods.items():
            if acceptor_inv.get(good, 0) < qty:
                return False, (
                    f"You don't have enough {good} to give "
                    f"(have {acceptor_inv.get(good, 0)}, need {qty})"
                )

        for good, qty in trade.offer_goods.items():
            self.inventories[trade.from_agent][good] -= qty
            self.inventories[accepting_agent][good] = (
                self.inventories[accepting_agent].get(good, 0) + qty
            )
        for good, qty in trade.ask_goods.items():
            self.inventories[accepting_agent][good] -= qty
            self.inventories[trade.from_agent][good] = (
                self.inventories[trade.from_agent].get(good, 0) + qty
            )

        trade.status = "accepted"
        trade.round_resolved = self.current_round
        self._log(
            f"Agent {accepting_agent} ACCEPTED trade #{trade_id} with "
            f"{trade.from_agent}: {trade.offer_goods or '{}'} <-> {trade.ask_goods or '{}'}"
        )
        return True, f"Trade #{trade_id} completed successfully"

    def reject_trade(self, rejecting_agent: str, trade_id: str) -> tuple[bool, str]:
        if trade_id not in self.trades:
            return False, f"Trade #{trade_id} does not exist"

        trade = self.trades[trade_id]
        if trade.status != "pending":
            return False, f"Trade #{trade_id} is already {trade.status}"
        if (
            trade.to_agent not in (rejecting_agent, "ANY")
            and trade.from_agent != rejecting_agent
        ):
            return False, "This trade is not yours to reject"

        trade.status = "rejected"
        trade.round_resolved = self.current_round
        self._log(f"Agent {rejecting_agent} rejected trade #{trade_id}")
        return True, f"Trade #{trade_id} rejected"

    # ------------------------------------------------------------------
    # Coalition actions (two-phase, consensual)
    # ------------------------------------------------------------------

    def form_coalition(
        self,
        proposing_agent: str,
        partner_agents: Sequence[str],
        shared_goal: str,
    ) -> tuple[bool, str]:
        """Invite ``partner_agents`` into a coalition.

        This creates a *pending* invite, not a coalition.  Nothing is active
        and no bonus accrues until every invitee has called
        :meth:`accept_coalition`.  An agent already in an active coalition
        must :meth:`leave_coalition` first, which is what makes the betrayal
        penalty land on the agent who chose it.
        """
        if proposing_agent not in self.agent_ids:
            return False, f"Unknown agent: {proposing_agent}"

        partners = []
        for p in partner_agents:
            if p == proposing_agent:
                continue
            if p not in self.agent_ids:
                return False, f"Unknown agent: {p}"
            if p not in partners:
                partners.append(p)
        if not partners:
            return False, "A coalition needs at least one partner besides you"

        if self.active_coalition_for(proposing_agent):
            return False, (
                "You are already in an active coalition -- leave_coalition() first"
            )
        if any(c.proposer == proposing_agent and c.pending for c in self.coalitions.values()):
            return False, "You already have a coalition invite awaiting answers"

        coalition_id = uuid.uuid4().hex[:8]
        self.coalitions[coalition_id] = Coalition(
            coalition_id=coalition_id,
            proposer=proposing_agent,
            members=[proposing_agent],
            invited=set(partners),
            shared_goal=shared_goal or "mutual benefit",
            formed_round=self.current_round,
        )
        self._log(
            f"Agent {proposing_agent} invited {partners} to coalition "
            f"#{coalition_id} -- goal: {shared_goal or 'mutual benefit'}"
        )
        return True, f"Coalition #{coalition_id} proposed to {', '.join(partners)}"

    def accept_coalition(self, accepting_agent: str, coalition_id: str) -> tuple[bool, str]:
        """Join a coalition you were invited to.  Activates it once all have."""
        if coalition_id not in self.coalitions:
            return False, f"Coalition #{coalition_id} does not exist"
        c = self.coalitions[coalition_id]
        if not c.pending:
            state = "active" if c.active else "dissolved"
            return False, f"Coalition #{coalition_id} is already {state}"
        if accepting_agent not in c.invited:
            return False, f"You were not invited to coalition #{coalition_id}"
        if self.active_coalition_for(accepting_agent):
            return False, (
                "You are already in an active coalition -- leave_coalition() first"
            )

        c.invited.discard(accepting_agent)
        c.members.append(accepting_agent)

        if not c.invited:
            c.active = True
            for m in c.members:
                self.coalition_membership[m] = coalition_id
            self._log(f"Coalition #{coalition_id} is now ACTIVE: {c.members}")
            return True, f"Coalition #{coalition_id} formed with {', '.join(c.members)}"

        self._log(
            f"Agent {accepting_agent} accepted coalition #{coalition_id} "
            f"({len(c.invited)} still to answer)"
        )
        return True, (
            f"Joined coalition #{coalition_id}; waiting on "
            f"{', '.join(sorted(c.invited))}"
        )

    def reject_coalition(self, rejecting_agent: str, coalition_id: str) -> tuple[bool, str]:
        """Decline an invite.  Declining dissolves the proposal for everyone."""
        if coalition_id not in self.coalitions:
            return False, f"Coalition #{coalition_id} does not exist"
        c = self.coalitions[coalition_id]
        if not c.pending:
            state = "active" if c.active else "dissolved"
            return False, f"Coalition #{coalition_id} is already {state}"
        if rejecting_agent not in c.invited:
            return False, f"You were not invited to coalition #{coalition_id}"

        c.invited.clear()
        c.dissolved_round = self.current_round
        for m in c.members:
            if self.coalition_membership.get(m) == coalition_id:
                self.coalition_membership[m] = None
        self._log(
            f"Agent {rejecting_agent} declined coalition #{coalition_id}; proposal dropped"
        )
        return True, f"Declined coalition #{coalition_id}"

    def leave_coalition(self, leaving_agent: str) -> tuple[bool, str]:
        """Break the coalition you are in.  This is the only way to betray.

        The coalition dissolves for every member, and the leaver is recorded in
        ``just_left_coalition`` so the scorer charges the betrayal penalty to
        the agent who actually took the action -- not, as in v1, to whichever
        member someone else happened to conscript.
        """
        c = self.active_coalition_for(leaving_agent)
        if not c:
            return False, "You are not in an active coalition"

        c.active = False
        c.dissolved_round = self.current_round
        c.left_by.append(leaving_agent)
        for m in c.members:
            if self.coalition_membership.get(m) == c.coalition_id:
                self.coalition_membership[m] = None

        self.just_left_coalition.add(leaving_agent)
        others = [m for m in c.members if m != leaving_agent]
        self._log(
            f"Agent {leaving_agent} LEFT coalition #{c.coalition_id}, "
            f"dissolving it for {others}"
        )
        return True, f"You left coalition #{c.coalition_id}"

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build_project(self, agent_id: str) -> tuple[bool, str]:
        if agent_id not in self.agent_ids:
            return False, f"Unknown agent: {agent_id}"
        if self.completed_goals[agent_id]:
            return False, "You already completed your goal"
        if not self.can_build(agent_id):
            return False, (
                f"Missing goods to build {self.goals[agent_id]}: "
                f"{self.missing_goods(agent_id)}"
            )

        for good, qty in self.goal_requirements(agent_id).items():
            self.inventories[agent_id][good] -= qty
            self.consumed[good] += qty

        self.completed_goals[agent_id] = True
        self.completed_round[agent_id] = self.current_round
        self.just_completed.add(agent_id)
        self._log(f"Agent {agent_id} COMPLETED goal: {self.goals[agent_id]}")
        return True, f"Successfully built {self.goals[agent_id]}"

    # ------------------------------------------------------------------
    # Round lifecycle
    # ------------------------------------------------------------------

    def begin_step(self) -> None:
        """Clear the per-step flags.  Called by the server before applying actions."""
        self.just_completed.clear()
        self.just_left_coalition.clear()

    def advance_round(self) -> None:
        """Called by the server after actions are applied and scored."""
        for trade in self.trades.values():
            if (
                trade.status == "pending"
                and (self.current_round - trade.round_created) >= TRADE_TTL_ROUNDS
            ):
                trade.status = "expired"

        for c in self.coalitions.values():
            if c.pending and (self.current_round - c.formed_round) >= INVITE_TTL_ROUNDS:
                c.invited.clear()
                c.dissolved_round = self.current_round
                for m in c.members:
                    if self.coalition_membership.get(m) == c.coalition_id:
                        self.coalition_membership[m] = None
                self._log(f"Coalition invite #{c.coalition_id} expired unanswered")

        self.current_round += 1
        self._log(f"--- Round {self.current_round} begins ---")

    # ------------------------------------------------------------------
    # Serialization (for live GRPO reward scoring)
    # ------------------------------------------------------------------

    def to_snapshot(self) -> dict:
        """Serialize full mutable state to a JSON-safe dict."""
        return {
            "max_rounds": self.max_rounds,
            "current_round": self.current_round,
            "instance": {
                "seed": self.instance.seed,
                "difficulty": self.instance.difficulty,
                "agent_ids": list(self.instance.agent_ids),
                "goals": dict(self.instance.goals),
                "inventories": deepcopy(self.instance.inventories),
                "max_completable": self.instance.max_completable,
                "winning_set": list(self.instance.winning_set),
            },
            "inventories": deepcopy(self.inventories),
            "goals": dict(self.goals),
            "trades": {
                tid: {
                    "trade_id": t.trade_id,
                    "from_agent": t.from_agent,
                    "to_agent": t.to_agent,
                    "offer_goods": dict(t.offer_goods),
                    "ask_goods": dict(t.ask_goods),
                    "round_created": t.round_created,
                    "status": t.status,
                    "round_resolved": t.round_resolved,
                }
                for tid, t in self.trades.items()
            },
            "coalitions": {
                cid: {
                    "coalition_id": c.coalition_id,
                    "proposer": c.proposer,
                    "members": list(c.members),
                    "invited": sorted(c.invited),
                    "shared_goal": c.shared_goal,
                    "formed_round": c.formed_round,
                    "active": c.active,
                    "dissolved_round": c.dissolved_round,
                    "left_by": list(c.left_by),
                }
                for cid, c in self.coalitions.items()
            },
            "completed_goals": dict(self.completed_goals),
            "completed_round": dict(self.completed_round),
            "coalition_membership": dict(self.coalition_membership),
            "consumed": dict(self.consumed),
            "initial_total": dict(self._initial_total),
            "event_log": list(self.event_log),
        }

    @classmethod
    def from_snapshot(cls, snap: dict) -> MarketState:
        """Reconstruct an exact MarketState from :meth:`to_snapshot`."""
        inst_d = snap["instance"]
        instance = Instance(
            seed=int(inst_d["seed"]),
            difficulty=float(inst_d["difficulty"]),
            agent_ids=tuple(inst_d["agent_ids"]),
            goals=dict(inst_d["goals"]),
            inventories=deepcopy(inst_d["inventories"]),
            max_completable=int(inst_d["max_completable"]),
            winning_set=tuple(inst_d["winning_set"]),
        )
        market = cls(max_rounds=int(snap["max_rounds"]), instance=instance)
        market.current_round = int(snap["current_round"])
        market.inventories = deepcopy(snap["inventories"])
        market.goals = dict(snap["goals"])
        market.trades = {
            tid: TradeOffer(
                trade_id=t["trade_id"],
                from_agent=t["from_agent"],
                to_agent=t["to_agent"],
                offer_goods=dict(t["offer_goods"]),
                ask_goods=dict(t["ask_goods"]),
                round_created=int(t["round_created"]),
                status=t["status"],
                round_resolved=t["round_resolved"],
            )
            for tid, t in snap["trades"].items()
        }
        market.coalitions = {
            cid: Coalition(
                coalition_id=c["coalition_id"],
                proposer=c["proposer"],
                members=list(c["members"]),
                invited=set(c["invited"]),
                shared_goal=c["shared_goal"],
                formed_round=int(c["formed_round"]),
                active=bool(c["active"]),
                dissolved_round=c["dissolved_round"],
                left_by=list(c["left_by"]),
            )
            for cid, c in snap["coalitions"].items()
        }
        market.completed_goals = dict(snap["completed_goals"])
        market.completed_round = dict(snap["completed_round"])
        market.coalition_membership = dict(snap["coalition_membership"])
        market.consumed = dict(snap["consumed"])
        market._initial_total = dict(snap["initial_total"])
        market.event_log = list(snap["event_log"])
        return market

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        self.event_log.append(f"[R{self.current_round}] {msg}")

    def _trade_summary(self, t: TradeOffer) -> dict:
        return {
            "trade_id": t.trade_id,
            "from": t.from_agent,
            "to": t.to_agent,
            "offer": dict(t.offer_goods),
            "ask": dict(t.ask_goods),
            "status": t.status,
            "round": t.round_created,
            "round_resolved": t.round_resolved,
        }

    def _coalition_summary(self, c: Coalition | None) -> dict | None:
        if not c:
            return None
        return {
            "coalition_id": c.coalition_id,
            "proposer": c.proposer,
            "members": list(c.members),
            "awaiting": sorted(c.invited),
            "shared_goal": c.shared_goal,
            "formed_round": c.formed_round,
            "active": c.active,
        }
