"""
prompt.py
---------
The one system prompt and the one observation renderer, imported by training,
inference and evaluation alike.

Why this is shared
------------------
v1 had two different prompts.  ``agent/inference.py`` sent a long one; the
training notebook trained on a much shorter one.  The published LoRA adapters
were therefore optimised against a prompt the shipped runner never sent, which
makes the reported evaluation number unrelated to the deployed behaviour.  A
single module imported by every caller is the only arrangement where that
cannot happen again.

Why the reward weights are not in the prompt
--------------------------------------------
v1's runner prompt included the line *"Coalitions give +0.30 per partner per
round, but betrayal costs -0.40"*, and a "STRATEGY TIPS" block telling the
model to trade actively.  That is handing the model the exploit in writing: the
standing coalition bonus was the dominant strategy, and the prompt pointed
straight at it.

Stating the reward function in the prompt also makes the experiment
uninterpretable.  The question is whether a small model can *learn* to
negotiate from environment feedback; if the prompt already contains the payoff
table, a good result might only show that the model can follow instructions.
So this prompt describes the goal and the mechanics -- what the actions are,
what information is public, that the round budget is finite -- and says nothing
about weights, bonuses or penalties.  The agent discovers those from reward,
which is the entire point of using RL here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from coalition_market.actions import describe_action_language

__all__ = ["SYSTEM_PROMPT", "build_system_prompt", "render_observation"]


def build_system_prompt() -> str:
    """Assemble the system prompt, with the action list generated from the code."""
    return (
        "You are an agent in a multi-agent resource market.\n"
        "Build your assigned construction project by acquiring the goods it "
        "needs. You cannot do it alone: you start without everything you need, "
        "and the goods you are missing are held by other agents.\n"
        "\n"
        "Everyone's inventory is public. Your project, and theirs, is private -- "
        "infer what others need from what they ask for. The episode ends after a "
        "fixed number of rounds.\n"
        "\n"
        "ACTIONS -- respond with EXACTLY ONE:\n"
        f"{describe_action_language()}\n"
        "\n"
        "Output ONLY the action string. No explanation. No preamble."
    )


SYSTEM_PROMPT: str = build_system_prompt()


def _bundle(items: Mapping[str, int], empty: str = "none") -> str:
    parts = [f"{g}:{q}" for g, q in items.items() if q]
    return ", ".join(parts) if parts else empty


def render_observation(obs: Mapping[str, object], agent_id: str | None = None) -> str:
    """Render one agent's observation as the user turn of its prompt.

    Kept compact deliberately: the training config caps the prompt at a few
    hundred tokens, and every token spent restating the rules is one not spent
    on the market.  The shortfall is given pre-computed (``Missing``) so the
    model never has to do arithmetic to find out what it needs, and pending
    trades are listed with their ids so accepting one does not require
    guessing.
    """
    agent_id = str(agent_id or obs.get("agent_id") or "?")

    inventory = obs.get("my_inventory") or {}
    missing = obs.get("my_missing_goods") or {}
    requirements = obs.get("my_goal_requirements") or {}
    completed = obs.get("completed") or {}
    inventories = obs.get("all_inventories") or {}
    pending = list(obs.get("pending_trades_for_me") or [])
    sent = list(obs.get("my_sent_trades") or [])
    invites = list(obs.get("my_coalition_invites") or [])
    coalition = obs.get("my_coalition")
    events = list(obs.get("recent_events") or [])

    others = "\n".join(
        f"  {other}: {_bundle(inv)}" + (" [DONE]" if completed.get(other) else "")
        for other, inv in inventories.items()
        if other != agent_id
    ) or "  none"

    offers = "\n".join(
        f"  #{t['trade_id']}: {t['from']} offers {_bundle(t['offer'], '{}')}"
        f" for {_bundle(t['ask'], '{}')}"
        for t in pending[:3]
    ) or "  none"

    mine = "\n".join(
        f"  #{t['trade_id']}: to {t['to']}, offering {_bundle(t['offer'], '{}')}"
        f" for {_bundle(t['ask'], '{}')}"
        for t in sent[:2]
    ) or "  none"

    invite_lines = "\n".join(
        f"  #{c['coalition_id']}: from {c['proposer']} -- {c['shared_goal']}"
        for c in invites[:2]
    ) or "  none"

    if coalition:
        coalition_line = (
            f"#{coalition['coalition_id']} with "
            f"{', '.join(m for m in coalition['members'] if m != agent_id)}"
        )
    else:
        coalition_line = "none"

    event_lines = "\n".join(f"  {e}" for e in events[-4:]) or "  none"

    shortfall = _bundle(missing, "NONE -- you can build now")

    return (
        f"Round {obs.get('round')}/{obs.get('max_rounds')} | Agent {agent_id}\n"
        f"Project: {obs.get('my_goal')} | Needs: {_bundle(requirements)}\n"
        f"Inventory: {_bundle(inventory)}\n"
        f"Missing: {shortfall}\n"
        f"Other agents:\n{others}\n"
        f"Trades offered to you:\n{offers}\n"
        f"Your open offers:\n{mine}\n"
        f"Coalition invites:\n{invite_lines}\n"
        f"Your coalition: {coalition_line}\n"
        f"Recent events:\n{event_lines}\n"
        f"Action:"
    )


def build_messages(
    obs: Mapping[str, object],
    agent_id: str | None = None,
    history: Sequence[Mapping[str, str]] = (),
) -> list[dict]:
    """The full chat payload for one decision, system prompt included."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *[dict(m) for m in history],
        {"role": "user", "content": render_observation(obs, agent_id)},
    ]
