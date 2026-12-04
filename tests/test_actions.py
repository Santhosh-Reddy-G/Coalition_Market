"""
test_actions.py
---------------
Pins the action language, including every case where v1's two definitions
disagreed.

v1 defined the language twice: the server's parser decided what happened, and
the training notebook's ``VALID_PATTERNS`` regex decided the ``+0.5 / -0.3``
format reward.  Measured over 22 realistic model outputs they disagreed on 8.
Those 8 are the interesting rows in :data:`WELL_FORMED` and
:data:`NOT_WELL_FORMED` below, each annotated with what went wrong, so that a
future change to the parser has to decide about them on purpose.

The single most consequential one: ``propose_trade(B, {Iron: -5}, {Stone: 1})``
was *accepted* by both the regex (+0.5) and the environment, and on acceptance
moved 5 Iron out of the counterparty and left them holding -5.
"""

from __future__ import annotations

import pytest

from coalition_market.actions import (
    ACTION_VERBS,
    ParseError,
    describe_action_language,
    is_well_formed,
    normalise_action,
    parse_action,
)

# Readable by the environment.  Where v1's format regex disagreed, the comment
# says so -- those are the rows that cost real training signal.
WELL_FORMED = [
    "propose_trade(B, {Iron: 1}, {Stone: 2})",
    "propose_trade(ANY, {Coal: 1}, {Stone: 1})",
    "propose_trade(B, {Iron: 1, Coal: 1}, {Stone: 2})",
    "propose_trade(B, {'Iron': 1}, {'Stone': 1})",
    "propose_trade(B, {Iron:1}, {Stone:1})",
    # v1 regex: -0.3. A gift is the only route to completion for an agent with
    # no slack, so penalising it penalised the one action that had to happen.
    "propose_trade(B, {Stone: 1}, {})",
    "propose_trade(B, {}, {Stone: 1})",
    # v1 regex: -0.3 for a trailing full stop the parser ignored.
    "propose_trade(B, {Iron: 1}, {Stone: 1}).",
    # v1 regex: -0.3. Rejected as unparseable; the parser read it fine.
    "`propose_trade(B, {Iron: 1}, {Stone: 1})`",
    "Action: propose_trade(B, {Iron: 1}, {Stone: 1})",
    "```\npropose_trade(B, {Iron: 1}, {Stone: 1})\n```",
    "- build_project()",
    # Lower-case agent id: v1 rejected at both layers.
    "propose_trade(b, {Iron: 1}, {Stone: 1})",
    "propose_trade(Agent B, {Iron: 1}, {Stone: 1})",
    "form_coalition([B, C], share stone for clay)",
    # v1 regex: -0.3 for a missing description the parser defaulted happily.
    "form_coalition([B, C])",
    "form_coalition([B])",
    "accept_trade(abc123)",
    "accept_trade(#abc123)",
    "reject_trade(abc123)",
    "accept_coalition(deadbeef)",
    "reject_coalition(deadbeef)",
    "leave_coalition()",
    "build_project()",
    "pass()",
    # Smart quotes, as a phone keyboard or a copy-paste produces them.
    "propose_trade(B, {‘Iron’: 1}, {‘Stone’: 1})",
    # A model that thinks aloud and then answers.
    "I should take the stone.\npropose_trade(B, {Iron: 1}, {Stone: 1})",
]

# Not readable.  The environment must refuse these, and so must the format
# reward -- which is now the same decision.
NOT_WELL_FORMED = [
    "I think I should trade with agent B",
    "",
    "   ",
    "propose_trade(B, {Iron: 1}",  # unbalanced
    "propose_trade(B, {Iron: 1})",  # one bundle
    "propose_trade(B)",  # no bundles
    "propose_trade(B, {Iron: one}, {Stone: 1})",  # not a number
    "propose_trade(B, {Iron}, {Stone: 1})",  # no quantity
    "accept_trade()",  # no id
    "accept_trade(not-an-id)",
    "form_coalition()",  # no partners
    "build_project(now)",  # takes no arguments
    "teleport(B)",  # not a verb
    "propose_trade(B, {Iron: 99999}, {Stone: 1})",  # past the parse ceiling
]


@pytest.mark.parametrize("text", WELL_FORMED)
def test_well_formed_actions_parse(text):
    parse_action(text)
    assert is_well_formed(text)


@pytest.mark.parametrize("text", NOT_WELL_FORMED)
def test_unreadable_actions_are_refused(text):
    with pytest.raises(ParseError):
        parse_action(text)
    assert not is_well_formed(text)


def test_is_well_formed_agrees_with_the_parser_by_construction():
    """The property that the v1 split could not have.

    ``is_well_formed`` and ``parse_action`` are the same code path, so they
    cannot diverge -- this test exists to make that a stated guarantee rather
    than an implementation detail someone later refactors away.
    """
    for text in WELL_FORMED + NOT_WELL_FORMED:
        parses = True
        try:
            parse_action(text)
        except ParseError:
            parses = False
        assert is_well_formed(text) is parses, text


# ---------------------------------------------------------------------------
# Specific shapes
# ---------------------------------------------------------------------------


def test_negative_quantities_parse_but_are_the_environments_problem():
    """The v1 inventory-drain hole, split across its two layers.

    The parser reads the number -- refusing it here would hide the move from
    the ``malformed`` / illegal distinction the eval harness reports. Refusing
    it is :class:`MarketState`'s job, and ``tests/test_exploits.py`` asserts
    that it does.
    """
    action = parse_action("propose_trade(B, {Iron: -5}, {Stone: 1})")
    assert action.offer == {"Iron": -5}


def test_agent_ids_and_goods_are_normalised():
    action = parse_action("propose_trade(agent b, {iron: 2}, {STONE: 1})")
    assert action.to_agent == "B"
    assert action.offer == {"Iron": 2}
    assert action.ask == {"Stone": 1}


def test_any_target_is_preserved():
    assert parse_action("propose_trade(ANY, {Coal: 1}, {Stone: 1})").to_agent == "ANY"


def test_repeated_good_in_one_bundle_is_summed():
    assert parse_action("propose_trade(B, {Iron: 1, Iron: 2}, {})").offer == {"Iron": 3}


def test_coalition_description_is_optional():
    assert parse_action("form_coalition([B, C])").partners == ("B", "C")
    with_desc = parse_action("form_coalition([B, C], split the stone)")
    assert with_desc.description == "split the stone"


def test_trade_ids_are_case_insensitive_and_hash_tolerant():
    assert parse_action("accept_trade(#ABC123)").target_id == "abc123"


def test_normalise_picks_the_line_with_the_verb():
    text = "Let me think about this.\nI will accept.\naccept_trade(abc123)\nThat helps."
    assert normalise_action(text) == "accept_trade(abc123)"


# ---------------------------------------------------------------------------
# The prompt is generated from the verb list
# ---------------------------------------------------------------------------


def test_every_verb_appears_in_the_generated_action_documentation():
    """A verb added to the environment cannot go missing from the prompt.

    v1's prompt was hand-written, so adding an action meant remembering to
    update three files.  Generating the list from :data:`ACTION_VERBS` means
    forgetting is not possible, and this test is the guard on that.
    """
    doc = describe_action_language()
    for verb in ACTION_VERBS:
        assert verb in doc, f"{verb} missing from the prompt's action list"


def test_system_prompt_does_not_leak_the_reward_weights():
    """v1's runner prompt told the model the coalition bonus was +0.30/partner/round.

    That is the exploit, written down.  It also makes the experiment
    uninterpretable: if the payoff table is in the prompt, a good result might
    only show the model can follow instructions rather than learn from reward.
    """
    from coalition_market.prompt import SYSTEM_PROMPT

    lowered = SYSTEM_PROMPT.lower()
    for leak in ("+0.3", "0.30", "+1.0", "-0.4", "-0.05", "penalty", "bonus", "reward"):
        assert leak not in lowered, f"system prompt leaks reward information: {leak!r}"
