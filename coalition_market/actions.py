"""
actions.py
----------
One parser for the action language, used everywhere it matters.

Why this module exists
----------------------
In v1 the action language was defined three times and the definitions
disagreed:

* ``environment/server.py`` had the parser that actually decided what happened;
* the training notebook had a ``VALID_PATTERNS`` regex list that decided the
  ``+0.5 / -0.3`` format reward;
* ``agent/inference.py`` had a third description inside its system prompt.

Measured against 22 realistic model outputs, the regex and the parser
disagreed on 8.  The regex rejected ``form_coalition([B, C])`` for lacking a
description, which the parser accepted happily; it rejected a trailing full
stop, which the parser tolerated; and it rejected ``propose_trade(B, {},
{Stone: 1})``, even though a gift with an empty side is the *only* way an agent
with no slack can ever complete its project.  Meanwhile it accepted
``propose_trade(B, {Iron: -5}, {Stone: 1})``, which drained the counterparty's
inventory, and paid full price for 56% of actions the environment rejected
outright, because a regex cannot see game state.

So: parsing happens once, here.  :func:`parse_action` returns a typed
:class:`ParsedAction` that the server applies, and :func:`is_well_formed` is
the same decision exposed as a boolean for the training-time format reward.
They cannot drift apart because they are the same code.

What the parser deliberately tolerates
--------------------------------------
Instruction-tuned models wrap their answers.  Code fences, an ``Action:``
lead-in, surrounding backticks or quotes, a bullet marker, trailing
punctuation and smart quotes are all stripped before parsing, because none of
them changes what the model meant.  What the parser does *not* do is guess:
an unreadable verb is ``unparsed``, a readable verb with unreadable arguments
is ``malformed``, and the distinction is reported so the evaluation harness can
separate "the model does not know the syntax" from "the model chose an illegal
move".  Legality itself is not this module's business -- that is
:class:`MarketState`'s, which is the only place that knows the game state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ACTION_VERBS",
    "MAX_PARSE_QTY",
    "ParsedAction",
    "ParseError",
    "describe_action_language",
    "is_well_formed",
    "normalise_action",
    "parse_action",
]

#: Every verb the environment accepts.  The single source of truth: the prompt
#: is generated from it, the parser dispatches on it, the format reward checks
#: against it.
ACTION_VERBS: tuple[str, ...] = (
    "propose_trade",
    "accept_trade",
    "reject_trade",
    "form_coalition",
    "accept_coalition",
    "reject_coalition",
    "leave_coalition",
    "build_project",
    "pass",
)

#: Hard ceiling on a quantity the parser will even read.  Above this the text is
#: malformed rather than merely illegal; the game's own tighter cap lives in
#: :mod:`market_state`, which owns the rules.
MAX_PARSE_QTY = 200

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")
_PREFIX = re.compile(r"^\s*(?:my\s+)?(?:action|answer|response)\s*[:\-]\s*", re.I)
_BULLET = re.compile(r"^[-*•]\s*")
_TRAILING = re.compile(r"[.;,\s]+$")
_AGENT_WORD = re.compile(r"^agent\s+", re.I)
_SMART = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


class ParseError(ValueError):
    """The verb was readable but its arguments were not."""


@dataclass(frozen=True)
class ParsedAction:
    """A syntactically valid action, not yet checked against the game state."""

    verb: str
    #: ``propose_trade`` only.
    to_agent: str | None = None
    offer: dict[str, int] = field(default_factory=dict)
    ask: dict[str, int] = field(default_factory=dict)
    #: ``accept_trade`` / ``reject_trade`` / ``accept_coalition`` / ``reject_coalition``.
    target_id: str | None = None
    #: ``form_coalition`` only.
    partners: tuple[str, ...] = ()
    description: str = ""


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def normalise_action(raw: str) -> str:
    """Strip the wrappers a model puts around its answer.

    Picks the first line containing a known verb, so a model that explains
    itself and then answers is read rather than rejected.  Returns ``""`` when
    there is nothing to read.
    """
    text = (raw or "").translate(_SMART).strip()
    text = _FENCE.sub("", text).strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        text = next(
            (ln for ln in lines if any(v + "(" in ln for v in ACTION_VERBS)), lines[0]
        )

    text = _PREFIX.sub("", text).strip()
    text = _BULLET.sub("", text.strip("`").strip()).strip()
    text = text.strip('"').strip("'").strip()
    return _TRAILING.sub("", text)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_action(raw: str) -> ParsedAction:
    """Parse one action string.

    Raises :class:`ParseError` when no verb can be read or when the arguments
    of a recognised verb cannot be read.  Legality against the current state is
    not checked here.
    """
    text = normalise_action(raw)
    verb = next((v for v in ACTION_VERBS if text.startswith(v + "(")), None)
    if verb is None:
        raise ParseError(f"no action verb in {raw!r}")
    if not text.endswith(")"):
        raise ParseError(f"unbalanced parentheses in {text!r}")

    inner = text[len(verb) + 1 : -1].strip()

    if verb == "propose_trade":
        to_agent, offer, ask = _parse_propose_trade(inner)
        return ParsedAction(verb=verb, to_agent=to_agent, offer=offer, ask=ask)

    if verb in ("accept_trade", "reject_trade", "accept_coalition", "reject_coalition"):
        return ParsedAction(verb=verb, target_id=_parse_id(inner))

    if verb == "form_coalition":
        partners, description = _parse_form_coalition(inner)
        return ParsedAction(verb=verb, partners=partners, description=description)

    # leave_coalition / build_project / pass take no arguments.
    if inner:
        raise ParseError(f"{verb} takes no arguments, got {inner!r}")
    return ParsedAction(verb=verb)


def is_well_formed(raw: str) -> bool:
    """Would the environment be able to read this action?

    This is the format check the training-time reward should use, so that
    "well formed" means exactly one thing across the whole project.  It says
    nothing about whether the action is *legal* -- ``build_project()`` with an
    empty inventory is well formed and will still be refused.  Pricing that is
    the environment's job, where the state is.
    """
    try:
        parse_action(raw)
    except ParseError:
        return False
    return True


# ---------------------------------------------------------------------------
# Argument parsers
# ---------------------------------------------------------------------------


def _parse_id(s: str) -> str:
    out = s.strip().strip("\"'").lstrip("#").strip()
    if not out:
        raise ParseError("missing id")
    if not re.fullmatch(r"[0-9a-fA-F]{4,32}", out):
        raise ParseError(f"{out!r} is not an id")
    return out.lower()


def _parse_agent_name(s: str) -> str:
    name = _AGENT_WORD.sub("", s.strip().strip("\"'")).strip()
    if not name:
        raise ParseError("missing agent id")
    return "ANY" if name.upper() == "ANY" else name.upper()


def _parse_propose_trade(inner: str) -> tuple[str, dict[str, int], dict[str, int]]:
    """``B, {Iron: 1, Coal: 1}, {Stone: 2}`` -> ``("B", {...}, {...})``."""
    if "," not in inner:
        raise ParseError("expected a target agent and two goods bundles")
    head, rest = inner.split(",", 1)
    return _parse_agent_name(head), *_parse_two_bundles(rest)


def _parse_form_coalition(inner: str) -> tuple[tuple[str, ...], str]:
    """``[B, C], share stone for clay`` -> ``(("B", "C"), "share stone for clay")``.

    The description is optional.  v1's format regex required one and penalised
    its absence while the parser accepted it, which is exactly the sort of
    disagreement this module exists to remove.
    """
    if "[" in inner and "]" in inner:
        start, end = inner.index("["), inner.index("]")
        names, description = inner[start + 1 : end], inner[end + 1 :].lstrip(",").strip()
    else:
        names, _, description = inner.partition(",")
        description = description.strip()

    partners = tuple(_parse_agent_name(p) for p in names.split(",") if p.strip())
    if not partners:
        raise ParseError("no partner agents named")
    return partners, description


def _parse_two_bundles(s: str) -> tuple[dict[str, int], dict[str, int]]:
    """Read two consecutive brace literals; either may be empty."""
    bundles: list[dict[str, int]] = []
    depth, current = 0, ""
    for ch in s:
        if ch == "{":
            depth += 1
            current += ch
        elif ch == "}":
            depth -= 1
            current += ch
            if depth == 0:
                bundles.append(_parse_bundle(current))
                current = ""
        elif depth > 0:
            current += ch
    if depth != 0:
        raise ParseError("unbalanced braces in goods bundle")
    if len(bundles) != 2:
        raise ParseError(f"expected 2 goods bundles, found {len(bundles)}")
    return bundles[0], bundles[1]


def _parse_bundle(s: str) -> dict[str, int]:
    """``{Iron: 1, Coal: 2}`` or ``{"Iron": 1}`` or ``{}``.

    Good names are title-cased so ``iron`` and ``IRON`` both read, but they are
    not validated against the catalogue: an unknown good is a legal-but-wrong
    move, and refusing it belongs to the environment alongside every other
    state-dependent rule.
    """
    body = s.strip().lstrip("{").rstrip("}").strip()
    out: dict[str, int] = {}
    if not body:
        return out
    for part in body.split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, val = part.partition(":")
        if not sep:
            raise ParseError(f"expected 'Good: qty', got {part!r}")
        good = key.strip().strip("\"'").title()
        if not good:
            raise ParseError(f"missing good name in {part!r}")
        raw_qty = val.strip().strip("\"'")
        if not re.fullmatch(r"-?\d{1,4}", raw_qty):
            raise ParseError(f"quantity for {good} must be a whole number, got {raw_qty!r}")
        qty = int(raw_qty)
        if abs(qty) > MAX_PARSE_QTY:
            raise ParseError(f"quantity for {good} is out of range: {qty}")
        out[good] = out.get(good, 0) + qty
    return out


# ---------------------------------------------------------------------------
# Documentation generated from the verb list
# ---------------------------------------------------------------------------

_SYNTAX: dict[str, tuple[str, str]] = {
    "propose_trade": (
        "propose_trade(TO, {GOOD: QTY, ...}, {GOOD: QTY, ...})",
        "Offer the first bundle in exchange for the second. TO is an agent id "
        "or ANY. Either bundle may be {} -- an empty second bundle is a gift, "
        "an empty first is a request for one.",
    ),
    "accept_trade": ("accept_trade(TRADE_ID)", "Accept a trade offered to you."),
    "reject_trade": ("reject_trade(TRADE_ID)", "Decline a trade offered to you."),
    "form_coalition": (
        "form_coalition([AGENT, ...], DESCRIPTION)",
        "Invite agents to a coalition. It does nothing until every invitee "
        "accepts. DESCRIPTION is optional.",
    ),
    "accept_coalition": (
        "accept_coalition(COALITION_ID)",
        "Accept a coalition invite.",
    ),
    "reject_coalition": (
        "reject_coalition(COALITION_ID)",
        "Decline a coalition invite, which drops the proposal.",
    ),
    "leave_coalition": (
        "leave_coalition()",
        "Break the coalition you are in. This dissolves it for every member.",
    ),
    "build_project": (
        "build_project()",
        "Build your project. Only works when nothing is missing.",
    ),
    "pass": ("pass()", "Do nothing this round."),
}


#: Terse clarifications for the compact listing. Only where the syntax alone is
#: genuinely ambiguous -- an empty bundle, and the fact that a coalition needs
#: the other side to agree.
_HINTS = {
    "propose_trade": "   TO is an agent or ANY; either bundle may be {}",
    "form_coalition": "   takes effect only once every invitee accepts",
    "build_project": "   only works when nothing is missing",
}


def describe_action_language(indent: str = "  ", *, compact: bool = True) -> str:
    """Render the action list for a prompt, from :data:`ACTION_VERBS`.

    Generated rather than written out, so a verb added to the environment
    cannot go missing from the prompt the model is trained and served on.

    ``compact`` keeps it to one line per verb, which is what the prompt uses.
    The prose descriptions below are for documentation; carrying them in the
    prompt cost about 250 tokens of the per-round budget, which took the
    worst-case prompt over the configured ``max_prompt_length`` and would have
    had GRPO truncating the tail of every observation -- the recent events and
    the "Action:" cue -- without saying so.
    """
    lines = []
    for verb in ACTION_VERBS:
        syntax, blurb = _SYNTAX[verb]
        if compact:
            lines.append(f"{indent}{syntax}{_HINTS.get(verb, '')}")
        else:
            lines.append(f"{indent}{syntax}")
            lines.append(f"{indent}    {blurb}")
    return "\n".join(lines)
