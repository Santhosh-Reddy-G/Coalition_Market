"""
llm_policy.py
-------------
Turn any text generator into a policy the runner can play.

One class, two backends.  :class:`LLMPolicy` wraps a ``generate(messages) ->
str`` callable, so the same policy object is used by:

* the training notebook, with the model in GPU memory;
* ``scripts/eval.py``, against an OpenAI-compatible HTTP endpoint;
* ``agent/inference.py``, the deployed runner.

All three therefore send the prompt from :mod:`coalition_market.prompt` and
parse the reply the same way.  In v1 the notebook and the runner had different
prompts and different parsers, so the model was evaluated under conditions the
deployment never reproduced.

The policy records what it emitted and what the environment made of it, which
is the data behind the one question the v1 write-up could not answer: did the
model learn to negotiate, or to emit one valid-looking verb more reliably?
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from coalition_market.actions import is_well_formed, normalise_action
from coalition_market.prompt import SYSTEM_PROMPT, render_observation

__all__ = ["ChatGenerator", "LLMPolicy", "OpenAICompatibleGenerator"]

#: ``generate(messages) -> completion text``
ChatGenerator = Callable[[list[dict]], str]


@dataclass
class LLMPolicy:
    """Ask a language model for one action per agent, per round.

    ``history_turns`` keeps a short sliding window of each agent's own previous
    exchanges.  Keep it small: the observation already carries everything
    decision-relevant, and a long history mostly spends prompt budget on stale
    market state.

    Set ``parallel`` when the generator is network-bound, which overlaps the
    four agents' calls.  Leave it off for a local model, where the calls
    contend for the same GPU and threading only adds overhead.
    """

    generate: ChatGenerator
    history_turns: int = 1
    parallel: bool = False
    fallback: str = "pass()"
    name: str = "model"

    #: Per-agent conversation history, trimmed to ``history_turns``.
    _history: dict[str, list[dict]] = field(default_factory=dict, repr=False)
    #: Every raw completion, in order, for the action-distribution report.
    emitted: list[str] = field(default_factory=list, repr=False)
    #: Counts of well-formed vs unreadable completions.
    well_formed: int = 0
    unreadable: int = 0
    generation_errors: int = 0

    # ------------------------------------------------------------------

    def __call__(
        self, observations: Mapping[str, dict], round_index: int
    ) -> dict[str, str]:
        agents = list(observations)
        if self.parallel and len(agents) > 1:
            return self._decide_parallel(observations, agents)
        return {agent: self._decide(observations[agent], agent) for agent in agents}

    # ------------------------------------------------------------------

    def _decide_parallel(
        self, observations: Mapping[str, dict], agents: Sequence[str]
    ) -> dict[str, str]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            futures = {
                agent: pool.submit(self._decide, observations[agent], agent)
                for agent in agents
            }
            return {agent: future.result() for agent, future in futures.items()}

    def _decide(self, obs: Mapping[str, object], agent_id: str) -> str:
        user = render_observation(obs, agent_id)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self._history.get(agent_id, []),
            {"role": "user", "content": user},
        ]

        try:
            raw = self.generate(messages) or ""
        except Exception:
            # A generation failure is an infrastructure fact, not a policy
            # choice, so it is counted separately rather than scored as a bad
            # action. v1 silently returned pass() here, which quietly inflated
            # the pass rate whenever the endpoint was flaky.
            self.generation_errors += 1
            return self.fallback

        action = normalise_action(raw) or self.fallback
        self.emitted.append(action)
        if is_well_formed(action):
            self.well_formed += 1
        else:
            self.unreadable += 1

        if self.history_turns > 0:
            turns = self._history.setdefault(agent_id, [])
            turns.extend(
                [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": action},
                ]
            )
            del turns[: max(0, len(turns) - 2 * self.history_turns)]

        return action

    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear history between episodes; counters persist for the report."""
        self._history.clear()

    def report(self) -> dict:
        """What the model emitted, as the action-distribution figure needs it."""
        total = self.well_formed + self.unreadable
        verbs = Counter(
            action.split("(", 1)[0] if "(" in action else "unreadable"
            for action in self.emitted
        )
        return {
            "completions": total,
            "well_formed": self.well_formed,
            "unreadable": self.unreadable,
            "well_formed_rate": round(self.well_formed / max(total, 1), 4),
            "generation_errors": self.generation_errors,
            "verb_counts": dict(verbs.most_common()),
            "verb_shares": {
                verb: round(count / max(total, 1), 4)
                for verb, count in verbs.most_common()
            },
        }


# ---------------------------------------------------------------------------
# HTTP backend
# ---------------------------------------------------------------------------


class OpenAICompatibleGenerator:
    """Chat completions over any OpenAI-shaped endpoint.

    Covers the hosted APIs, a local vLLM or TGI server, and Hugging Face
    inference endpoints, which is enough that the eval harness never needs a
    GPU of its own.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 48,
        timeout: float = 60.0,
    ):
        import os

        from openai import OpenAI

        key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("HF_TOKEN")
        if not key:
            raise RuntimeError(
                "no API key: set OPENAI_API_KEY, or HF_TOKEN for a Hugging Face endpoint"
            )
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def __call__(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
