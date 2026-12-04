#!/usr/bin/env python3
"""
eval.py
-------
Evaluate policies on held-out instances and report what they actually did.

What this fixes
---------------
v1's evaluation reported one number -- mean episode reward, 9.12 to 14.20 --
computed on the same fixed scenario it trained on, with no confidence interval,
one baseline (random), and no record of what the model emitted.  Goals
completed sat at 0.00 in every condition and the write-up attributed that to a
metric bug.  It was not a metric bug; the reward was gameable and reward was
the headline.

So this harness reports, over seeds disjoint from training:

* **completion rate** as the headline, scored against the instance's *provable*
  maximum rather than the agent count, because on a contested instance four of
  four is impossible and grading against it understates a perfect run;
* bootstrap confidence intervals, because a mean over 10 episodes with no
  interval is not a result;
* a **difficulty sweep**, so generalisation is visible rather than assumed;
* **four baselines**, including a competent heuristic -- beating random says
  very little when random scored 9.12 by stumbling into an exploit;
* the **action-type distribution**, which is the only thing that answers "did
  it learn to negotiate, or to emit one valid-looking verb more reliably?";
* the invalid-action rate, split into unreadable syntax and illegal moves.

Usage::

    python scripts/eval.py                                  # baselines only
    python scripts/eval.py --model gpt-4.1-mini             # + a hosted model
    python scripts/eval.py --model Qwen/... --base-url http://localhost:8000/v1
    python scripts/eval.py --out assets/eval_before.json
    python scripts/eval.py --compare assets/eval_before.json assets/eval_after.json

``evaluate()`` is importable, so the training notebook can pass a policy that
wraps the model already in GPU memory instead of serving it over HTTP.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "environment"), os.path.join(_ROOT, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from policies import POLICY_REGISTRY  # noqa: E402

from coalition_market.config import Config, load_config, run_record  # noqa: E402
from coalition_market.prompt import render_observation  # noqa: E402
from coalition_market.runner import (  # noqa: E402
    EnvClient,
    EpisodeResult,
    HttpEnvClient,
    InProcessEnvClient,
    run_episode,
)


def quiet_server_logs() -> None:
    """Silence the environment server and HTTP client chatter.

    Scoped to the named loggers rather than ``logging.disable``: a module that
    globally disables a level as an import side effect silences whatever
    imports it, which is exactly what happened when ``training/train.py``
    imported this file and lost its own progress output.
    """
    for name in (
        "server",
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "httpx",
        "httpx2",
        "httpcore",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


HEADLINE = "completion_rate"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float], confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean.

    Bootstrap rather than a t-interval because completion counts are small
    integers on a bounded scale and are nowhere near normal, especially at the
    ends of the difficulty sweep where almost every episode scores 0 or 1.
    """
    if len(values) < 2:
        single = float(values[0]) if values else 0.0
        return single, single
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        statistics.fmean(values[rng.randrange(n)] for _ in range(n))
        for _ in range(resamples)
    )
    tail = (1.0 - confidence) / 2.0
    lo = means[max(0, int(tail * resamples) - 1)]
    hi = means[min(resamples - 1, int((1.0 - tail) * resamples))]
    return round(lo, 4), round(hi, 4)


def _aggregate(results: Sequence[EpisodeResult], confidence: float) -> dict:
    def stat(extract: Callable[[EpisodeResult], float], key: str) -> dict:
        values = [float(extract(r)) for r in results]
        lo, hi = bootstrap_ci(values, confidence)
        return {
            f"{key}_mean": round(statistics.fmean(values), 4),
            f"{key}_ci_low": lo,
            f"{key}_ci_high": hi,
        }

    action_types: dict[str, int] = {}
    for result in results:
        for kind, count in result.action_types.items():
            action_types[kind] = action_types.get(kind, 0) + count
    total_actions = sum(action_types.values()) or 1

    return {
        "episodes": len(results),
        **stat(lambda r: r.completion_rate, "completion_rate"),
        **stat(lambda r: r.completions, "completions"),
        **stat(lambda r: r.total_reward, "social_welfare"),
        **stat(lambda r: r.trades_completed, "trades_completed"),
        **stat(lambda r: r.invalid_action_rate, "invalid_action_rate"),
        **stat(lambda r: r.rounds, "rounds"),
        "betrayals_total": sum(r.betrayals for r in results),
        "coalitions_activated_total": sum(r.coalitions_activated for r in results),
        "conservation_held_everywhere": all(r.conservation_held for r in results),
        "action_types": action_types,
        "action_shares": {
            kind: round(count / total_actions, 4)
            for kind, count in sorted(
                action_types.items(), key=lambda kv: -kv[1]
            )
        },
        "done_reasons": {
            reason: sum(1 for r in results if r.done_reason == reason)
            for reason in sorted({r.done_reason for r in results})
        },
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def build_policy(name: str, instance: Mapping[str, object], seed: int):
    """Instantiate a registered scripted policy, fresh, for one episode."""
    cls = POLICY_REGISTRY[name]
    if name == "cooperative":
        return cls(instance["certificate"])  # type: ignore[index]
    if name == "random_pool":
        return cls(seed=seed)  # type: ignore[call-arg]
    return cls()


def evaluate(
    config: Config,
    *,
    extra_policies: Mapping[str, object] | None = None,
    client: EnvClient | None = None,
    difficulties: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    progress: bool = True,
) -> dict:
    """Run every policy over the held-out grid and aggregate.

    ``extra_policies`` maps a name to a policy object, for anything not in the
    scripted registry -- typically an :class:`~coalition_market.llm_policy.LLMPolicy`
    the caller already holds. Those objects are reused across episodes, with
    ``reset()`` called between them when they define it, so their cumulative
    report (what the model emitted) survives the whole sweep.
    """
    client = client or (
        InProcessEnvClient()
        if config.env.in_process
        else HttpEnvClient(config.env.url)
    )
    difficulties = list(
        difficulties if difficulties is not None else config.instances.eval_difficulties
    )
    seeds = list(seeds if seeds is not None else config.instances.eval_seed_list())
    extra_names = list((extra_policies or {}).keys())
    names = list(config.eval.baselines) + extra_names

    # LLM policies get a smaller grid. A scripted policy costs microseconds an
    # episode; a model costs one generation per agent per round, so the full
    # grid is thousands of generations per pass. Sizing both the same is how an
    # evaluation ends up costing more GPU time than the training it evaluates.
    model_seeds = set(config.eval.model_seed_list())
    model_difficulties = set(config.eval.model_difficulties)

    per_cell: dict[str, dict[str, list[EpisodeResult]]] = {n: {} for n in names}

    for difficulty in difficulties:
        for seed in seeds:
            body = {
                "seed": seed,
                "max_rounds": config.env.max_rounds,
                "difficulty": difficulty,
            }
            probe = client.reset(body)
            if "session_id" not in probe:
                raise SystemExit(f"/reset refused {body}: {probe}")
            instance = probe.get("info", {}).get("instance", {})
            client.close({"session_id": probe["session_id"]})

            for name in names:
                is_model = bool(extra_policies) and name in extra_policies
                if is_model and (
                    seed not in model_seeds or difficulty not in model_difficulties
                ):
                    continue
                for repeat in range(config.eval.repeats):
                    if is_model:
                        policy = extra_policies[name]
                        if hasattr(policy, "reset"):
                            policy.reset()  # type: ignore[attr-defined]
                    else:
                        policy = build_policy(name, instance, seed + 7919 * repeat)
                    result = run_episode(
                        client,
                        policy,
                        seed=seed,
                        difficulty=difficulty,
                        max_rounds=config.env.max_rounds,
                        render_prompt=render_observation,
                    )
                    per_cell[name].setdefault(str(difficulty), []).append(result)
        if progress:
            print(f"  ... difficulty {difficulty} done", file=sys.stderr)

    report: dict[str, object] = {
        "record": run_record(
            config,
            eval_seeds=[seeds[0], seeds[-1]] if seeds else [],
            eval_difficulties=difficulties,
            model_seeds=list(config.eval.model_seeds),
            model_difficulties=list(config.eval.model_difficulties),
            policies=names,
            scripted_policies=list(config.eval.baselines),
            model_policies=extra_names,
        ),
        "headline": HEADLINE,
        "policies": {},
    }

    for name in names:
        by_difficulty = {
            difficulty: _aggregate(results, config.eval.confidence)
            for difficulty, results in per_cell[name].items()
        }
        pooled = [r for results in per_cell[name].values() for r in results]
        if not pooled:
            continue
        entry = {
            "overall": _aggregate(pooled, config.eval.confidence),
            "by_difficulty": by_difficulty,
            # Named explicitly so a reader never compares a model measured on
            # 16 episodes against a baseline measured on 200 without noticing.
            "grid": (
                "model" if name in extra_names else "scripted",
            )[0],
            "episodes": len(pooled),
        }
        policy = (extra_policies or {}).get(name)
        if policy is not None and hasattr(policy, "report"):
            entry["emission_report"] = policy.report()  # type: ignore[attr-defined]
        report["policies"][name] = entry  # type: ignore[index]

    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(report: Mapping[str, object]) -> str:
    policies: Mapping[str, dict] = report["policies"]  # type: ignore[assignment]
    record: Mapping[str, object] = report["record"]  # type: ignore[assignment]
    difficulties = sorted(
        {d for p in policies.values() for d in p["by_difficulty"]}, key=float
    )

    lines = [
        f"Held-out evaluation  |  commit {str(record.get('git_commit'))[:8]}"
        f"{' (dirty)' if record.get('git_dirty') else ''}"
        f"  |  config {record.get('config_fingerprint')}",
        f"Scripted grid: seeds {record.get('eval_seeds')} x "
        f"difficulties {record.get('eval_difficulties')}",
        f"Model grid:    seeds {record.get('model_seeds')} x "
        f"difficulties {record.get('model_difficulties')}",
        "",
        "Completion rate against the provable maximum, with "
        f"{int(100 * 0.95)}% bootstrap CI:",
        "",
    ]

    width = 19
    header = f"  {'policy':14}" + "".join(
        f"d={d}".rjust(width) for d in difficulties
    )
    lines += [header, "  " + "-" * (len(header) - 2)]
    for name, entry in sorted(
        policies.items(),
        key=lambda kv: -kv[1]["overall"]["completion_rate_mean"],
    ):
        row = f"  {name:14}"
        for difficulty in difficulties:
            cell = entry["by_difficulty"].get(difficulty)
            if not cell:
                row += "-".rjust(width)
                continue
            # Mean with its interval, e.g. " 84% [72-97]".
            row += (
                f"{cell['completion_rate_mean']:.0%}"
                f" [{cell['completion_rate_ci_low']:.0%}-{cell['completion_rate_ci_high']:.0%}]"
            ).rjust(width)
        lines.append(row)

    lines += ["", "  Pooled over all difficulties:", ""]
    lines.append(
        f"  {'policy':14} {'compl.':>9} {'welfare':>9} {'trades':>8} {'invalid':>9} "
        f"{'rounds':>8}   episodes"
    )
    lines.append("  " + "-" * 74)
    for name, entry in sorted(
        policies.items(), key=lambda kv: -kv[1]["overall"]["completion_rate_mean"]
    ):
        o = entry["overall"]
        lines.append(
            f"  {name:14} {o['completion_rate_mean']:>8.0%} "
            f"{o['social_welfare_mean']:>9.2f} {o['trades_completed_mean']:>8.2f} "
            f"{o['invalid_action_rate_mean']:>8.0%} {o['rounds_mean']:>8.1f}"
            f"   n={entry.get('episodes', o['episodes'])}"
        )

    for name, entry in policies.items():
        shares = entry["overall"]["action_shares"]
        top = ", ".join(f"{k} {v:.0%}" for k, v in list(shares.items())[:5])
        lines.append(f"\n  {name} action mix: {top}")
        emission = entry.get("emission_report")
        if emission:
            lines.append(
                f"  {name} emissions: {emission['well_formed_rate']:.0%} well formed, "
                f"{emission['unreadable']} unreadable, "
                f"{emission['generation_errors']} generation errors"
            )
            verb_shares = ", ".join(
                f"{k} {v:.0%}" for k, v in list(emission["verb_shares"].items())[:5]
            )
            lines.append(f"  {name} verbs emitted: {verb_shares}")

    if not all(
        entry["overall"]["conservation_held_everywhere"] for entry in policies.values()
    ):
        lines.append("\n  WARNING: goods conservation was violated in some episode.")

    return "\n".join(lines)


def compare(before_path: str, after_path: str) -> str:
    with open(before_path) as handle:
        before = json.load(handle)
    with open(after_path) as handle:
        after = json.load(handle)

    names = sorted(set(before["policies"]) | set(after["policies"]))
    lines = [
        "  Completion rate, held-out:",
        "",
        f"  {'policy':14} {'before':>18} {'after':>18}",
        "  " + "-" * 52,
    ]
    for name in names:

        def cell(report: Mapping[str, object], key: str = name) -> str:
            entry = report["policies"].get(key)  # type: ignore[index]
            if not entry:
                return "-"
            o = entry["overall"]
            return (
                f"{o['completion_rate_mean']:.0%} "
                f"[{o['completion_rate_ci_low']:.0%},{o['completion_rate_ci_high']:.0%}]"
            )

        lines.append(f"  {name:14} {cell(before):>18} {cell(after):>18}")

    lines += [
        "",
        f"  before: commit {str(before['record'].get('git_commit'))[:8]}"
        f"  config {before['record'].get('config_fingerprint')}",
        f"  after:  commit {str(after['record'].get('git_commit'))[:8]}"
        f"  config {after['record'].get('config_fingerprint')}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--model", default=None, help="model id to evaluate as a policy")
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--inprocess", action="store_true", help="ignore env.url, run locally")
    ap.add_argument("--seeds", type=int, nargs=2, metavar=("START", "STOP"))
    ap.add_argument("--difficulties", type=float, nargs="+")
    ap.add_argument("--out", help="write the full report as JSON")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = ap.parse_args(argv)
    quiet_server_logs()

    if args.compare:
        print(compare(*args.compare))
        return 0

    config = load_config(args.config)
    if args.inprocess:
        config.env.url = "inprocess"
    if args.seeds:
        config.instances.eval_seeds = [args.seeds[0], args.seeds[1]]
        config.validate()

    extra: dict[str, object] = {}
    if args.model:
        from coalition_market.llm_policy import LLMPolicy, OpenAICompatibleGenerator

        extra["model"] = LLMPolicy(
            generate=OpenAICompatibleGenerator(
                model=args.model,
                base_url=args.base_url,
                temperature=config.rollout.temperature,
                max_tokens=config.rollout.max_new_tokens,
            ),
            parallel=True,
            name=args.model,
        )

    report = evaluate(config, extra_policies=extra, difficulties=args.difficulties)
    print(render(report))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"\n  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
