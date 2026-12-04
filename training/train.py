#!/usr/bin/env python3
"""
train.py
--------
GRPO fine-tuning on the Coalition Market, driven entirely by ``config.yaml``.

Why a script and not a notebook
-------------------------------
v1's settings lived in notebook cells, and the notebook in the repository
described a different experiment from the one that produced the reported
number: 60 rollout episodes against 30, three epochs against one,
``max_seq_length`` 1024 against 768, 12 rounds against 10, a merged 16-bit
export against LoRA adapters.  Nothing connected the two -- no config, no run
record, no seed log -- so 14.20 could not be reproduced from the repo.

Everything here reads ``config.yaml``, and every artefact is written beside a
run record naming the commit, the config fingerprint, the dependency versions
and the exact seed ranges.  ``training/train.ipynb`` is a thin wrapper that
calls into this file, so the notebook and the script cannot diverge.

Dry run
-------
``--dry-run`` exercises the whole pipeline -- config, rollout collection,
dataset construction, reward functions, held-out evaluation -- with a scripted
stand-in for the model and no GPU. Use it before spending Kaggle hours::

    python training/train.py --dry-run --inprocess

Stages
------
1. Held-out evaluation of the *base* model, so "before" is measured on the
   same grid as "after" rather than against a random-action baseline.
2. Rollout collection on training seeds, producing ``(prompt, completion,
   env_reward)`` triples.
3. GRPO, with the format reward checking only whether the action is
   *readable* -- legality is priced by the environment, which is the only
   place that knows the game state.
4. Held-out evaluation of the trained model, on seeds disjoint from training.
5. LoRA adapters, both evaluation reports and the run record, written to the
   output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
from collections.abc import Callable

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    _ROOT,
    os.path.join(_ROOT, "environment"),
    os.path.join(_ROOT, "tests"),
    os.path.join(_ROOT, "scripts"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval import quiet_server_logs  # noqa: E402  (scripts/ is on sys.path)

from coalition_market.actions import is_well_formed  # noqa: E402
from coalition_market.config import Config, load_config, run_record  # noqa: E402
from coalition_market.llm_policy import LLMPolicy  # noqa: E402
from coalition_market.prompt import SYSTEM_PROMPT, render_observation  # noqa: E402
from coalition_market.runner import (  # noqa: E402
    EnvClient,
    HttpEnvClient,
    InProcessEnvClient,
    run_episode,
)

log = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Reward functions for GRPO
# ---------------------------------------------------------------------------


def extract_completions(completions) -> list[str]:
    """Pull action text out of whatever shape TRL hands the reward function."""
    out: list[str] = []
    for item in completions:
        if isinstance(item, list):
            text = item[-1].get("content", "") if item else ""
        elif isinstance(item, dict):
            text = item.get("content", "")
        else:
            text = str(item)
        out.append(text.strip())
    return out


def make_reward_functions(config: Config) -> list[Callable]:
    """Build the reward function list from config.

    ``reward_format`` delegates to :func:`coalition_market.actions.is_well_formed`
    -- the same code the server parses with. v1 used a separate regex list that
    disagreed with the parser on 8 of 22 realistic model outputs, rejecting
    gifts and coalitions without descriptions (both legal, and gifts are
    *necessary*) while accepting a negative quantity that drained the
    counterparty.

    The "strategic" bonus -- a flat reward for any non-``pass`` action -- is off
    by default. It paid for activity irrespective of whether the activity was
    legal or useful, and 56% of the actions it rewarded were refused by the
    environment. Activity is not progress, and the environment already prices
    progress.
    """
    weight = config.reward_funcs.format_weight
    penalty = config.reward_funcs.format_penalty

    def reward_format(completions, **kwargs) -> list[float]:
        return [
            weight if is_well_formed(a) else -penalty
            for a in extract_completions(completions)
        ]

    def reward_env(
        completions,
        reward=None,
        agent_id=None,
        state_snapshot=None,
        other_actions=None,
        **kwargs,
    ) -> list[float]:
        """Score each sampled completion live against its pre-step MarketState.

        If snapshot columns are absent (e.g. legacy unit tests), falls back to
        the static rollout ``reward``.  With snapshots present, every one of
        GRPO's ``num_generations`` completions for the same prompt is evaluated
        independently on the actual environment state, so illegal moves,
        valid trades, and goal completions produce distinct within-group
        advantages instead of cancelling out.
        """
        actions = extract_completions(completions)
        if state_snapshot is None or agent_id is None or other_actions is None:
            if reward is None:
                return [0.0] * len(actions)
            if isinstance(reward, (int, float)):
                return [float(reward)] * len(actions)
            return [float(r) for r in reward]

        from market_state import MarketState  # noqa: E402
        from reward import RubricScorer, snapshot_potentials  # noqa: E402
        from server import _rotated_order, apply_action  # noqa: E402

        scorer = RubricScorer()
        scores: list[float] = []
        for idx, (comp, aid, snap_json, others_json) in enumerate(
            zip(actions, agent_id, state_snapshot, other_actions, strict=True)
        ):
            if not snap_json:
                fallback = (
                    float(reward[idx])
                    if isinstance(reward, (list, tuple))
                    else float(reward or 0.0)
                )
                scores.append(fallback)
                continue

            market = MarketState.from_snapshot(json.loads(snap_json))
            round_actions = json.loads(others_json) if others_json else {}
            round_actions[aid] = comp

            market.begin_step()
            prev_potentials = snapshot_potentials(market)
            order = _rotated_order(market.agent_ids, market.current_round)
            action_ok = False
            for a in order:
                ok, _, _ = apply_action(market, a, round_actions.get(a, "pass()"))
                if a == aid:
                    action_ok = ok
            rb = scorer.compute(
                market=market,
                agent_id=aid,
                prev_potentials=prev_potentials,
                action_ok=action_ok,
            )
            scores.append(float(rb.total))
        return scores

    functions: list[Callable] = [reward_format, reward_env]

    if config.reward_funcs.use_strategic_bonus:
        def reward_strategic(completions, **kwargs) -> list[float]:
            return [
                0.3 if (a != "pass()" and is_well_formed(a)) else 0.0
                for a in extract_completions(completions)
            ]

        functions.insert(1, reward_strategic)

    return functions


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


REQUIRED_ENV_MAJOR = 2


def make_env_client(config: Config) -> EnvClient:
    """Connect to the environment, and refuse a version that would lie quietly.

    The check matters more than it looks. A pre-fix server's ``ResetRequest``
    has no ``difficulty`` field, and Pydantic drops unknown fields silently, so
    pointing a training run at a stale deployment returns a complete, cheerful
    run collected entirely from the old fixed, globally infeasible, exploitable
    scenario -- with no error raised anywhere, and a plausible number at the
    end. Failing loudly here is the only place that is cheap.
    """
    if config.env.in_process:
        log.info("environment: in-process FastAPI app (from the working tree)")
        return InProcessEnvClient()

    log.info("environment: %s", config.env.url)
    client = HttpEnvClient(config.env.url)

    health = client.health()
    version = str(health.get("version", "0"))
    major = version.split(".")[0]
    if major != str(REQUIRED_ENV_MAJOR):
        raise SystemExit(
            f"the environment at {config.env.url} reports version {version}, "
            f"but this pipeline needs {REQUIRED_ENV_MAJOR}.x.\n"
            "  A pre-fix server ignores `difficulty` instead of rejecting it, so "
            "rollouts would come from the old fixed scenario and the run would "
            "look fine and mean nothing.\n"
            "  Fix: redeploy the Space from this commit, or set "
            "`env.url: inprocess` in config.yaml to run the environment from "
            "the working tree."
        )

    # Confirm the instance generator is actually reachable through it: a 2.x
    # server must return a seeded instance with a solvability certificate.
    probe = client.reset({"seed": 0, "max_rounds": config.env.max_rounds, "difficulty": 0.0})
    if "session_id" not in probe:
        raise SystemExit(f"environment at {config.env.url} is not answering: {probe}")
    instance = probe.get("info", {}).get("instance") or {}
    client.close({"session_id": probe["session_id"]})
    if "certificate" not in instance or "max_completable" not in instance:
        raise SystemExit(
            f"the environment at {config.env.url} answered /reset without an "
            "instance certificate, so it is not serving generated instances.\n"
            "  Redeploy the Space from this commit, or use `env.url: inprocess`."
        )
    log.info(
        "environment ok: version %s, instance generator live "
        "(seed 0 difficulty 0.0 -> max_completable %s)",
        version,
        instance["max_completable"],
    )
    return client


# ---------------------------------------------------------------------------
# Cost, before it is spent
# ---------------------------------------------------------------------------

#: Rough seconds per generation for a 4-bit 1.5B model on a T4, ~48 new tokens.
#: A range, because batch size, prompt length and thermal throttling all move
#: it; it is here to put a run on the right side of an hour, not to be precise.
T4_SECONDS_PER_GENERATION = (0.8, 2.5)

#: Past this, warn. A Kaggle session is 12 hours and the weekly GPU budget is
#: 30, so a quiet four-hour evaluation is the kind of thing you want to know
#: about at startup rather than discover at hour three.
GENERATION_WARN_THRESHOLD = 6000


def report_generation_budget(
    config: Config, n_agents: int, episodes: int, *, base_eval: bool
) -> int:
    """Log how many model calls this run will make, and roughly how long.

    v1 reported a 56-minute run and no budget at all, which is fine until an
    evaluation grid sized for scripted policies gets pointed at a model: the
    full 40-seed by 5-difficulty grid is 9,600 generations a pass, and two
    passes is most of a day on a T4. Printing the number first makes that a
    decision instead of a surprise.
    """
    per_episode = config.env.max_rounds * n_agents
    rollout = episodes * per_episode
    eval_episodes = len(config.eval.model_seed_list()) * len(
        config.eval.model_difficulties
    )
    eval_passes = 2 if base_eval else 1
    evaluation = eval_episodes * per_episode * eval_passes * config.eval.repeats
    total = rollout + evaluation

    low = total * T4_SECONDS_PER_GENERATION[0] / 3600
    high = total * T4_SECONDS_PER_GENERATION[1] / 3600

    log.info("generation budget (model calls, excluding GRPO's own sampling):")
    log.info("  rollouts     %6d  (%d episodes x %d agent-steps)", rollout, episodes, per_episode)
    log.info(
        "  evaluation   %6d  (%d episodes x %d passes)",
        evaluation,
        eval_episodes,
        eval_passes,
    )
    log.info("  total        %6d  -> roughly %.1f-%.1f h of T4 generation", total, low, high)
    log.info(
        "  GRPO adds %d generations per step on top (num_generations=%d)",
        config.grpo.num_generations,
        config.grpo.num_generations,
    )
    if total > GENERATION_WARN_THRESHOLD:
        log.warning(
            "that is above %d generations. To cut it: lower rollout.episodes, "
            "or shrink eval.model_seeds / eval.model_difficulties in config.yaml.",
            GENERATION_WARN_THRESHOLD,
        )
    return total


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------


def collect_rollouts(
    config: Config, client: EnvClient, policy, *, episodes: int | None = None
) -> tuple[list[dict], list[dict]]:
    """Play training episodes and return ``(samples, episode_rows)``.

    Seeds come from the training range only, sampled deterministically from the
    GRPO seed so a rerun of the same config sees the same episodes.
    """
    episodes = episodes if episodes is not None else config.rollout.episodes
    rng = random.Random(config.grpo.seed)
    train_seeds = config.instances.train_seed_list()
    difficulties = list(config.instances.train_difficulties)

    samples: list[dict] = []
    rows: list[dict] = []

    for index in range(episodes):
        seed = rng.choice(train_seeds)
        difficulty = difficulties[index % len(difficulties)]
        if hasattr(policy, "reset"):
            policy.reset()
        result = run_episode(
            client,
            policy,
            seed=seed,
            difficulty=difficulty,
            max_rounds=config.env.max_rounds,
            collect_samples=True,
            render_prompt=render_observation,
        )
        samples.extend(result.samples)
        rows.append(result.as_row())
        if (index + 1) % 10 == 0:
            recent = rows[-10:]
            log.info(
                "rollout %d/%d | last 10: welfare %.2f, completion %.0f%%, invalid %.0f%% | %d samples",
                index + 1,
                episodes,
                statistics.fmean(r["total_reward"] for r in recent),
                100 * statistics.fmean(r["completion_rate"] for r in recent),
                100 * statistics.fmean(r["invalid_action_rate"] for r in recent),
                len(samples),
            )

    return samples, rows


def build_dataset(samples: list[dict]):
    from datasets import Dataset

    return Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": s["prompt"]},
                ],
                "completion": s["completion"],
                "reward": float(s["reward"]),
                "agent_id": s.get("agent_id", ""),
                "state_snapshot": s.get("state_snapshot", ""),
                "other_actions": s.get("other_actions", "{}"),
            }
            for s in samples
        ]
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_model(config: Config):
    """Load the base model with Unsloth and attach LoRA adapters."""
    import torch
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise SystemExit(
            "no CUDA device found. Training needs a GPU; use --dry-run to "
            "exercise the pipeline without one."
        )
    log.info("GPU: %s", torch.cuda.get_device_name(0))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model.base,
        max_seq_length=config.model.max_seq_length,
        dtype=None,
        load_in_4bit=config.model.load_in_4bit,
        token=os.getenv("HF_TOKEN"),
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora.r,
        target_modules=list(config.lora.target_modules),
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config.grpo.seed,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info(
        "model loaded | trainable %s / %s (%.2f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100 * trainable / total,
    )
    return model, tokenizer


def make_model_policy(model, tokenizer, config: Config) -> LLMPolicy:
    """A policy that generates with ``model.generate`` and a KV cache.

    Direct generation rather than a ``transformers`` pipeline: the pipeline's
    batching and post-processing cost 2-3x on single short completions, and
    actions are about 15 tokens.
    """
    import torch

    def generate(messages: list[dict]) -> str:
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=config.rollout.max_new_tokens,
                temperature=config.rollout.temperature,
                do_sample=True,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            out[0, input_ids.shape[-1] :], skip_special_tokens=True
        )

    # Local generation is GPU-bound, so threading the four agents only adds
    # contention; the HTTP-backed policy is the one that benefits.
    return LLMPolicy(generate=generate, parallel=False, name=config.model.base)


class ScriptedStandIn:
    """A stand-in generator for ``--dry-run``.

    Emits a realistic mix: mostly well-formed actions, some prose, some
    malformed syntax -- so the reward functions, the dataset builder and the
    emission report all see the shapes they will see in a real run.
    """

    SHAPES = (
        "pass()",
        "build_project()",
        "propose_trade(B, {Iron: 1}, {Stone: 1})",
        "propose_trade(ANY, {Wood: 2}, {})",
        "form_coalition([B, C], share what we can)",
        "accept_trade(abc12345)",
        "I think I should wait and see what B does.",
        "propose_trade(B, {Iron: 1}",
        "```\npass()\n```",
    )

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, messages: list[dict]) -> str:
        return self.rng.choice(self.SHAPES)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_grpo(model, tokenizer, dataset, config: Config, output_dir: str):
    import torch
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    FastLanguageModel.for_training(model)
    grpo = config.grpo

    args = GRPOConfig(
        output_dir=os.path.join(output_dir, "checkpoints"),
        num_train_epochs=grpo.num_train_epochs,
        per_device_train_batch_size=grpo.per_device_train_batch_size,
        gradient_accumulation_steps=grpo.gradient_accumulation_steps,
        learning_rate=grpo.learning_rate,
        warmup_ratio=grpo.warmup_ratio,
        lr_scheduler_type=grpo.lr_scheduler_type,
        max_grad_norm=grpo.max_grad_norm,
        num_generations=grpo.num_generations,
        max_prompt_length=grpo.max_prompt_length,
        max_completion_length=grpo.max_completion_length,
        beta=grpo.beta,
        optim=grpo.optim,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=grpo.logging_steps,
        save_steps=grpo.save_steps,
        save_total_limit=grpo.save_total_limit,
        report_to="none",
        seed=grpo.seed,
        dataloader_num_workers=0,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=make_reward_functions(config),
        args=args,
        train_dataset=dataset,
    )
    result = trainer.train()
    log.info(
        "training complete | loss %.4f | steps %d",
        result.training_loss,
        result.global_step,
    )
    return {"training_loss": result.training_loss, "global_step": result.global_step}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the pipeline with a scripted stand-in and no GPU",
    )
    ap.add_argument("--inprocess", action="store_true", help="run the env locally")
    ap.add_argument("--episodes", type=int, default=None, help="override rollout count")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument(
        "--eval-seeds",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        default=None,
        help="override the held-out eval range",
    )
    ap.add_argument("--push", action="store_true", help="push adapters to the Hub")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    # The environment server and the HTTP client log a line per request, which
    # buries the training progress under thousands of 200 OKs.
    quiet_server_logs()

    config = load_config(args.config)
    if args.inprocess or args.dry_run:
        config.env.url = "inprocess"
    if args.dry_run and not args.eval_seeds:
        # A dry run is a smoke test of the pipeline, not a measurement: shrink
        # the held-out grid so it finishes in seconds instead of sweeping the
        # full 40 seeds x 5 difficulties x 5 policies.
        start = config.instances.eval_seeds[0]
        config.instances.eval_seeds = [start, start + 3]
        config.instances.eval_difficulties = [0.0, 0.5]
        config.eval.model_seeds = [start, start + 2]
        config.eval.model_difficulties = [0.0]
        config.validate()
    if args.eval_seeds:
        config.instances.eval_seeds = list(args.eval_seeds)
        config.validate()
    os.makedirs(args.output_dir, exist_ok=True)
    log.info(
        "config %s (fingerprint %s)", config.source_path, config.fingerprint()
    )
    log.info(
        "train seeds %s (%d) | eval seeds %s (%d) | overlap %d",
        list(config.instances.train_seeds),
        len(config.instances.train_seed_list()),
        list(config.instances.eval_seeds),
        len(config.instances.eval_seed_list()),
        len(config.instances.overlap()),
    )

    client = make_env_client(config)

    probe = client.reset({"seed": 0, "max_rounds": config.env.max_rounds})
    n_agents = len(probe.get("agent_ids") or probe.get("observations") or [1, 2, 3, 4])
    client.close({"session_id": probe["session_id"]})
    report_generation_budget(
        config,
        n_agents,
        args.episodes if args.episodes is not None else config.rollout.episodes,
        base_eval=not args.skip_base_eval,
    )

    if args.dry_run:
        model = tokenizer = None
        policy = LLMPolicy(
            generate=ScriptedStandIn(config.grpo.seed), parallel=False, name="stand-in"
        )
    else:
        model, tokenizer = load_model(config)
        policy = make_model_policy(model, tokenizer, config)

    artefacts: dict[str, object] = {}

    # --- 1. before, on the held-out grid -------------------------------
    if not args.skip_base_eval:
        from eval import evaluate  # noqa: E402  (scripts/ is on sys.path)

        log.info("evaluating the base model on held-out instances")
        before = evaluate(config, extra_policies={"model": policy}, client=client)
        _write(os.path.join(args.output_dir, "eval_before.json"), before)
        artefacts["eval_before"] = "eval_before.json"

    # --- 2. rollouts ---------------------------------------------------
    log.info("collecting rollouts")
    samples, rollout_rows = collect_rollouts(
        config, client, policy, episodes=args.episodes
    )
    log.info("collected %d samples from %d episodes", len(samples), len(rollout_rows))
    _write(os.path.join(args.output_dir, "rollouts.json"), rollout_rows)

    # --- 3. GRPO -------------------------------------------------------
    if args.dry_run:
        log.info("dry run: checking the reward functions against the samples")
        functions = make_reward_functions(config)
        head = samples[:64]
        batch = [[{"role": "assistant", "content": s["completion"]}] for s in head]
        reward_kwargs = {
            "reward": [s["reward"] for s in head],
            "agent_id": [s.get("agent_id", "") for s in head],
            "state_snapshot": [s.get("state_snapshot", "") for s in head],
            "other_actions": [s.get("other_actions", "{}") for s in head],
        }
        scored = {
            fn.__name__: fn(batch, **reward_kwargs)
            for fn in functions
        }
        for name, values in scored.items():
            log.info(
                "  %s: mean %.3f over %d completions",
                name,
                statistics.fmean(values),
                len(values),
            )
        training_stats = {"dry_run": True}
    else:
        dataset = build_dataset(samples)
        log.info("dataset: %d rows", len(dataset))
        training_stats = train_grpo(
            model, tokenizer, dataset, config, args.output_dir
        )

    # --- 4. after, same grid -------------------------------------------
    from eval import evaluate  # noqa: E402

    log.info("evaluating on held-out instances")
    if not args.dry_run:
        from unsloth import FastLanguageModel

        FastLanguageModel.for_inference(model)
    policy.reset()
    after = evaluate(config, extra_policies={"model": policy}, client=client)
    _write(os.path.join(args.output_dir, "eval_after.json"), after)
    artefacts["eval_after"] = "eval_after.json"

    # --- 5. adapters and the record ------------------------------------
    if not args.dry_run:
        adapter_dir = os.path.join(args.output_dir, "adapters")
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        log.info("LoRA adapters saved to %s", adapter_dir)
        artefacts["adapters"] = "adapters"
        if args.push:
            repo = config.model.output_repo
            model.push_to_hub(repo, token=os.getenv("HF_TOKEN"))
            tokenizer.push_to_hub(repo, token=os.getenv("HF_TOKEN"))
            log.info("pushed to https://huggingface.co/%s", repo)
            artefacts["hub_repo"] = repo

    record = run_record(
        config,
        stage="train",
        dry_run=args.dry_run,
        rollout_episodes=len(rollout_rows),
        rollout_samples=len(samples),
        training=training_stats,
        emission_report=policy.report(),
        artefacts=artefacts,
    )
    _write(os.path.join(args.output_dir, "run_record.json"), record)

    log.info("done. artefacts in %s", os.path.abspath(args.output_dir))
    log.info(
        "compare with: python scripts/eval.py --compare %s %s",
        os.path.join(args.output_dir, "eval_before.json"),
        os.path.join(args.output_dir, "eval_after.json"),
    )
    return 0


def _write(path: str, payload) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
