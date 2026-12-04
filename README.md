# Coalition Market

[![CI](https://github.com/Santhosh-Reddy-G/Coalition_Market/actions/workflows/ci.yml/badge.svg)](https://github.com/Santhosh-Reddy-G/Coalition_Market/actions/workflows/ci.yml)

A multi-agent negotiation environment for LLM agents, and a GRPO fine-tuning
pipeline for it. Four agents hold incomplete inventories, each has a private
construction project, and none can finish alone. They trade, form coalitions,
and race a round limit.

Built for the OpenEnv Hackathon 2026, Theme 1 (Multi-Agent Interactions).

**The honest headline:** version 1 of this environment had a reward function
that paid **+40.80 for one `form_coalition` call followed by eleven `pass()`
calls**, and **+0.90 for playing the game well**. The reported "+55.7% reward
improvement under GRPO" was measured on that scale, which is why goals
completed sat at 0.00 in every condition. Finding that, proving it, and fixing
it is what this repository is now about.

---

## The exploit, and the fix

Same harness, same policies, only the rules differ between the columns. Both
numbers are regenerated from git, not transcribed:

```bash
git checkout <v1-sha> -- environment/      # old rules, current harness
python scripts/measure_exploits.py --out assets/exploits_v1.json
git checkout HEAD -- environment/
python scripts/measure_exploits.py --out assets/exploits_v2.json
python scripts/measure_exploits.py --compare assets/exploits_v1.json assets/exploits_v2.json
```

| policy | v1 | v2 |
| --- | --- | --- |
| `coalition_farm` — one invite, then eleven `pass()` | **+40.80** | −2.40 |
| `coalition_churn` — form, leave, repeat | **+40.80** | −4.20 |
| `random_pool` — the original random baseline | +7.20 | −3.61 |
| `cooperative` — execute the certificate, then build | +0.90 | **+2.00** |
| `negative_theft` — `propose_trade(B, {Iron: -5}, {})` | −1.70, **21 trades executed** | −4.80, 0 executed |
| `ping_pong` — re-trigger the progress payment | −2.10 | −2.39 |
| `all_pass` | −2.40 | −2.40 |
| `build_spam` | −2.40 | −4.80 |
| **margin over the best degenerate policy** | **−39.90** | **+4.39** |

Mean over seeds 0–4 × difficulties 0.0/0.25/0.5/0.75/1.0, `max_rounds=12`.

The causes, each now a named test in `tests/test_exploits.py`:

- the coalition bonus was **+0.30 per partner per round, forever**, with no
  cap, no consent and no requirement that the coalition do anything — +10.80
  an episode against +1.00 for building;
- `trade_progress` paid +0.10 when a shortfall closed and never clawed it back,
  so two agents could pass one unit back and forth and bill for it each round;
- the betrayal penalty was charged to whichever member someone *else* had
  conscripted, not to the agent who acted;
- `propose_trade(B, {Iron: -5}, {Stone: 1})` passed validation, because
  `inv.get(good, 0) < qty` is false for any negative quantity, and on
  acceptance moved 5 Iron **out** of the counterparty.

**What replaced it.** Progress is now potential-based: `0.5 × (φ(s′) − φ(s))`
where φ is the fraction of the goal the agent's holdings cover. By
[Ng, Harada and Russell (1999)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)
a shaping term of that form leaves the optimal policy unchanged, so it is a
dense signal that provably cannot invent a new best strategy — and it is
symmetric, so the ping-pong farm is impossible by construction rather than
patched. The coalition bonus is paid on *realised joint gain*: both parties to
a trade closed inside an active coalition get +0.15, so membership alone is
worth exactly nothing. Coalitions require consent (invite → accept), and
`leave_coalition` is the only way to break one, so betrayal lands on the
betrayer.

`scripts/measure_exploits.py` exits non-zero if any degenerate policy ties or
beats cooperation, and CI runs it on every push.

---

## Held-out results

`seed` in v1 was accepted and never used — `MarketState` built
`random.Random(seed)` and never called it — so every baseline, rollout and eval
episode in every run was the same scenario, and the reported number was a
training-set number. Instances are now generated per seed and **verified**:

```bash
python scripts/eval.py --out assets/eval_baselines.json
```

Completion rate against each instance's *provable* maximum, 20 held-out seeds
(10000–10019, disjoint from training), 95% bootstrap CI:

| policy | d=0.0 | d=0.25 | d=0.5 | d=0.75 | d=1.0 |
| --- | --- | --- | --- | --- | --- |
| `cooperative` (oracle) | 100% | 100% | 100% | 100% | 100% |
| `greedy_trade` (heuristic) | 34% [21–48] | 15% [7–23] | 5% [0–12] | 2% [0–8] | 0% |
| `random_pool` | 0% | 0% | 0% | 0% | 0% |
| `all_pass` | 0% | 0% | 0% | 0% | 0% |

`difficulty` runs from 0.0 (every agent can finish) to 1.0 (only one can). That
table is also the reason training runs at 0.0–0.25: a competent heuristic
reaches 34% there against the oracle's 100%, which is a 66-point gap for a
policy to learn into. At 0.5 and above the heuristic collapses, which leaves a
1.5B model nothing to climb — and that is how you get another run where reward
moves and behaviour does not.

**Completion rate is the headline, not reward.** Reward is the thing that got
gamed. The harness also reports social welfare, trade counts, the invalid-action
rate split into unreadable syntax versus illegal moves, and the **action-type
distribution** — which is the only thing that answers "did it learn to
negotiate, or to emit one valid-looking verb more reliably?"

- **Why `greedy_trade` collapses (`34% → 0%`):** It proposes `4,211` times and accepts `113` (`2.7%`) — showing that the environment's bottleneck is **reciprocity and coordination**, not arithmetic.
- **Verified episode termination across difficulties** (`cooperative` oracle):

| difficulty | termination reason | completions | mean rounds |
| --- | --- | --- | --- |
| `0.0` | `all_agents_completed` ×20 | `4.0` | `7.9` |
| `0.25` | `no_agent_can_still_complete` ×20 | `3.0` | `7.0` |
| `0.5` | `no_agent_can_still_complete` ×20 | `2.0` | `5.9` |
| `1.0` | `no_agent_can_still_complete` ×20 | `1.0` | `5.0` |

### v2 GRPO Retrain Highlights (`Qwen2.5-1.5B-Instruct`)
- **Live per-completion `reward_env` scoring:** GRPO re-scores each sampled completion against restored `MarketState` snapshots (`MarketState.to_snapshot()` / `from_snapshot()`), giving true within-group advantages.
- **Syntax compliance improved:** Well-formed action rate rose from `84.1%` to **`87.7%`** on held-out seeds (`max_prompt_length=768`, no truncation).
- **Illegal `build_project` spam eliminated:** Dropped from `27.2%` (under static `reward_env`) to **`0.0%`** under live environment scoring.

---

## The environment

Six goods — Iron, Coal, Stone, Water, Wood, Clay — and six construction
projects, all of which now get assigned (v1 used four and left `Iron Forge` and
`Dam` as dead code).

**Instances are generated and proven solvable.** Goods are fungible and any
holder may gift to any agent, so a set of agents `S` can all finish exactly
when the pool dominates their combined requirements. `max_completable` is
therefore computed, not estimated, and every instance ships a **certificate**:
a concrete transfer list that realises it. That certificate is what makes the
oracle policy optimal on every seed, which is what lets the exploit suite
assert the reward ordering across the whole instance space instead of on one
scenario.

v1's single fixed scenario was globally infeasible — Water supply 3 against
demand 5, Clay 3 against 4 — so `all(completed)` was unreachable dead code,
every episode burned the full round budget, and the results chart's "out of 4"
ceiling was an axis nobody could reach.

**Actions** (one per agent per round; resolution order rotates each round, so
agent A no longer always moves first):

```
propose_trade(TO, {GOOD: QTY, ...}, {GOOD: QTY, ...})
accept_trade(TRADE_ID)          reject_trade(TRADE_ID)
form_coalition([AGENT, ...], DESCRIPTION)
accept_coalition(ID)            reject_coalition(ID)
leave_coalition()
build_project()                 pass()
```

Either goods bundle may be `{}` — an empty ask is a gift, an empty offer a
request for one. Gifts are load-bearing: an agent whose starting inventory has
no slack can only finish if someone gives it goods for nothing.

**Observations** are partially observable. Every inventory and completion flag
is public; each agent's project is private, so needs are inferred from what
others ask for.

**Parsing happens in one place.** `coalition_market/actions.py` is the single
definition of the action language — the server parses with it, the
training-time format reward calls the same function, and the prompt's action
list is generated from the same verb tuple. v1 defined the language three times
and the definitions disagreed on 8 of 22 realistic model outputs: the format
regex rejected gifts and coalitions without descriptions (both legal) while
accepting the negative quantity that drained inventories.

**Goods conservation** is an invariant: `held + consumed` equals the opening
pool after every step, `/step` checks it, and `tests/test_invariants.py` asserts
it under every policy including the adversarial ones.

---

## Running it

```bash
pip install -r requirements-dev.txt

pytest -q                             # 164 tests: units, invariants, exploits, live reward
python scripts/measure_exploits.py    # the reward-ordering gate
python scripts/eval.py --inprocess    # held-out evaluation, no server needed

# the environment server
uvicorn environment.server:app --port 7860
curl -X POST localhost:7860/reset -H 'Content-Type: application/json' \
     -d '{"seed": 5, "difficulty": 0.25}'
```

### Training

Everything lives in `config.yaml`. Validate the pipeline before spending GPU
hours:

```bash
python training/train.py --dry-run --episodes 4    # seconds, no GPU
python training/train.py --config config.yaml --output-dir outputs/run
python scripts/eval.py --compare outputs/run/eval_before.json \
                                 outputs/run/eval_after.json
```

`training/train.ipynb` is a thin wrapper around `train.py` for Kaggle and
Colab, so the notebook and the script cannot diverge — which they did in v1,
where the repo's notebook described 60 rollout episodes, 3 epochs,
`max_seq_length` 1024, 12 rounds and a merged 16-bit export, and the write-up
described 30, 1, 768, 10 rounds and LoRA adapters. Every artefact is written
beside a **run record** naming the commit, whether the tree was dirty, the
config and its fingerprint, the dependency versions and the exact seed ranges.

`load_config` refuses a config that would invalidate a result: overlapping
train and eval seed ranges, an unknown hyperparameter name, a
`num_generations` below 2.

---

## Layout

```
coalition_market/        instance generation, the action language, prompts,
                         config, the shared episode runner
  instance.py            seeded generation + solvability proof + certificate
  actions.py             the one parser; also the format reward's checker
  prompt.py              the one system prompt and observation renderer
  config.py              typed config loader, validation, run records
  runner.py              one episode loop, in-process or over HTTP
  llm_policy.py          any text generator, as a policy
environment/             the server
  market_state.py        world state, trades, consensual coalitions
  reward.py              potential-based shaping, itemised per dimension
  server.py              FastAPI: /reset /step /close /health /state
tests/                   units, invariants, exploits, the policy bank
scripts/
  measure_exploits.py    the reward-ordering gate
  eval.py                held-out evaluation with CIs and action mixes
training/
  train.py               GRPO, config-driven, with --dry-run
  train.ipynb            thin wrapper for a GPU notebook
agent/inference.py       four agents, one episode, evaluator line format
docs/
  PROJECT_REPORT.md      end-to-end project report, results & interview playbook
  TECHNICAL_DEEP_DIVE_V2.md  complete v1 -> v2 technical deep-dive
config.yaml              the whole experiment
```

## Model and Space

- **v2 Trained adapters:** [`Santhosh-14146/coalition-market-qwen2.5-grpo-v2`](https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo-v2) — trained with GRPO + live per-completion `MarketState` scoring (`commit 928fbd6`).
- **Pre-fix adapters (v1):** [`Santhosh-14146/coalition-market-qwen2.5-grpo`](https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo) — trained against v1; kept as a labelled pre-fix artefact.
- **Environment Space (v2.0.0):** [`Santhosh-14146/coalition-market-env`](https://huggingface.co/spaces/Santhosh-14146/coalition-market-env)

## Stack

Qwen2.5-1.5B-Instruct · GRPO via TRL · LoRA r=16 through Unsloth · 4-bit NF4
(bitsandbytes) · FastAPI · Hugging Face Spaces (Docker)

## References

1. Shao et al. (2024), *DeepSeekMath* — GRPO. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. Ng, Harada & Russell (1999), *Policy invariance under reward
   transformations* — the shaping result the reward design rests on.
3. Hu et al. (2022), *LoRA*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
4. Dettmers et al. (2023), *QLoRA* — 4-bit NF4. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
5. Krakovna et al. (2020), [*Specification gaming: the flip side of AI
   ingenuity*](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/)
   — what the v1 result turned out to be an instance of.
