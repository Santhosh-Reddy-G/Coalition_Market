# Changelog

## 2.1.0 — reproducibility, evaluation, and one definition of everything

Stage 2. The environment was already honest after 2.0.0; this makes the
*experiment* honest. No reward weights changed.

### One definition, not three

- **`coalition_market/actions.py`** is now the single parser. The server
  dispatches on it, the training-time format reward calls
  `is_well_formed()` on it, and the prompt's action list is generated from the
  same verb tuple. v1 defined the action language three times — server parser,
  notebook regex, runner prompt — and they disagreed on **8 of 22** realistic
  model outputs: the regex rejected gifts (`{}` on one side) and coalitions
  without descriptions, both legal, and both the only route to completion for
  an agent with no slack. `tests/test_actions.py` pins all 22 cases, each
  disagreement annotated.
- **`coalition_market/prompt.py`** is the single system prompt and observation
  renderer, imported by training, evaluation and `agent/inference.py`. v1's
  runner and notebook sent different prompts, so the published adapters were
  optimised against a prompt the deployment never sent.
- **The prompt no longer states the reward weights.** v1's runner prompt
  included *"Coalitions give +0.30 per partner per round, but betrayal costs
  −0.40"* plus a STRATEGY TIPS block. The standing coalition bonus was the
  dominant strategy at 45x the value of playing properly, so that line handed
  the model the exploit in writing — and a prompt containing the payoff table
  makes the experiment uninterpretable, since a good result might only show the
  model can follow instructions. A test asserts the prompt stays clean.
- **`coalition_market/runner.py`** is the single episode loop, over an
  in-process app or a deployed Space. v1 had four copies that counted
  differently, so its "baseline" and its "result" were not produced by the same
  code.

### Reproducibility

- **`config.yaml`** holds the whole experiment; `coalition_market/config.py`
  loads it into typed objects and **refuses** configurations that would
  invalidate a result: overlapping train and eval seed ranges, an unknown
  hyperparameter name (a typo that silently defaults is how a run stops
  matching its own record), `num_generations` below 2.
- **`run_record()`** is written beside every artefact: commit, dirty flag,
  config and its fingerprint, dependency versions, seed ranges.
- **`training/train.py`** replaces the notebook as the source of truth;
  `train.ipynb` is a thin wrapper. v1's repo notebook described 60 rollout
  episodes, 3 epochs, `max_seq_length` 1024, 12 rounds and a merged 16-bit
  export while the write-up described 30, 1, 768, 10 rounds and LoRA adapters,
  with nothing connecting them.
- **`--dry-run`** exercises config, rollouts, dataset construction, the reward
  functions and evaluation with a scripted stand-in and no GPU, in about three
  seconds. CI runs it.
- Deleted `setup.py`, whose pre-flight checks `--dry-run` covers properly.

### Evaluation

- **`scripts/eval.py`** reports, over seeds disjoint from training: completion
  rate against each instance's *provable* maximum (four of four is impossible
  on a contested instance, and grading against it understates a perfect run);
  bootstrap confidence intervals; a difficulty sweep; the invalid-action rate
  split into unreadable syntax versus illegal moves; and the **action-type
  distribution**, which is the only thing that answers "did it learn to
  negotiate, or to emit one valid-looking verb more reliably?"
- **`greedy_trade`**, a competent heuristic baseline using observable
  information only. Beating random says very little when v1's random baseline
  scored 9.12 by stumbling into the exploit.
- Held-out completion rate, 20 seeds, 95% CI:

  | policy | d=0.0 | d=0.25 | d=0.5 | d=0.75 | d=1.0 |
  | --- | --- | --- | --- | --- | --- |
  | `cooperative` | 100% | 100% | 100% | 100% | 100% |
  | `greedy_trade` | 34% [21–48] | 15% [7–23] | 5% [0–12] | 2% [0–8] | 0% |
  | `random_pool` | 0% | 0% | 0% | 0% | 0% |

- **Training difficulty moved to 0.0–0.25 on the strength of that table.** The
  heuristic reaches 34% at 0.0 against the oracle's 100% — a 66-point gap to
  learn into. At 0.5 and above it collapses, which leaves a 1.5B model nothing
  to climb and would produce another run where reward moves and behaviour does
  not.

### Fixed

- **The oracle silently failed on ~9% of fully-solvable instances.** It
  re-sent gift legs it had already delivered, because "do I still hold the
  goods?" is the wrong completion test for a giver holding more than it owed —
  so it shipped second copies of goods it needed itself. Each offered leg now
  records the giver's holdings at the moment it went out, and a drop of at
  least the bundle size is what marks delivery. The oracle reaches 100% on
  every difficulty across 40 held-out seeds, up from 91%.
  `test_cooperation_achieves_the_proven_maximum` now runs over six seeds; it
  checked seed 0 only, and passed throughout.
- Certificate legs are bundled per (giver, receiver) pair rather than per good.
  An agent takes one action per round, so a receiver needing five separate
  gifts spent five rounds in its inbox and the offers at the back timed out.
- `TRADE_TTL_ROUNDS` raised 3 → 5, above the agent count, so a full inbox can
  be worked through before the oldest offer lapses.
- The efficiency penalty is keyed to completion alone, not to
  `can_still_complete`. The tidier version let an agent stop the meter by
  giving away a good it needed, so forfeiting cost marginally less than trying.
- `scripts/eval.py` no longer calls `logging.disable()` as an import side
  effect, which silenced the training script that imported it.
- `requirements.txt` pins `pydantic`; `openenv.yaml` port corrected 8000 → 7860
  to match the Dockerfile, with the action space, reward dimensions and
  termination conditions brought back in line with the code.

### Tests

153, up from 26. New: `tests/test_actions.py` (the action language, including
every v1 disagreement) and `tests/test_invariants.py` (goods conservation under
every adversarial policy, one-time completion payment, betrayal attribution,
the bound on potential-based shaping, termination reasons, and the generator's
own guarantees — including a regression note proving v1's fixed scenario was
globally infeasible).


## 2.0.0 — environment correctness and reward redesign

The headline: in 1.0.0 the best-scoring policy was to form one coalition and
then idle. Playing the game as intended was the *fourth* best thing an agent
could do. Reward rose 55.7% under GRPO while goals completed stayed at 0.00,
because the reward was telling the truth about what it valued.

Reproduce the comparison from git, same harness, rules only:

```bash
git checkout <1.0.0-sha> -- environment/
python scripts/measure_exploits.py --out assets/exploits_v1.json
git checkout HEAD -- environment/
python scripts/measure_exploits.py --out assets/exploits_v2.json
python scripts/measure_exploits.py --compare assets/exploits_v1.json assets/exploits_v2.json
```

| policy | 1.0.0 | 2.0.0 |
| --- | --- | --- |
| `coalition_farm` — one invite, then eleven `pass()` | **+40.80** | −2.40 |
| `coalition_churn` — form, leave, repeat | **+40.80** | −4.20 |
| `random_pool` — the notebook's baseline | +7.20 | −3.61 |
| `cooperative` — execute the certificate, then build | +0.90 | **+1.94** |
| `negative_theft` — `propose_trade(B, {Iron: -5}, {})` | −1.70 (21 trades executed) | −4.80 (0 executed) |
| `ping_pong` — re-trigger the progress payment | −2.10 | −2.39 |
| `all_pass` | −2.40 | −2.40 |
| `build_spam` | −2.40 | −4.80 |
| **margin over best degenerate policy** | **−39.90** | **+4.32** |

Mean over seeds 0–4 x difficulties 0.0/0.25/0.5/0.75/1.0, `max_rounds=12`.

### Environment

- **Instances are generated per seed and verified.** `seed` was accepted and
  never used: `MarketState` built `random.Random(seed)` and never called it, so
  every episode in every run was identical and no held-out condition existed
  anywhere in the pipeline. `coalition_market/instance.py` now samples goals
  and inventories per seed and *proves* how many agents can finish before
  returning, shipping a transfer certificate that realises it.
- **Added a `difficulty` knob**, 0.0 (every agent can finish) to 1.0 (only one
  can), plus `want_completable` to name the winner count directly.
- **The old fixed scenario was globally infeasible.** Water supply 3 against
  demand 5, Clay 3 against 4; the unique largest completable set was
  `{A, B, D}`, so `all(completed)` was unreachable dead code and the "out of 4"
  axis on the results chart could never be reached. Both remaining projects —
  `Iron Forge` and `Dam` — were never assigned to anyone.
- **Quantities are validated.** `inv.get(good, 0) < qty` is false for any
  negative quantity, so `propose_trade(B, {Iron: -5}, {Stone: 1})` drained the
  counterparty and left them holding −5. Quantities are now positive bounded
  integers over known goods.
- **Goods conservation is checkable.** `total_goods() + consumed` is invariant
  for the whole episode; `/step` asserts it and reports the result in `info`.
- **Coalitions require consent.** Forming was unilateral, which made the bonus
  free and charged the betrayal penalty to whoever got conscripted rather than
  to whoever acted. Forming is now two-phase (`form_coalition` →
  `accept_coalition` / `reject_coalition`), and `leave_coalition` is the only
  way to break one, so betrayal is always the leaver's own action.
- **Episodes end when they are over.** Termination now also fires when no
  undecided agent can still complete.
- **Action resolution order rotates each round.** A always moved first.
- **The parser tolerates real model output** — code fences, an `Action:`
  prefix, trailing punctuation, smart quotes — and distinguishes `unparsed`
  from `malformed` so the eval harness can separate "does not know the syntax"
  from "chose an illegal move".

### Reward

- **Progress is potential-based.** `0.5 * (phi(s') - phi(s))` where `phi` is the
  fraction of the goal the agent's holdings cover. By Ng, Harada and Russell
  (1999) this leaves the optimal policy unchanged, so it is a dense signal that
  provably cannot invent a new best strategy. It replaces `trade_progress`,
  which paid +0.10 whenever a shortfall closed and never clawed it back, so two
  agents could pass one unit back and forth and bill for it every round.
- **The coalition bonus is paid on realised joint gain, not on membership.** No
  standing per-round bonus exists; both parties to a trade closed inside an
  active coalition receive +0.15. Bounded by trades rather than by rounds.
- **Betrayal is charged to the betrayer.**
- **Finished agents stop paying the round penalty.** Completing in round 2 used
  to refund 0.45 of its own +1.00 back to the house over the remaining rounds.
- **Rejected actions cost 0.05, priced in the environment.** This was left
  entirely to a training-time regex that could not see game state and paid full
  price for 56% of the actions the environment refused.
- `episode_summary` reports `total_completions` as the headline, plus
  `completion_rate` against `max_completable` rather than the agent count,
  `social_welfare`, per-dimension reward totals, and `conservation_holds`.

### Tests

- `tests/test_exploits.py` asserts the ordering property across every
  difficulty and three seeds, with one named test per historical exploit so a
  regression says which hole reopened.
- `tests/policies.py` holds the policy bank, including a `Cooperative` oracle
  that derives its plan from the instance certificate and so is optimal on
  every seed.
- `scripts/measure_exploits.py` regenerates the table above and exits non-zero
  if the ordering is violated. CI runs it on every push.
- Deleted the hardcoded `completions=3/4 total_reward=4.20` print in
  `test_local.py`, which was the only place in the repo showing a successful
  episode and was not a run.

### Packaging

- `Dockerfile` ships `coalition_market/`; `openenv.yaml` port corrected from
  8000 to 7860 to match it, with the action space, reward dimensions and
  termination conditions brought back in line with the code.
