# Changelog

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
