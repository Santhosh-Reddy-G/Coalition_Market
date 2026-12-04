# Coalition Market — End-to-End Project Report, Audit Trail & Interview Playbook

**Project:** Coalition Market — OpenEnv Multi-Agent Negotiation & GRPO Fine-Tuning Environment  
**Repository:** [Santhosh-Reddy-G/Coalition_Market](https://github.com/Santhosh-Reddy-G/Coalition_Market)  
**Live Environment (v2.0.0):** [Santhosh-14146/coalition-market-env](https://huggingface.co/spaces/Santhosh-14146/coalition-market-env)  
**Trained LoRA Adapters (v2):** [Santhosh-14146/coalition-market-qwen2.5-grpo-v2](https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo-v2)  
**Pre-fix Adapters (v1):** [Santhosh-14146/coalition-market-qwen2.5-grpo](https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo)

---

## 1. Executive Summary

Coalition Market is a 4-agent (`A`, `B`, `C`, `D`) resource-allocation and negotiation environment built on the OpenEnv HTTP API (`/reset`, `/step`, `/close`, `/health`). Each agent holds a partial inventory of 6 goods (`Iron`, `Coal`, `Stone`, `Water`, `Wood`, `Clay`) and a private construction goal (`Steel Mill`, `Aqueduct`, `Lumber Yard`, `Clay Works`, `Iron Forge`, `Dam`). Inventories are public, goals are hidden, and no agent starts with enough resources to build alone — forcing multi-step trading, alliance formation, and strategic commitment.

What started as a hackathon prototype (`v1`) evolved through a rigorous engineering audit into a **reproducible, exploit-tested RL benchmark (`v2`)**:
1. **Diagnosed a 45× reward-hacking exploit** in `v1` where idling in a unilateral coalition paid `+40.80` vs `+0.90` for optimal cooperation, explaining why GRPO reward rose `+55.7%` (`9.12 → 14.20`) while goal completions remained `0.00`.
2. **Redesigned the environment & reward (`v2`)** with seeded, solvability-verified instance generation, potential-based progress shaping (`0.5 * (phi(s') - phi(s))`), consensual two-phase coalitions, goods-conservation invariants, and an adversarial exploit regression suite (**+4.39 margin** over the best degenerate policy).
3. **Unified the training/eval/serving stack** around a single action parser, single prompt renderer, single episode runner, `config.yaml` with seed-overlap validation, run records, and a held-out evaluation harness with 95% bootstrap confidence intervals.
4. **Diagnosed and fixed two subtle GRPO training failure modes** — silent prompt truncation (`max_prompt_length` `512 → 768`) and zero-variance offline `reward_env` scoring (upgraded to live per-completion `MarketState.from_snapshot` evaluation), isolating the remaining 1-step credit-assignment bottleneck (`form_coalition` vs delayed `propose_trade` payoff).

---

## 2. Project Evolution: From v1 Prototype to v2.1

```mermaid
flowchart LR
    V1["v1 Hackathon Prototype<br/>Fixed scenario, +0.30/round coalition,<br/>+55.7% reward / 0 completions"] --> Audit["Adversarial Audit<br/>45x exploit gap, 0/4 infeasible,<br/>unused seed, prompt/parser skew"]
    Audit --> S1["Stage 1: Environment & Reward Fix<br/>Seeded instances + certificates,<br/>potential shaping, 26 exploit tests"]
    S1 --> S2["Stage 2: Core Unification & Eval<br/>Single parser/prompt/runner,<br/>config.yaml, held-out CIs, 153 tests"]
    S2 --> Guard["Env Guard & Preflight<br/>Refuse v1 Space, prompt 768 tokens,<br/>budget estimator, 162 tests"]
    Guard --> Prov["Space v2 & Provenance<br/>HF Space 2.0.0 live,<br/>clean commit-stamped baselines"]
    Prov --> Live["Live GRPO Reward Fix<br/>MarketState snapshots + live<br/>per-completion scoring, 164 tests"]
```

### Phase 1 — The Initial v1 Prototype (Hackathon Baseline)
- **What existed:** A FastAPI server ([server.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/environment/server.py)), `MarketState` ([market_state.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/environment/market_state.py)), `RubricScorer` ([reward.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/environment/reward.py)), `agent/inference.py`, `training/train.ipynb`, and a Kaggle T4 GRPO run on `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4 + LoRA `r=16`).
- **Reported v1 result:** Mean episode reward rose from `9.12` (random baseline) to `14.20` (`+55.7%`), while `Goals Completed` stayed `0.00` (initially misattributed to a metric key mismatch).

### Phase 2 — Adversarial Audit Findings
Running the real FastAPI `/reset` and `/step` endpoints against scripted policies uncovered structural flaws:
1. **45× Reward Inversion:** `W_COALITION_BONUS = 0.30` per partner per round was paid unconditionally with no consent or activity requirement. One `form_coalition([B,C,D])` followed by eleven `pass()` calls scored **`+40.80`**, whereas optimal cooperation scored **`+0.90`**.
2. **Globally Infeasible Fixed Scenario:** `seed` was accepted in `MarketState.__init__` and never used. Water (`3` supply vs `5` demand) and Clay (`3` supply vs `4` demand) made 4/4 completions mathematically impossible; `max_completable` was silently `3`, and `Iron Forge` / `Dam` were never assigned.
3. **Validation & Attribution Holes:** Negative quantities (`{Iron: -5}`) passed `inv.get(g, 0) < qty`, draining counterparties into negative inventory. Unilateral coalitions charged the `-0.40` betrayal penalty to the *conscripted* partner rather than the actor.
4. **Train/Serve & Reproducibility Skew:** `train.ipynb` and the PDF used different hyperparameters (`60` vs `30` rollouts, `3` vs `1` epochs, `12` vs `10` rounds), `agent/inference.py` sent a different prompt that leaked reward weights (`+0.30 per partner`), `test_local.py` ended with a hardcoded `completions=3/4` print, and `coalition-market-env` was a broken gitlink (`mode 160000`).

### Phase 3 — Stage 1: Seeded Instances, Potential Shaping & Exploit Suite
- **Seeded, Solvability-Verified Generator** ([instance.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/coalition_market/instance.py)): Samples goals and inventories per seed, exhaustively proves `max_completable` and `winning_set`, and ships a transfer `certificate` that realizes it. Exposes `difficulty` (`0.0` abundant → `1.0` zero-sum).
- **Policy-Invariant Reward Redesign** ([reward.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/environment/reward.py)):
  - Replaced unclawed `trade_progress` with potential-based shaping `W_PROGRESS * (phi(s') - phi(s))` (`W_PROGRESS = 0.50`, Ng/Harada/Russell 1999).
  - Replaced standing coalition rent with `W_COALITION_DIVIDEND = 0.15` paid only when a trade actually executes inside an active coalition.
  - Added two-phase consensual coalitions (`form_coalition` → `accept_coalition` / `reject_coalition`, plus `leave_coalition`), positive bounded integer validation, goods conservation checks, and rotated per-round resolution order.
- **Exploit Regression Suite** ([test_exploits.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/tests/test_exploits.py), [measure_exploits.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/scripts/measure_exploits.py)): Asserts that `cooperative` outscores every degenerate policy (`all_pass`, `coalition_farm`, `coalition_churn`, `negative_theft`, `ping_pong`, `build_spam`, `random_pool`) across difficulties.

### Phase 4 — Stage 2: Unified Core, Configs, Held-Out Eval & CI
- **Single Source of Truth:**
  - [actions.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/coalition_market/actions.py): Unified parser used by `server.py`, `reward_format`, and `SYSTEM_PROMPT`.
  - [prompt.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/coalition_market/prompt.py): Single non-leaking prompt shared by training, evaluation, and [inference.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/agent/inference.py).
  - [runner.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/coalition_market/runner.py): Single episode loop (`InProcessEnvClient` and `HttpEnvClient`).
- **Reproducibility** ([config.yaml](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/config.yaml), [config.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/coalition_market/config.py), [train.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/training/train.py)): Refuses overlapping train/eval seeds, validates hyperparameters, stamps `run_record.json` (git SHA, dirty flag, config fingerprint, library versions), and provides `--dry-run`.
- **Oracle Bug Fix:** Fixed gift-leg completion tracking in `Cooperative` oracle (`91% → 100%` completion across all 5 difficulties on 40 held-out seeds).

### Phase 5 — Preflight, Space Redeployment & Provenance
- **Stale-Environment Guard:** Refuses `v1.x` servers before collecting rollouts.
- **Preflight Fixes:** Raised `max_prompt_length` (`512 → 768`) to prevent silent truncation of `Action:` cues, separated the model eval grid (`8` seeds × `d=[0.0, 0.25]`), and added startup GPU generation budget logging.
- **HF Space v2.0.0 Deployed:** Updated `Santhosh-14146/coalition-market-env` and verified `GET /health` returns `"version":"2.0.0"`.
- **Clean Provenance:** Regenerated [exploits_v1.json](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/assets/exploits_v1.json), [exploits_v2.json](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/assets/exploits_v2.json), and [eval_baselines.json](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/assets/eval_baselines.json) from a clean tree (`4c63210` / `e323f55`).

### Phase 6 — Live Per-Completion `reward_env` Scoring
- **Discovery from First v2 Retrain (`e323f55`):** `eval_after.json` showed `form_coalition` (`70.3%`) + `build_project` (`27.2%`) collapse and `0%` completions. Root cause: `reward_env` returned the static rollout reward, which was identical across all 4 GRPO completions per prompt — giving **zero within-group advantage** and leaving `reward_format` as the only active gradient.
- **Fix (`928fbd6`):** Added `MarketState.to_snapshot()` / `from_snapshot()`, `GET /snapshot/{session_id}`, pre-step snapshot capture in `runner.py`, and live per-completion re-scoring in `train.py` (`reward_env`), verified by [test_live_reward.py](file:///c:/Users/G%20SANTHOSH%20REDDY/OneDrive/Desktop/coalition_market/tests/test_live_reward.py) (**164 tests passing**).

---

## 3. Complete Empirical Results

### A. Exploit Comparison (v1 vs v2, Seeds `0–4`, Difficulties `0.0–1.0`)
| Policy | v1 Reward | v2 Reward | v2 Goals |
|---|---:|---:|---:|
| `cooperative` (oracle) | `+0.90` | **`+2.00`** | `2.40` (100% max) |
| `ping_pong` | `-2.10` | `-2.39` | `0.00` |
| `all_pass` | `-2.40` | `-2.40` | `0.00` |
| `coalition_farm` | **`+40.80`** | `-2.40` | `0.00` |
| `random_pool` | `+7.20` | `-3.61` | `0.00` |
| `coalition_churn` | `+40.80` | `-4.20` | `0.00` |
| `build_spam` | `-2.40` | `-4.80` | `0.00` |
| `negative_theft` | `-1.70` (21 trades) | `-4.80` (0 trades) | `0.00` |
| **Margin over best degenerate** | **`-39.90`** | **`+4.39`** | — |

### B. Held-Out Scripted Baselines (Seeds `10000–10019`, `n=100` Episodes/Policy)
| Policy | `d=0.0` | `d=0.25` | `d=0.5` | `d=0.75` | `d=1.0` | Pooled |
|---|---|---|---|---|---|---|
| `cooperative` | `100%` | `100%` | `100%` | `100%` | `100%` | **`100%`** (`+1.95` welfare) |
| `greedy_trade` | `34% [21–48%]` | `15% [7–23%]` | `5% [0–12%]` | `2% [0–8%]` | `0%` | `11%` (`-1.68` welfare) |
| `random_pool` | `0%` | `0%` | `0%` | `0%` | `0%` | `0%` (`-3.58` welfare) |
| `all_pass` | `0%` | `0%` | `0%` | `0%` | `0%` | `0%` (`-2.40` welfare) |

*Key insight:* `greedy_trade` proposes `4,211` times and accepts `113` (`2.7%`) — demonstrating that difficulty is a **reciprocity/coordination bottleneck**, not arithmetic.

### C. Qwen2.5-1.5B GRPO Retrain Results (Held-Out Model Grid, `60` Rollouts, `1,440` Steps)
| Metric | Base Model | Run 1 (Static `reward_env`) | Run 2 (Live `reward_env`, `928fbd6`) |
|---|---|---|---|
| **Completion rate** | `0.0%` | `0.0%` | `0.0%` |
| **Well-formed syntax rate** | `84.1%` | `87.8%` | **`87.7%`** (+3.6 pts) |
| **Invalid action rate** | `72.3%` | `75.0%` | `73.3%` |
| **Social welfare** | `-4.13` | `-4.20` | `-4.16` |
| **`build_project` share** | `1.2%` | `27.2%` | **`0.0%`** (spam eliminated) |
| **`form_coalition` share** | `36.1%` | `70.3%` | **`98.3%`** |
| **`propose_trade` / `accept_trade`** | `16.3%` / `9.1%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |

*Diagnostic takeaway:* Live `reward_env` successfully penalized illegal `build_project()` calls (`27.2% → 0.0%`), but 1-step GRPO still favored `form_coalition` (`98.3%`) because it is immediately legal (`+0.45` net), whereas `propose_trade` has delayed payoff contingent on another agent accepting in a future round.

---

## 4. Resume-Ready Material

### Project Title & Links Line
> **Coalition Market — Multi-Agent LLM Negotiation Environment & GRPO Pipeline** | Python, FastAPI, Docker, PyTorch, TRL, Unsloth, LoRA, pytest, GitHub Actions

### High-Impact Resume Bullets (Pick 3–4 depending on role)
- **Built and deployed a 4-agent partially observable negotiation environment** (FastAPI, Docker, Hugging Face Spaces) with seeded, solvability-verified instance generation, transfer certificates, and strict goods-conservation invariants.
- **Diagnosed and eliminated a 45× reward-hacking exploit** (`+40.80` coalition idling vs `+0.90` optimal play) by redesigning the reward using potential-based shaping (`Ng et al., 1999`), consensual two-phase alliances, and an automated **164-test pytest & adversarial policy CI suite** (`+4.39` margin over all degenerate baselines).
- **Engineered a reproducible GRPO fine-tuning and evaluation pipeline** for `Qwen2.5-1.5B-Instruct` (4-bit NF4 + LoRA via Unsloth/TRL) driven by fingerprinted YAML configs, held-out seed splits with 95% bootstrap CIs, and live per-completion environment state re-scoring.
- **Isolated offline-RL failure modes via action-distribution telemetry**, eliminating `build_project` spam (`27.2% → 0.0%`), improving syntax validity (`84.1% → 87.7%`), and identifying 1-step credit-assignment dominance of immediate-payoff verbs over delayed-payoff trades.

---

## 5. Interview Playbook: How to Pitch & Defend This Project

### The 30-Second Pitch
> *"I built Coalition Market, a 4-agent LLM negotiation environment on OpenEnv where agents have public inventories but hidden construction goals, and trained Qwen2.5-1.5B with GRPO. During evaluation, I discovered my initial v1 reward had a 45× specification-gaming exploit — idling in a coalition scored +40.80 while solving the game scored +0.90. So I rebuilt the environment with seeded solvability-verified instances, potential-based reward shaping, and an adversarial policy test suite, then re-ran GRPO with live per-completion state scoring and held-out action-distribution telemetry."*

### The 2-Minute Technical Walkthrough (4 Beats)
1. **The Problem & Environment:** 4 agents, 6 resources, hidden goals, no agent starts self-sufficient. Exposed via a FastAPI OpenEnv server (`v2.0.0` live on HF Spaces).
2. **The Audit & Reward Redesign:** Show the `exploits_v1` vs `exploits_v2` contrast (`-39.90` margin → `+4.39` margin). Explain *why* potential-based shaping (`0.5 * (φ(s') - φ(s))`) kills ping-pong farming by construction (Ng, Harada & Russell, 1999) and why coalitions pay only on realized joint trades.
3. **The Engineering Rigor:** 164 pytest tests (including adversarial policies, goods conservation, and parser fuzzing), unified `actions.py` / `prompt.py` / `runner.py` to eliminate train/serve skew, and `config.yaml` with non-overlapping seed checks and commit-stamped run records.
4. **The Honest ML Result:** Show how action-distribution telemetry caught two subtle RL bugs: first static `reward_env` zero-variance collapse (`build_project` `27.2%`), then after fixing live `MarketState` snapshot scoring, 1-step credit-assignment collapse onto `form_coalition` (`98.3%`). Explain the exact next step (SFT warmup on `Cooperative` oracle certificates or multi-step episode-level GRPO rollouts).

### Likely Interview Questions & Crisp Answers
- **Q: "Why didn't your 1.5B model complete goals after GRPO?"**  
  *A: "Two reasons we measured directly. First, in 1-step GRPO, `propose_trade` has delayed payoff (the counterparty has to accept in a future round), whereas `form_coalition` is immediately legal on turn 1 and gets the same step reward without inventory risk. Second, at 1.5B scale even a hand-coded greedy heuristic only hits 34% at `d=0.0` because optimal play requires unilateral gift chains. The clean fix is SFT warmup on our oracle's transfer certificates before GRPO, or multi-step episode rollouts."*
- **Q: "How do you know your reward function isn't still gameable?"**  
  *A: "We don't guess — `tests/test_exploits.py` and `scripts/measure_exploits.py` run in CI on every push and assert that the `Cooperative` oracle beats 7 adversarial scripted policies (`all_pass`, `coalition_farm`, `coalition_churn`, `negative_theft`, `ping_pong`, `build_spam`, `random_pool`) across all difficulties (`+4.39` margin), while asserting goods conservation (`held + consumed == initial`) after every step."*
- **Q: "What was the hardest bug you caught?"**  
  *A: "Two tied for first: (1) `GRPOTrainer` silently cancelling `reward_env` to zero advantage because all 4 completions of a prompt shared the same static rollout reward — fixed by serializing `MarketState` snapshots and re-scoring each completion live; (2) our own oracle failing 9% of the time because it checked `holding >= owed` instead of tracking delivered transfer legs, which distorted the theoretical ceiling until we tested across 40 held-out seeds."*
