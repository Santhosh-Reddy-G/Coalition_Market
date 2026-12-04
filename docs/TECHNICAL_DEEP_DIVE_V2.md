# Coalition Market — Multi-Agent Negotiation with GRPO (v1 → v2)
## A Complete Technical Deep-Dive

**OpenEnv Hackathon 2026 | Theme 1: Multi-Agent Interactions**  
**Developed by:** Santhosh-14146  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` | **Method:** GRPO | **Framework:** Unsloth + TRL  
**Repository:** https://github.com/Santhosh-Reddy-G/Coalition_Market  
**Environment Space (v2.0.0):** https://huggingface.co/spaces/Santhosh-14146/coalition-market-env  
**Trained Adapters (v2):** https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo-v2  
**Pre-fix Adapters (v1):** https://huggingface.co/Santhosh-14146/coalition-market-qwen2.5-grpo  

> **Headline Evolution (v1 → v2):**  
> In **v1**, GRPO increased mean episode reward by `+55.7%` (`9.12 → 14.20`) while goal completions remained `0.00`. An adversarial audit revealed a **45× reward-hacking exploit** (`+40.80` for coalition idling vs `+0.90` for optimal cooperation) and a globally infeasible fixed scenario.  
> In **v2**, the environment was rebuilt with **seeded, solvability-verified instances**, **potential-based progress shaping**, **consensual coalitions**, **164 automated tests** (`+4.39` margin over all degenerate policies), and **live per-completion `reward_env` scoring** — eliminating `build_project` spam (`27.2% → 0.0%`), improving syntax validity (`84.1% → 87.7%`), and isolating the remaining 1-step credit-assignment bottleneck.

---

## Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [What Changed from v1 to v2 (Audit & Redesign)](#2-what-changed-from-v1-to-v2-audit--redesign)
3. [The Environment — Coalition Market v2](#3-the-environment--coalition-market-v2)
4. [The Model — Qwen2.5-1.5B-Instruct (4-bit NF4 + LoRA)](#4-the-model--qwen25-15b-instruct)
5. [GRPO — The Training Algorithm](#5-grpo--the-training-algorithm)
6. [Reward Functions & Live Per-Completion Scoring](#6-reward-functions--live-per-completion-scoring)
7. [Prompt Engineering & Unified Action Language](#7-prompt-engineering--unified-action-language)
8. [Data Pipeline, Config & Reproducibility](#8-data-pipeline-config--reproducibility)
9. [Training Infrastructure & Generation Budget](#9-training-infrastructure--generation-budget)
10. [Results & Analysis (v1 vs v2)](#10-results--analysis-v1-vs-v2)
11. [Complete Project Architecture](#11-complete-project-architecture)
12. [Saving, Loading & Deploying Adapters / Space](#12-saving-loading--deploying-adapters--space)
13. [Complete Glossary — From Absolute Zero](#13-complete-glossary--from-absolute-zero)
14. [Limitations, Future Work & References](#14-limitations-future-work--references)

---

## 1. What Is This Project?

**Coalition Market** is a multi-agent resource-allocation and negotiation environment where four AI agents (`A`, `B`, `C`, `D`) must trade goods, form alliances, and race to complete private construction goals.

### 1.1 Real-World Motivation
Multi-agent negotiation underpins supply chain procurement, autonomous trading, multi-robot task allocation, AI diplomacy, and enterprise agent orchestration. Training small open-weights LLMs via reinforcement learning — rather than brittle prompting alone — tests whether models can learn strategic interaction directly from environment feedback.

### 1.2 Why This Is Hard
- **Partial Observability:** Every agent sees all inventories and completion flags, but **private construction goals are hidden**. Needs must be inferred from trade offers.
- **Sequential & Non-Stationary Decisions:** Optimal actions depend on what counterparties accept or propose next.
- **Delayed Credit Assignment:** Proposing a beneficial trade only pays off in a later round if accepted.
- **Strict Format & Legality Compliance:** Outputs must parse into valid action strings *and* satisfy inventory/state constraints.

---

## 2. What Changed from v1 to v2 (Audit & Redesign)

| Dimension | v1 (Initial Hackathon) | v2 (Audited & Redesigned) |
|---|---|---|
| **Instance Generation** | Hardcoded `STARTING_INVENTORIES` & `GOAL_ASSIGNMENTS`; `seed` unused; globally infeasible (`max_completable = 3` due to Water/Clay deficit); `Iron Forge` & `Dam` dead code | Seeded generator (`coalition_market/instance.py`) sampling per seed, proving `max_completable` via exhaustive subset search, and shipping a transfer `certificate`; `difficulty` knob `0.0 → 1.0` |
| **Coalition Mechanics** | Unilateral `form_coalition` (`+0.30`/partner/round forever, no consent, betrayal charged to conscripted victim) | Two-phase consensual (`form_coalition` → `accept_coalition` / `reject_coalition`, `leave_coalition`); betrayal charged to leaver; dividend (`+0.15`) paid only on executed intra-coalition trades |
| **Progress Reward** | `trade_progress` (`+0.10` per shortfall resolved, never clawed back → ping-pong exploit) | Potential-based shaping `0.5 × (φ(s') - φ(s))` (Ng, Harada & Russell, 1999) — symmetric and policy-invariant |
| **Input Validation & Invariants** | Negative trade quantities allowed (`-5 Iron` drained counterparties); fixed `A→B→C→D` order | Positive bounded integers (`1..20`) over `ALL_GOODS`; rotating per-round resolution order; `held + consumed == initial` conservation invariant asserted on `/step` |
| **Prompt & Action Parsing** | 3 separate definitions (`server.py`, `inference.py`, `train.ipynb` regexes) disagreeing on 8/22 outputs; prompt leaked `+0.30` bonus | Single parser (`coalition_market/actions.py`), single non-leaking prompt (`coalition_market/prompt.py`), single episode runner (`coalition_market/runner.py`) |
| **GRPO `reward_env`** | Static rollout reward copied across `num_generations=4` completions (zero within-group variance) | Live per-completion scoring via `MarketState.to_snapshot()` / `from_snapshot()` inside `reward_env` |
| **Prompt Cap & Eval** | `max_prompt_length=512` (truncated `Action:` tail); no held-out split; `Goals=0.00` blamed on key bug | `max_prompt_length=768`; disjoint train (`0..999`) / eval (`10000+`) seeds with 95% bootstrap CIs and action-mix telemetry; budget preflight estimator |
| **Testing & Provenance** | `test_local.py` with hardcoded `completions=3/4` print; broken `coalition-market-env` gitlink | **164 pytest tests** (exploits, invariants, actions, config, live reward); CI gate (`measure_exploits.py`, `ruff`); `config.yaml` + `run_record.json` |

---

## 3. The Environment — Coalition Market v2

### 3.1 Goods & Construction Goals
Six resource types exist: $\mathcal{G} = \{\text{Iron}, \text{Coal}, \text{Stone}, \text{Water}, \text{Wood}, \text{Clay}\}$.  
All six construction projects in `CONSTRUCTION_GOALS` are assignable:
- `Steel Mill`: `{Iron: 3, Coal: 2, Stone: 1}`
- `Aqueduct`: `{Stone: 3, Water: 3, Wood: 1}`
- `Lumber Yard`: `{Wood: 4, Iron: 1, Clay: 1}`
- `Clay Works`: `{Clay: 3, Water: 2, Coal: 1}`
- `Iron Forge`: `{Iron: 4, Coal: 2, Clay: 1}`
- `Dam`: `{Stone: 4, Water: 2, Wood: 2}`

### 3.2 Action Space (`coalition_market/actions.py`)
| Action | Syntax & Semantics |
|---|---|
| `propose_trade` | `propose_trade(TO, {GOOD: QTY}, {GOOD: QTY})` — offer goods to `A..D` or `ANY`; `{}` allowed for gifts/requests |
| `accept_trade` | `accept_trade(TRADE_ID)` — accept pending offer; goods swap immediately |
| `reject_trade` | `reject_trade(TRADE_ID)` — decline pending offer |
| `form_coalition` | `form_coalition([A, B, ...], DESC)` — send alliance invites |
| `accept_coalition` | `accept_coalition(COALITION_ID)` — accept invite; activates once all invitees accept |
| `reject_coalition` | `reject_coalition(COALITION_ID)` — decline invite |
| `leave_coalition` | `leave_coalition()` — break active coalition (incurs `-0.40` betrayal penalty) |
| `build_project` | `build_project()` — complete goal if `missing_goods` is empty (consumes goods) |
| `pass` | `pass()` — skip round |

### 3.3 Termination & REST API (`environment/server.py`, `v2.0.0`)
Episodes terminate when `all_agents_completed`, `no_agent_can_still_complete`, or `max_rounds_reached`.
- `POST /reset` (`seed`, `max_rounds`, `difficulty`, `want_completable`) → returns `session_id`, `observations`, `agent_ids`, and `info.instance` (with `max_completable` and `certificate`).
- `POST /step` (`session_id`, `agent_actions`) → returns `observations`, `rewards`, `done`, `info` (including `action_results`, `reward_details`, `resolution_order`, `conservation_holds`, and `episode_summary` on `done`).
- `GET /snapshot/{session_id}` → returns full JSON-serializable `MarketState` snapshot.
- `POST /close`, `GET /health`, `GET /state/{session_id}`.

---

## 4. The Model — Qwen2.5-1.5B-Instruct

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.5B parameters, GQA, SwiGLU, 152K vocab).
- **Quantization:** 4-bit NF4 via `bitsandbytes` (`~0.75 GB` weights).
- **LoRA Configuration (`config.yaml`):** Rank `r = 16`, `lora_alpha = 16` (effective scale `1.0`), `lora_dropout = 0.0`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (`~1%` trainable parameters).
- **Acceleration:** Unsloth `FastLanguageModel` custom CUDA kernels and `use_gradient_checkpointing = "unsloth"`.

---

## 5. GRPO — The Training Algorithm

GRPO (Group Relative Policy Optimization, DeepSeek 2024) eliminates PPO's separate critic model. For each prompt $x$, it samples $G = 4$ completions $\{o_1, \dots, o_G\}$ and computes group-relative advantages:

$$\hat{A}_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}, \qquad \bar{r} = \frac{1}{G}\sum_{i=1}^G r_i, \qquad \sigma_r = \sqrt{\frac{1}{G}\sum_{i=1}^G (r_i - \bar{r})^2}$$

Optimizing the clipped surrogate objective with KL regularization ($\beta = 0.01$):

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}\left[\min\left(\rho_i(\theta)\hat{A}_i,\; \text{clip}(\rho_i(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right)\right] + \beta\, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

### Hyperparameters (`config.yaml`)
- `num_generations`: `4` | `max_prompt_length`: `768` | `max_completion_length`: `64`
- `per_device_train_batch_size`: `2` | `gradient_accumulation_steps`: `4` (effective batch `8` prompts = `32` completions)
- `num_train_epochs`: `3` (`1,440` global steps on `60` rollout episodes = `2,880` samples)
- `learning_rate`: `5e-5` (`cosine`, `warmup_ratio: 0.05`, `max_grad_norm: 0.3`, `optim: adamw_8bit`)

---

## 6. Reward Functions & Live Per-Completion Scoring

### 6.1 Environment Rubric (`environment/reward.py`)
| Dimension | Weight | Trigger |
|---|---:|---|
| `W_TASK_COMPLETION` | `+1.00` | Building the goal project (once) |
| `W_PROGRESS` | `+0.50 × Δφ` | Potential-based progress: $\varphi(s) \in [0, 1]$ |
| `W_COALITION_DIVIDEND` | `+0.15` | Both parties to an accepted trade inside an active coalition |
| `W_EFFICIENCY` | `-0.05` | Per round elapsed while still in contention (finished agents stop paying) |
| `W_BETRAYAL` | `-0.40` | Leaving an active coalition (`leave_coalition()`) |
| `W_INVALID_ACTION` | `-0.05` | Rejected or unparseable action |

### 6.2 GRPO Training Rewards (`training/train.py`)
1. `reward_format`: `+0.5` if `is_well_formed(action)` else `-0.3` (uses the exact parser in `coalition_market/actions.py`).
2. `reward_env`: Restores `MarketState.from_snapshot(state_snapshot)` for **each of the 4 sampled completions**, applies it alongside `other_actions`, and computes the live `RubricScorer` reward. *(In v2's first run before commit `928fbd6`, static `reward_env` had zero within-group variance, causing `build_project` spam; live scoring eliminated that spam.)*
3. `reward_strategic`: Disabled by default (`use_strategic_bonus: false`) because paying `+0.3` for any non-`pass` action rewarded illegal moves.

---

## 7. Prompt Engineering & Unified Action Language

- `SYSTEM_PROMPT` (`coalition_market/prompt.py`) is generated directly from `coalition_market/actions.py`'s verb table and **never leaks reward weights**.
- `render_observation(obs, agent_id)` formats round, goal, requirements, inventory, missing goods, others' public inventories, pending trades with IDs, active coalition, and last 4 events, ending with `Action:`.
- Compact action descriptions reduced worst-case prompt length from `~728` tokens to `~618` tokens, fitting safely inside `max_prompt_length = 768`.

---

## 8. Data Pipeline, Config & Reproducibility

- **`config.yaml` + `coalition_market/config.py`:** Validates disjoint seed ranges (`train_seeds: [0, 1000)` vs `eval_seeds: [10000, 10040)` and `model_seeds: [10000, 10008)`), valid `difficulty` regimes (`[0.0, 0.25]` for training), and unknown config keys.
- **Environment Guard:** `make_env_client()` refuses `1.x` servers or `/reset` responses missing `certificate`/`max_completable`.
- **Dry-Run Mode:** `python training/train.py --dry-run --episodes 4` exercises the entire pipeline in ~3 seconds on CPU with `ScriptedStandIn`.
- **Run Records:** Every run writes `run_record.json` with `timestamp_utc`, `git_commit`, `git_dirty`, `config_fingerprint`, `versions`, and dataset/training stats.

---

## 9. Training Infrastructure & Generation Budget

- **Hardware:** Kaggle T4 GPU (15 GB VRAM), ~8–10 GB peak memory with NF4 + Unsloth + `adamw_8bit`.
- **Preflight Generation Budget (`train.py`):**
  - `60` rollout episodes × `48` agent-steps = `2,880` generations
  - `16` model eval episodes × `2` passes = `1,536` generations
  - Total = `4,416` generations (~`1.0–3.1 h` on T4, plus `num_generations=4` GRPO sampling).

---

## 10. Results & Analysis (v1 vs v2)

### 10.1 Exploit Gate (`scripts/measure_exploits.py`, Seeds `0–4`, Difficulties `0.0–1.0`)
| Policy | v1 Reward | v2 Reward | v2 Goals |
|---|---:|---:|---:|
| `cooperative` | `+0.90` | **`+2.00`** | `2.40` (100% max) |
| `ping_pong` | `-2.10` | `-2.39` | `0.00` |
| `all_pass` | `-2.40` | `-2.40` | `0.00` |
| `coalition_farm` | **`+40.80`** | `-2.40` | `0.00` |
| `random_pool` | `+7.20` | `-3.61` | `0.00` |
| `coalition_churn` | `+40.80` | `-4.20` | `0.00` |
| `build_spam` | `-2.40` | `-4.80` | `0.00` |
| `negative_theft` | `-1.70` | `-4.80` | `0.00` |
| **Margin** | **`-39.90`** | **`+4.39`** | — |

### 10.2 Held-Out Baselines (`scripts/eval.py`, Seeds `10000–10019`, `n=100`/policy)
| Policy | `d=0.0` | `d=0.25` | `d=0.5` | `d=0.75` | `d=1.0` |
|---|---|---|---|---|---|
| `cooperative` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `greedy_trade` | `34% [21–48%]` | `15% [7–23%]` | `5% [0–12%]` | `2% [0–8%]` | `0%` |
| `random_pool` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `all_pass` | `0%` | `0%` | `0%` | `0%` | `0%` |

### 10.3 Qwen2.5-1.5B GRPO Retrain (`928fbd6`, Held-Out Model Grid)
| Metric | Base Model | Run 1 (Static `reward_env`) | Run 2 (Live `reward_env`) |
|---|---|---|---|
| **Completion rate** | `0.0%` | `0.0%` | `0.0%` |
| **Well-formed syntax** | `84.1%` | `87.8%` | **`87.7%`** |
| **Invalid action rate** | `72.3%` | `75.0%` | `73.3%` |
| **`build_project` share** | `1.2%` | `27.2%` | **`0.0%`** |
| **`form_coalition` share** | `36.1%` | `70.3%` | **`98.3%`** |
| **`propose_trade` / `accept_trade`** | `16.3%` / `9.1%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |

**Analysis:** Live `reward_env` eliminated illegal `build_project` spam (`27.2% → 0.0%`) and improved syntax compliance (`84.1% → 87.7%`). However, 1-step GRPO still converged onto `form_coalition` (`98.3%`) because `form_coalition` is immediately legal on turn 1 (`+0.45` net), whereas `propose_trade` has delayed payoff contingent on another agent accepting in a subsequent round.

---

## 11. Complete Project Architecture

- `coalition_market/` — `instance.py`, `actions.py`, `prompt.py`, `config.py`, `runner.py`, `llm_policy.py`
- `environment/` — `market_state.py`, `reward.py`, `server.py`, `openenv.yaml`
- `training/` — `train.py`, `train.ipynb`
- `scripts/` — `eval.py`, `measure_exploits.py`
- `tests/` — `conftest.py`, `policies.py`, `test_actions.py`, `test_config.py`, `test_exploits.py`, `test_invariants.py`, `test_live_reward.py` (**164 tests**)
- `agent/` — `inference.py`
- `assets/` — `exploits_v1.json`, `exploits_v2.json`, `eval_baselines.json`
- `.github/workflows/ci.yml` — `pytest`, `measure_exploits.py`, `train.py --dry-run`, `ruff`

---

## 12. Saving, Loading & Deploying Adapters / Space

- **LoRA Adapters (~0.1 GB):** Saved via `model.save_pretrained()` and pushed to `Santhosh-14146/coalition-market-qwen2.5-grpo-v2`.
- **Docker Space (`v2.0.0`):** `Dockerfile` packages `environment/` + `coalition_market/` on port `7860` (`https://santhosh-14146-coalition-market-env.hf.space/health`).

---

## 13. Complete Glossary — From Absolute Zero

*(Includes all core RL/LLM terms from v1 — LLM, GRPO, PPO, Advantage $\hat{A}$, KL Divergence, LoRA, NF4, bitsandbytes, Unsloth, TRL, PEFT, KV Cache, Online RL, Credit Assignment — plus v2 additions:)*
- **Specification Gaming / Reward Hacking:** Optimizing a proxy reward (`+0.30/round` coalition bonus) in a way that achieves high score without performing the intended task.
- **Potential-Based Reward Shaping:** Adding $F(s, s') = \gamma\Phi(s') - \Phi(s)$ to a reward function; by Ng, Harada & Russell (1999), guaranteed to preserve the optimal policy.
- **Transfer Certificate:** Concrete list of `(giver, taker, goods)` transfers proving `max_completable` agents can finish an instance.
- **Goods Conservation Invariant:** `sum(inventories) + consumed == opening_pool` after every `/step`.
- **Bootstrap Confidence Interval:** Resampling episodes with replacement (95% CI) to quantify evaluation uncertainty.
- **Run Record:** JSON provenance file stamping `git_commit`, `git_dirty`, `config_fingerprint`, and dependency versions alongside every artifact.

---

## 14. Limitations, Future Work & References

### 14.1 Current Limitations & Next Steps
1. **1-Step Credit Assignment:** Single-step GRPO rewards immediate legality over delayed trade payoffs. **Fix:** SFT warmup on `Cooperative` oracle trajectories before GRPO, or multi-step episode-level GRPO rollouts.
2. **Model Scale:** At 1.5B parameters, even a hand-written `greedy_trade` heuristic only reaches `34%` at `d=0.0`. Testing `3B–7B` models after SFT warmup is the natural next experiment.

### 14.2 References
1. Shao et al. (2024), *DeepSeekMath* — GRPO. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
2. Ng, Harada & Russell (1999), *Policy invariance under reward transformations: Theory and application to reward shaping* (ICML 1999).
3. Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
4. Dettmers et al. (2023), *QLoRA: Efficient Finetuning of Quantized LLMs*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
5. Krakovna et al. (2020), *Specification gaming: the flip side of AI ingenuity*. DeepMind Blog.
