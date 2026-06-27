---
title: Coalition Market — OpenEnv Multi-Agent Environment
emoji: 🏗️
colorFrom: purple
colorTo: teal
sdk: docker
pinned: true
license: mit
---

# Coalition Market

**A multi-agent negotiation environment for OpenEnv Hackathon 2026**

Built by: [Your Team Name] | Theme: Multi-Agent Interactions

---

## What Is This?

Coalition Market is a resource-allocation negotiation environment where **4 LLM agents** must trade goods, form strategic alliances, and race to complete construction projects — all while deciding when to cooperate and when to betray.

It is built on [OpenEnv](https://github.com/facebookresearch/openenv) and exposes a standard Gymnasium-style HTTP API (`reset / step / close`).

**Why it's interesting for LLM training:**
LLMs trained on text are good at single-turn reasoning but poor at sustained multi-step negotiation where other agents have hidden goals and can defect. This environment specifically stresses **theory-of-mind** (inferring others' goals from their trading behaviour) and **strategic commitment** (deciding whether a coalition promise is worth keeping).

---

## The World

| | |
|---|---|
| **Agents** | A, B, C, D — each controlled by an LLM |
| **Resources** | Iron, Coal, Stone, Water, Wood, Clay |
| **Goals** | Each agent must build a construction project (Steel Mill, Aqueduct, etc.) |
| **Constraint** | No agent starts with all the goods they need — cooperation is mandatory |
| **Rounds** | 12 max per episode |

### Partial Observability
- ✅ All agents can see each other's **inventories** (public)
- ❌ No agent can see another's **private goal** (hidden)
- → Agents must infer others' needs from their trading behaviour

---

## Action Space

```
propose_trade(TO_AGENT, {GOOD: QTY}, {GOOD: QTY})   # offer a trade
accept_trade(TRADE_ID)                                # accept a pending trade
reject_trade(TRADE_ID)                               # decline a trade
form_coalition([AGENT_IDS], GOAL_DESCRIPTION)        # propose an alliance
build_project()                                      # complete your goal
pass()                                               # skip this round
```

---

## Reward Signal (Multi-Dimensional)

| Dimension | Value | Trigger |
|---|---|---|
| Task completion | **+1.00** | Agent builds its goal project |
| Coalition bonus | **+0.30** per partner | Active coalition member per round |
| Efficiency penalty | **−0.05** | Every round elapsed |
| Betrayal penalty | **−0.40** | Breaking a coalition promise |
| Trade progress | **+0.10** per good | Receiving a previously-missing good |

The intermediate rewards (efficiency + coalition + trade progress) provide **dense gradient signal** every step — not just 0/1 at episode end. This is what makes the environment trainable.

---

## API Reference

### `POST /reset`
```json
{ "seed": 42, "max_rounds": 12 }
```
Returns:
```json
{
  "session_id": "...",
  "observations": { "A": {...}, "B": {...}, "C": {...}, "D": {...} },
  "agent_ids": ["A", "B", "C", "D"]
}
```

### `POST /step`
```json
{
  "session_id": "...",
  "agent_actions": {
    "A": "propose_trade(B, {Iron: 1}, {Stone: 2})",
    "B": "accept_trade(abc123)",
    "C": "form_coalition([A, C], share iron for clay)",
    "D": "build_project()"
  }
}
```
Returns observations, rewards (per agent), done flag, and info with reward breakdown.

### `GET /health`
```json
{ "status": "ok", "environment": "coalition_market", "version": "1.0.0" }
```

---

## Results

> Training plots and reward curves will be added after the onsite training session (25–26 Apr).

**Baseline (random policy):** ~0.05 mean reward/step
**Trained (GRPO on Qwen2.5-1.5B):** ~0.38 mean reward/step *(preliminary)*

![Reward curve](assets/reward_curve.png)

---

## Project Structure

```
coalition_market/
├── environment/
│   ├── server.py          # OpenEnv HTTP server (FastAPI)
│   ├── market_state.py    # World state, trade logic, coalitions
│   ├── reward.py          # Multi-dimensional Rubric scorer
│   └── openenv.yaml       # OpenEnv manifest
├── agent/
│   └── inference.py       # Multi-agent LLM runner
├── training/
│   └── train.ipynb        # GRPO training (Unsloth + TRL) [Colab]
├── test_local.py          # End-to-end local test suite
├── Dockerfile             # Environment server container
├── requirements.txt
└── README.md
```

---

## Run Locally

```bash
# 1. Install dependencies
pip install fastapi uvicorn openai

# 2. Start the environment server
cd environment && python server.py

# 3. In another terminal — run local tests (no API key needed)
python test_local.py

# 4. Run the agent (requires HF_TOKEN / OpenAI key)
export HF_TOKEN=hf_...
export ENV_URL=http://localhost:8000
cd agent && python inference.py
```

---

## Links

- 📝 [Mini-blog on Hugging Face](https://huggingface.co/blog/YOUR_USERNAME/coalition-market)
- 🎥 [Demo video](https://youtube.com/YOUR_VIDEO)
- 📊 [Training run (Weights & Biases)](https://wandb.ai/YOUR_RUN)
- 🤗 [Trained model](https://huggingface.co/YOUR_USERNAME/coalition-market-qwen)
- 📓 [Training Colab notebook](https://colab.research.google.com/YOUR_NOTEBOOK)

---

*Built for OpenEnv Hackathon 2026 — Meta × Hugging Face × PyTorch × Scaler School of Technology*