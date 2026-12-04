# Quickstart

## 1. Install

```bash
git clone https://github.com/Santhosh-Reddy-G/Coalition_Market.git
cd Coalition_Market
pip install -r requirements-dev.txt
```

`requirements.txt` alone is enough to *run* the environment; the dev file adds
pytest and ruff, which you want before changing anything about the reward.

## 2. Check it works

```bash
pytest -q                             # 153 tests
python scripts/measure_exploits.py    # must print ORDERING HOLDS
```

`measure_exploits.py` exits non-zero if any degenerate scripted policy ties or
beats the cooperative one. That is the gate worth watching: it is the property
the whole reward design exists to satisfy, and v1 failed it by 45x.

## 3. Run the environment

```bash
uvicorn environment.server:app --port 7860

curl localhost:7860/health
curl -X POST localhost:7860/reset -H 'Content-Type: application/json' \
     -d '{"seed": 5, "difficulty": 0.25}'
```

`/reset` returns the instance it generated, including `max_completable` — the
proven number of agents that can finish — and the `certificate` that realises
it. `difficulty` runs 0.0 (every agent can finish) to 1.0 (only one can), or
pass `want_completable` to name the winner count directly.

No server needed for evaluation; `--inprocess` runs the app in the same
process, which is also what CI does so the numbers come from the working tree:

```bash
python scripts/eval.py --inprocess
```

## 4. Training

Every setting lives in `config.yaml`. Read it before changing anything — the
comments explain why training runs at difficulty 0.0–0.25 rather than 0.5, and
why the strategic bonus is off.

**Dry run first.** This exercises config loading, rollout collection, dataset
construction, the reward functions and held-out evaluation, with a scripted
stand-in instead of the model and no GPU. Three seconds here beats finding a
broken pipeline forty minutes into a Kaggle session:

```bash
python training/train.py --dry-run --episodes 4
```

Then the real run:

```bash
export HF_TOKEN=hf_...
python training/train.py --config config.yaml --output-dir outputs/run
python scripts/eval.py --compare outputs/run/eval_before.json \
                                 outputs/run/eval_after.json
```

On Kaggle or Colab, open `training/train.ipynb` — it is a thin wrapper around
`train.py`, so the notebook cannot describe a different experiment from the one
the script runs.

Artefacts land in the output directory: `eval_before.json`, `eval_after.json`,
`rollouts.json`, `adapters/`, and `run_record.json` — which names the commit,
whether the tree was dirty, the config fingerprint, the dependency versions and
the seed ranges. That record is what makes a reported number checkable.

## 5. Running the agents

```bash
export OPENAI_API_KEY=sk-...          # or HF_TOKEN with API_BASE_URL set
export ENV_URL=http://localhost:7860
export MODEL_NAME=gpt-4.1-mini
export SEED=0 DIFFICULTY=0.0
python agent/inference.py
```

`inference.py` sends the prompt from `coalition_market/prompt.py` — the same
one training uses. In v1 these were two different prompts, so the published
adapters were optimised against a prompt the runner never sent.

## Troubleshooting

**`pytest` fails on `test_cooperation_achieves_the_proven_maximum`** — the
oracle could not realise a provable maximum. Either the certificate is wrong or
the action space cannot express it; in both cases no learned policy could do
better, so fix this before measuring anything.

**`measure_exploits.py` prints ORDERING VIOLATED** — a reward change made a
degenerate policy competitive again. The named tests in
`tests/test_exploits.py` say which exploit reopened.

**`load_config` raises on an unknown key** — deliberate. A typo in a
hyperparameter name that silently falls back to a default is how a run ends up
not matching its own record.

**`train.py` exits with "no CUDA device found"** — use `--dry-run`, which needs
no GPU.

**The HF Space is asleep** — `HttpEnvClient` retries, but a cold Space can take
30 seconds to wake. Hit `/health` once before starting a long run.
