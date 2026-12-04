# Regenerating the committed artefacts

The three JSON files in `assets/` are the evidence for the README's claims, so
their provenance has to be right. The ones currently committed were generated
in a sandbox: they are stamped `git_commit: 689b2123` — the *original v1*
commit — with `git_dirty: true`, and `eval_baselines.json` records a config
from before the preflight patch (`max_prompt_length: 512`, no `model_seeds`).

The numbers are correct. The provenance is not, and provenance is the whole
point of a run record. Regenerate all three from a clean tree:

```bash
git status --porcelain          # must be empty

# the before/after exploit table: only environment/ moves between the columns
git checkout 689b212 -- environment/
python scripts/measure_exploits.py --out assets/exploits_v1.json
git checkout HEAD -- environment/
python scripts/measure_exploits.py --out assets/exploits_v2.json

# the held-out baselines
python scripts/eval.py --inprocess --seeds 10000 10020 --out assets/eval_baselines.json

# confirm it reproduces what the README says
python scripts/measure_exploits.py --compare assets/exploits_v1.json assets/exploits_v2.json

git add assets && git commit -m "chore(assets): regenerate measurements with correct provenance"
```

Expect, from the current code:

| policy | v1 | v2 |
| --- | --- | --- |
| `coalition_farm` | +40.80 | −2.40 |
| `coalition_churn` | +40.80 | −4.20 |
| `random_pool` | +7.20 | −3.61 |
| `cooperative` | +0.90 | +2.00 |
| margin | −39.90 | +4.39 |

`greedy_trade` held out: 34% / 15% / 5% / 2% / 0% across difficulties
0.0 → 1.0. `cooperative`: 100% everywhere.

If a figure moves, something changed in the environment and the README needs
updating with it — which is the point of being able to regenerate.

## What changed in this patch

`scripts/measure_exploits.py` now writes a run record (commit, dirty flag,
config fingerprint, dependency versions) into its output and prints the commit
in its header, the same as `scripts/eval.py` already did. The two artefacts
carrying the project's headline claim had no commit stamp at all.
