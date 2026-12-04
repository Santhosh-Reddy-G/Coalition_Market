"""
config.py
---------
Load ``config.yaml`` into typed objects, and stamp a run record.

v1's settings lived in notebook cells, and the notebook in the repo described a
different experiment from the one that produced the reported number: 60 rollout
episodes against 30, three epochs against one, ``max_seq_length`` 1024 against
768, 12 rounds against 10, a merged 16-bit export against LoRA adapters.
Nothing tied the two together -- no config file, no logged run, no seed record
-- so the headline result was not reproducible from the repository.

:func:`load_config` is the single reader, used by training, evaluation and the
run record alike.  :func:`run_record` captures what would be needed to
reproduce a number: the config, the git commit, the dependency versions and the
seed ranges.  It is written beside every result.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = ["Config", "DEFAULT_CONFIG_PATH", "load_config", "run_record"]

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml"
)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


@dataclass
class EnvConfig:
    url: str = "inprocess"
    max_rounds: int = 12
    difficulty: float = 0.0

    @property
    def in_process(self) -> bool:
        return self.url.strip().lower() in ("", "inprocess", "in-process", "local")


@dataclass
class InstanceConfig:
    train_seeds: Sequence[int] = (0, 1000)
    eval_seeds: Sequence[int] = (10000, 10040)
    train_difficulties: Sequence[float] = (0.0, 0.25)
    eval_difficulties: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def train_seed_list(self) -> list[int]:
        return list(range(int(self.train_seeds[0]), int(self.train_seeds[1])))

    def eval_seed_list(self) -> list[int]:
        return list(range(int(self.eval_seeds[0]), int(self.eval_seeds[1])))

    def overlap(self) -> list[int]:
        """Seeds in both ranges.  Must be empty, and :meth:`Config.validate` checks it."""
        return sorted(set(self.train_seed_list()) & set(self.eval_seed_list()))


@dataclass
class ModelConfig:
    base: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_seq_length: int = 1024
    load_in_4bit: bool = True
    output_repo: str = "coalition-market-qwen2.5-grpo"


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 16
    dropout: float = 0.0
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass
class RolloutConfig:
    episodes: int = 60
    temperature: float = 0.4
    max_new_tokens: int = 48


@dataclass
class GrpoConfig:
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 0.3
    num_generations: int = 4
    max_prompt_length: int = 512
    max_completion_length: int = 48
    beta: float = 0.01
    optim: str = "adamw_8bit"
    logging_steps: int = 5
    save_steps: int = 50
    save_total_limit: int = 3
    seed: int = 42


@dataclass
class RewardFuncConfig:
    format_weight: float = 0.5
    format_penalty: float = 0.3
    use_strategic_bonus: bool = False


@dataclass
class EvalConfig:
    repeats: int = 1
    confidence: float = 0.95
    baselines: Sequence[str] = ("random_pool", "all_pass", "greedy_trade", "cooperative")
    #: Grid for LLM policies, which is deliberately much smaller than the
    #: scripted one. A scripted policy costs microseconds an episode; a 1.5B
    #: model costs one generation per agent per round, so the full
    #: 40-seed x 5-difficulty grid is 9,600 generations per evaluation pass and
    #: roughly a day of T4 time for the two passes. These seeds are a subset of
    #: ``instances.eval_seeds`` and stay disjoint from training.
    model_seeds: Sequence[int] = (10000, 10008)
    model_difficulties: Sequence[float] = (0.0, 0.25)

    def model_seed_list(self) -> list[int]:
        return list(range(int(self.model_seeds[0]), int(self.model_seeds[1])))


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    instances: InstanceConfig = field(default_factory=InstanceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    grpo: GrpoConfig = field(default_factory=GrpoConfig)
    reward_funcs: RewardFuncConfig = field(default_factory=RewardFuncConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    #: Where this came from, so a run record can name it.
    source_path: str | None = None

    def validate(self) -> None:
        """Refuse configurations that would quietly invalidate a result."""
        overlap = self.instances.overlap()
        if overlap:
            raise ValueError(
                f"train and eval seed ranges overlap on {len(overlap)} seeds "
                f"(e.g. {overlap[:5]}): evaluation would not be held out"
            )
        if not self.instances.eval_seed_list():
            raise ValueError("eval_seeds is an empty range")
        for name, levels in (
            ("train_difficulties", self.instances.train_difficulties),
            ("eval_difficulties", self.instances.eval_difficulties),
        ):
            for level in levels:
                if not 0.0 <= float(level) <= 1.0:
                    raise ValueError(f"{name} contains {level}, must be in [0.0, 1.0]")
        model_seeds = set(self.eval.model_seed_list())
        if not model_seeds:
            raise ValueError("eval.model_seeds is an empty range")
        if model_seeds & set(self.instances.train_seed_list()):
            raise ValueError(
                "eval.model_seeds overlaps the training range: the model would "
                "be evaluated on instances it trained on"
            )
        if self.grpo.num_generations < 2:
            raise ValueError(
                "GRPO needs num_generations >= 2: the advantage is the spread "
                "within the group, and a group of one has none"
            )

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "source_path"}

    def fingerprint(self) -> str:
        """Stable hash of the settings, for tagging artefacts with their config."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_SECTIONS = {
    "env": EnvConfig,
    "instances": InstanceConfig,
    "model": ModelConfig,
    "lora": LoraConfig,
    "rollout": RolloutConfig,
    "grpo": GrpoConfig,
    "reward_funcs": RewardFuncConfig,
    "eval": EvalConfig,
}


def _parse_yaml(text: str) -> dict:
    """Read the config.

    Uses PyYAML when it is installed and falls back to a small parser covering
    exactly the shapes this file uses -- nested maps, scalars, inline lists and
    dash lists.  The fallback is here so that ``scripts/eval.py`` runs in a
    bare CI container without adding a dependency for one file; anything more
    elaborate than the current config should install PyYAML instead of growing
    this function.
    """
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except ImportError:
        pass

    def scalar(raw: str) -> Any:
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            return [scalar(p) for p in inner.split(",")] if inner else []
        if raw.startswith(("'", '"')) and raw.endswith(("'", '"')):
            return raw[1:-1]
        low = raw.lower()
        if low in ("true", "yes"):
            return True
        if low in ("false", "no"):
            return False
        if low in ("null", "none", "~", ""):
            return None
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            return raw

    root: dict[str, Any] = {}
    section: str | None = None
    pending_list: tuple | None = None  # (container, key)

    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        body = line.split(" #")[0].rstrip()
        indent = len(body) - len(body.lstrip())
        stripped = body.strip()

        if stripped.startswith("- "):
            if pending_list is None:
                raise ValueError(f"list item outside a key: {line!r}")
            container, key = pending_list
            container.setdefault(key, []).append(scalar(stripped[2:]))
            continue

        key, _, raw = stripped.partition(":")
        key = key.strip()
        if indent == 0:
            section = key
            root[section] = {}
            pending_list = None
            if raw.strip():
                root[section] = scalar(raw)
            continue

        target = root.setdefault(section or "", {})
        if not isinstance(target, dict):
            continue
        if raw.strip():
            target[key] = scalar(raw)
            pending_list = None
        else:
            pending_list = (target, key)
    return root


def load_config(path: str | None = None) -> Config:
    """Read a config file into a validated :class:`Config`.

    Unknown keys are an error, not a warning: a typo in a hyperparameter name
    that silently falls back to a default is exactly how a run ends up not
    matching its own record.
    """
    path = path or DEFAULT_CONFIG_PATH
    with open(path) as handle:
        raw = _parse_yaml(handle.read())

    kwargs: dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        values = raw.get(name) or {}
        if not isinstance(values, Mapping):
            raise ValueError(f"section {name!r} should be a mapping, got {values!r}")
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(
                f"unknown key(s) in section {name!r}: {', '.join(unknown)} "
                f"(known: {', '.join(sorted(known))})"
            )
        kwargs[name] = cls(**values)

    unknown_sections = sorted(set(raw) - set(_SECTIONS))
    if unknown_sections:
        raise ValueError(f"unknown config section(s): {', '.join(unknown_sections)}")

    config = Config(**kwargs, source_path=os.path.abspath(path))
    config.validate()
    return config


# ---------------------------------------------------------------------------
# Run record
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=os.path.dirname(DEFAULT_CONFIG_PATH),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def run_record(config: Config, **extra: Any) -> dict:
    """What a reader needs to reproduce a number.

    Written beside every result: the exact config, its fingerprint, the git
    commit and whether the tree was dirty, the Python and library versions, and
    whatever the caller adds.  v1 reported 14.20 with no record of any of this,
    which is why the number could not be checked against the repository.
    """
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "trl", "peft", "unsloth", "fastapi"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[package] = "not installed"

    dirty = _git("status", "--porcelain")
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "config_path": config.source_path,
        "config_fingerprint": config.fingerprint(),
        "config": config.to_dict(),
        "versions": versions,
        **extra,
    }
