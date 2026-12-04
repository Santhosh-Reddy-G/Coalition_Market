"""Coalition Market: instance generation and shared world definitions."""

from .instance import (  # noqa: F401
    ALL_GOODS,
    CONSTRUCTION_GOALS,
    DEFAULT_AGENT_IDS,
    Instance,
    Transfer,
    feasible_for,
    generate_instance,
    max_completable_set,
    target_completable,
)

__version__ = "2.0.0"
