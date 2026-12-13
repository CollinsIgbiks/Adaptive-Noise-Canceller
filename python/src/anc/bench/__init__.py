"""Synthetic test bench: known plant, scenarios A-E, metrics, theory, ensemble runner."""

from . import config, theory
from .metrics import (block_power, convergence_index, misalignment, steady_state,
                      to_db, tone_amplitude)
from .plant import make_plant
from .runner import EnsembleResult, run_ensemble
from .scenarios import FS, FS_HUM, Scenario, case_a, case_b, case_c, case_d, case_e

__all__ = [
    "config", "theory",
    "FS", "FS_HUM", "Scenario", "case_a", "case_b", "case_c", "case_d", "case_e",
    "make_plant", "run_ensemble", "EnsembleResult",
    "misalignment", "block_power", "steady_state", "convergence_index",
    "to_db", "tone_amplitude",
]