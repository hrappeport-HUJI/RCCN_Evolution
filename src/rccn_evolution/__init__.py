"""RCCN simulations and in-silico evolution."""

__version__ = "0.1.0"

from .rccn import (
    RCCNParameters,
    create_connection_matrix,
    create_spins,
    field_strength,
    gen_topology,
    j_sigma,
    simulate_lag_times,
    simulate_lag_times_batched,
    simulate_lag_times_batched_torch,
    simulate_lag_times_torch,
)
from .evolution import (
    EvolutionConfig,
    EvolutionResult,
    RowColumnMutator,
    logistic_growth,
    run_evolution,
)

__all__ = [
    "__version__",
    "RCCNParameters",
    "create_connection_matrix",
    "create_spins",
    "field_strength",
    "gen_topology",
    "j_sigma",
    "simulate_lag_times",
    "simulate_lag_times_batched",
    "simulate_lag_times_batched_torch",
    "simulate_lag_times_torch",
    "EvolutionConfig",
    "EvolutionResult",
    "RowColumnMutator",
    "logistic_growth",
    "run_evolution",
]
