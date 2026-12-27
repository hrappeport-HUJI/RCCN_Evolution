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
from .attractors import (
    NoStressTrajectory,
    NoStressTrajectoryConfig,
    choose_stability_space,
    convergence_metrics,
    flip_spins,
    make_observable_spaces,
    ridge_linear_stability,
    simulate_no_stress_trajectory,
    weighted_loop_total,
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
    "NoStressTrajectory",
    "NoStressTrajectoryConfig",
    "choose_stability_space",
    "convergence_metrics",
    "flip_spins",
    "make_observable_spaces",
    "ridge_linear_stability",
    "simulate_no_stress_trajectory",
    "weighted_loop_total",
]
