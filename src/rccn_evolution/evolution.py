from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import json
import os
from pathlib import Path
import pickle
import platform
import time
from typing import Any

import numpy as np

from .kernel import simulate_population_lag_times


@dataclass
class EvolutionResult:
    output_dir: Path
    dominant_genotype: int
    dominant_j_path: Path
    population: np.ndarray
    final_counts: dict[int, float]
    history: list[dict[str, Any]]


def _get_lag_hist(lag_times: np.ndarray, max_t: int) -> np.ndarray:
    lag_times = lag_times.copy()
    lag_times[lag_times > max_t] = -1
    alive = lag_times[lag_times >= 0]
    return np.bincount(alive, minlength=max_t + 1)


def _generate_mutants(
    n_mutations: int,
    N: dict[int, np.ndarray],
    parent: int,
    f: dict[int, np.ndarray],
    t: int,
    T: int,
    new_genotypes: list[int],
) -> None:
    cells_per_mutant = (N[parent][t + 1] - N[parent][t]) / (n_mutations + 1)
    for child in new_genotypes:
        N[child] = np.zeros(T, dtype=np.float32)
        f[child] = np.zeros(T, dtype=np.int32)
        N[parent][t + 1] -= cells_per_mutant
        N[child][t + 1] += cells_per_mutant


def _estimate_growth_time(
    genotypes: np.ndarray,
    J_dict: dict[int, np.ndarray],
    lag_times: np.ndarray,
    growth_rate: float,
    carrying_capacity: int,
) -> int:
    total, t = 0, 0
    max_t = int(np.max(lag_times))
    N = np.zeros(len(J_dict))
    f = np.stack(
        [
            _get_lag_hist(lag_times[genotypes == genotype], max_t=max_t)
            for genotype in J_dict
        ]
    )
    while total < carrying_capacity:
        recovered = f[:, t] if t < f.shape[1] else 0
        N = N * np.exp(growth_rate * (1 - total / carrying_capacity)) + recovered
        total, t = np.ceil(np.sum(N)), t + 1
    return t


def legacy_ltee_growth(
    genotypes: np.ndarray,
    J_dict: dict[int, np.ndarray],
    lag_times: np.ndarray,
    *,
    growth_rate: float,
    mutation_rate: float,
    carrying_capacity: int,
    all_genotypes: set[int],
    max_time: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, list[int]]]:
    """Faithful local copy of the supplied ``ltee_growth`` behavior."""

    lag_times = lag_times.copy()
    positive = lag_times > 0
    lag_times[positive] -= np.min(lag_times[positive])
    T = _estimate_growth_time(
        genotypes, J_dict, lag_times, growth_rate, carrying_capacity
    )
    if max_time is not None:
        T = min(T, max_time)

    N = {g: np.zeros(T, dtype=np.float32) for g in J_dict}
    f = {
        g: _get_lag_hist(lag_times[genotypes == g], max_t=T)
        for g in J_dict
    }
    for g in N:
        N[g][0] = f[g][0]

    parent_mutants: dict[int, list[int]] = {}
    for t in range(T - 1):
        total = min(sum(N[g][t] for g in J_dict), carrying_capacity)
        new_mutants_this_step: dict[int, int] = {}
        for g in J_dict:
            N[g][t + 1] = (
                N[g][t]
                * np.exp(growth_rate * (1 - total / carrying_capacity))
                + f[g][t + 1]
            )
            n_mutations = np.random.binomial(
                n=N[g][t + 1] - N[g][t], p=mutation_rate
            )
            if n_mutations:
                first = max(all_genotypes) + 1
                children = list(range(first, first + n_mutations))
                all_genotypes.update(children)
                _generate_mutants(n_mutations, N, g, f, t, T, children)
                parent_mutants.setdefault(g, []).extend(children)
                new_mutants_this_step.update({child: g for child in children})
        J_dict.update(
            {
                child: J_dict[new_mutants_this_step[child]]
                for child in new_mutants_this_step
            }
        )

    # Intentionally preserve the legacy reporting behavior.
    for g in J_dict:
        N[g] += np.count_nonzero(genotypes == g)
    return N, parent_mutants


def kill_antibiotic(
    lag_times: np.ndarray,
    antibiotic_start: int,
    antibiotic_end: int,
    *,
    default_surviving_frac: float = 0.05,
) -> np.ndarray:
    """Kill cells whose lag is in the left-closed antibiotic interval."""

    to_kill = (lag_times >= antibiotic_start) & (lag_times < antibiotic_end)
    if np.all(to_kill):
        to_kill = np.argsort(lag_times)[
            : int(len(lag_times) * (1 - default_surviving_frac))
        ]
    lag_times[to_kill] = -1
    return lag_times


def sample_population(
    final_counts: dict[int, float],
    sampled_population_size: int,
    J_dict: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    repeated = np.repeat(list(final_counts.keys()), list(final_counts.values()))
    genotype_ids = np.random.choice(repeated, size=sampled_population_size)
    Js = np.stack([J_dict[int(genotype)] for genotype in genotype_ids])
    return genotype_ids, Js


def j_sigma(n_loops: int) -> float:
    return float(1.5 / np.sqrt(n_loops))


class RowColumnMutator:
    def __init__(self, topology: np.ndarray):
        self.sigma = j_sigma(len(topology))
        self.records: dict[int, dict[str, Any]] = {}

    def mutate(
        self,
        J_dict: dict[int, np.ndarray],
        parent_mutants: dict[int, list[int]],
    ) -> None:
        if not parent_mutants:
            return
        n_loops = next(iter(J_dict.values())).shape[-1]
        for parent, children in parent_mutants.items():
            for child in children:
                mutant = np.copy(J_dict[parent])
                loop_i = int(np.random.choice(n_loops))
                connections = self.sigma * np.random.randn(n_loops)
                row_column = int(np.random.choice(2))
                if row_column:
                    mutant[:, loop_i] = connections
                else:
                    mutant[loop_i, :] = connections
                mutant = (
                    (mutant - np.mean(mutant)) / np.std(mutant) * self.sigma
                )
                mutant[np.diag_indices(n_loops)] = 0
                J_dict[child] = mutant.astype(np.float32)
                self.records[child] = {
                    "parent_id": int(parent),
                    "mutated_node": loop_i,
                    "mutated_connections": connections.astype(np.float64),
                    "row_col_mutation": ["row", "col"][row_column],
                }


def _apply_mutation(
    parent_j: np.ndarray,
    record: dict[str, Any],
    sigma: float,
) -> np.ndarray:
    mutant = np.copy(parent_j)
    loop_i = int(record["mutated_node"])
    connections = np.asarray(record["mutated_connections"])
    if record["row_col_mutation"] == "col":
        mutant[:, loop_i] = connections
    else:
        mutant[loop_i, :] = connections
    mutant = (mutant - np.mean(mutant)) / np.std(mutant) * sigma
    mutant[np.diag_indices(len(mutant))] = 0
    return mutant.astype(np.float32)


def reconstruct_j_dict(
    ancestor_j: np.ndarray,
    topology: np.ndarray,
    genotype_ids: set[int],
    mutation_records: dict[int, dict[str, Any]],
) -> dict[int, np.ndarray]:
    cache: dict[int, np.ndarray] = {0: np.asarray(ancestor_j, dtype=np.float32)}
    sigma = j_sigma(len(topology))

    def reconstruct(genotype: int) -> np.ndarray:
        if genotype in cache:
            return cache[genotype]
        record = mutation_records[genotype]
        parent = reconstruct(int(record["parent_id"]))
        cache[genotype] = _apply_mutation(parent, record, sigma)
        return cache[genotype]

    for genotype in sorted(genotype_ids):
        reconstruct(genotype)
    return cache


def _atomic_pickle(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _environment_metadata() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else None,
    }


def run_evolution(
    ancestor_j: np.ndarray,
    topology: np.ndarray,
    *,
    output_dir: str | Path,
    seed: int,
    tw_steps: int,
    steps_per_hour: int,
    ta_steps: int | None,
    cycles: int,
    bottleneck_size: int,
    carrying_capacity: int,
    growth_rate_per_step: float,
    mutation_rate: float,
    survival_floor: float,
    equilibration_steps: int,
    relaxation_steps: int,
    spins_p: float,
    device: str,
    ancestor_j_source: str | None = None,
    ancestor_j_sha256: str | None = None,
    resume: bool = True,
) -> EvolutionResult:
    """Run the supplied evolution algorithm with resumable compact checkpoints."""

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pkl"
    ancestor_j = np.asarray(ancestor_j, dtype=np.float32)
    topology = np.asarray(topology, dtype=np.int32)

    if resume and checkpoint_path.exists():
        with checkpoint_path.open("rb") as handle:
            checkpoint = pickle.load(handle)
        if checkpoint["seed"] != seed or checkpoint["tw_steps"] != tw_steps:
            raise ValueError("checkpoint does not match requested run")
        if checkpoint["steps_per_hour"] != steps_per_hour:
            raise ValueError("checkpoint time conversion does not match requested run")
        if checkpoint["ta_steps"] != ta_steps or checkpoint["cycles"] != cycles:
            raise ValueError("checkpoint antibiotic/cycle settings do not match")
        checkpoint_growth_rate = checkpoint.get(
            "growth_rate_per_step", checkpoint.get("growth_rate")
        )
        if checkpoint_growth_rate is None or not np.isclose(
            checkpoint_growth_rate, growth_rate_per_step
        ):
            raise ValueError("checkpoint growth rate does not match requested run")
        start_cycle = int(checkpoint["cycle"])
        population = checkpoint["population"]
        all_genotypes = set(checkpoint["all_genotypes"])
        history = checkpoint["history"]
        final_counts = checkpoint["final_counts"]
        mutator = RowColumnMutator(topology)
        mutator.records = checkpoint["mutation_records"]
        J_dict = reconstruct_j_dict(
            ancestor_j, topology, all_genotypes, mutator.records
        )
        np.random.set_state(checkpoint["numpy_random_state"])
    else:
        np.random.seed(seed)
        start_cycle = 0
        population = np.zeros(bottleneck_size, dtype=np.uint32)
        all_genotypes = {0}
        history: list[dict[str, Any]] = []
        final_counts: dict[int, float] = {0: float(bottleneck_size)}
        J_dict = {0: ancestor_j}
        mutator = RowColumnMutator(topology)

    metadata = {
        "seed": seed,
        "ancestor_j_source": ancestor_j_source,
        "ancestor_j_sha256": ancestor_j_sha256,
        "steps_per_hour": steps_per_hour,
        "tw_steps": tw_steps,
        "tw_hours": tw_steps / steps_per_hour,
        "ta_steps": ta_steps,
        "ta_hours": None if ta_steps is None else ta_steps / steps_per_hour,
        "cycles": cycles,
        "bottleneck_size": bottleneck_size,
        "carrying_capacity": carrying_capacity,
        "growth_rate_per_hour": growth_rate_per_step * steps_per_hour,
        "growth_rate_per_step": growth_rate_per_step,
        "growth_rate_conversion": (
            "growth_rate_per_step = growth_rate_per_hour / steps_per_hour"
        ),
        "mutation_rate": mutation_rate,
        "survival_floor": survival_floor,
        "equilibration_steps": equilibration_steps,
        "relaxation_steps": relaxation_steps,
        "spins_p": spins_p,
        "device": device,
        "legacy_semantics": True,
        "documented_corrections": {
            "antibiotic_lower_boundary_inclusive": True,
        },
        "environment": _environment_metadata(),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )

    for cycle in range(start_cycle + 1, cycles + 1):
        cycle_start = time.monotonic()
        Js = np.stack([J_dict[int(g)] for g in population])
        lag_result = simulate_population_lag_times(
            Js,
            topology,
            tw_steps=tw_steps,
            equilibration_steps=equilibration_steps,
            relaxation_steps=relaxation_steps,
            spins_p=spins_p,
            device=device,
        )
        lag_steps = lag_result.lag_steps.copy()
        mean_lag_before_killing = float(np.mean(lag_steps))
        if ta_steps is not None:
            kill_antibiotic(
                lag_steps,
                0,
                ta_steps,
                default_surviving_frac=survival_floor,
            )

        N, parent_mutants = legacy_ltee_growth(
            population,
            J_dict,
            lag_steps,
            growth_rate=growth_rate_per_step,
            mutation_rate=mutation_rate,
            carrying_capacity=carrying_capacity,
            all_genotypes=all_genotypes,
        )
        mutator.mutate(J_dict, parent_mutants)
        final_counts = {int(g): float(N[g][-1]) for g in N}
        population, _ = sample_population(final_counts, bottleneck_size, J_dict)
        sample_counts = Counter(int(g) for g in population)
        dominant_sampled, dominant_sampled_count = sample_counts.most_common(1)[0]
        dominant_pre = max(final_counts, key=lambda g: [final_counts[g]])
        history.append(
            {
                "cycle": cycle,
                "elapsed_seconds": round(time.monotonic() - cycle_start, 3),
                "n_genotypes_total": len(all_genotypes),
                "n_genotypes_sampled": len(sample_counts),
                "n_new_mutants": sum(len(v) for v in parent_mutants.values()),
                "dominant_pre_bottleneck": dominant_pre,
                "dominant_pre_bottleneck_count": final_counts[dominant_pre],
                "dominant_sampled": dominant_sampled,
                "dominant_sampled_fraction": dominant_sampled_count / len(population),
                "mean_lag_steps_before_killing": mean_lag_before_killing,
                "n_survivors_after_killing": int(np.count_nonzero(lag_steps >= 0)),
            }
        )

        checkpoint = {
            "seed": seed,
            "steps_per_hour": steps_per_hour,
            "tw_steps": tw_steps,
            "ta_steps": ta_steps,
            "cycles": cycles,
            "growth_rate_per_step": growth_rate_per_step,
            "cycle": cycle,
            "population": population,
            "all_genotypes": sorted(all_genotypes),
            "history": history,
            "final_counts": final_counts,
            "mutation_records": mutator.records,
            "numpy_random_state": np.random.get_state(),
        }
        _atomic_pickle(checkpoint_path, checkpoint)
        _write_csv(output_dir / "history.csv", history)
        print(json.dumps({"event": "cycle_complete", **history[-1]}), flush=True)

    dominant = max(final_counts, key=lambda g: [final_counts[g]])
    dominant_j_path = output_dir / "dominant_J.npy"
    np.save(dominant_j_path, J_dict[dominant])
    np.save(output_dir / "final_population.npy", population)
    with (output_dir / "mutation_records.pkl").open("wb") as handle:
        pickle.dump(mutator.records, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _write_csv(
        output_dir / "final_counts.csv",
        [
            {"genotype": genotype, "count": count}
            for genotype, count in sorted(
                final_counts.items(), key=lambda item: item[1], reverse=True
            )
        ],
    )
    (output_dir / "complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "dominant_genotype": dominant,
                "dominant_count": final_counts[dominant],
                "cycles": cycles,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return EvolutionResult(
        output_dir=output_dir,
        dominant_genotype=dominant,
        dominant_j_path=dominant_j_path,
        population=population,
        final_counts=final_counts,
        history=history,
    )
