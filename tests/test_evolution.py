import json

import numpy as np
import pytest

from rccn_evolution.evolution import (
    RowColumnMutator,
    j_sigma,
    kill_antibiotic,
    legacy_ltee_growth,
    reconstruct_j_dict,
    run_evolution,
)


def test_growth_matches_supplied_code_without_killing():
    genotypes = np.asarray([0, 0, 1, 1], dtype=np.int32)
    lag_steps = np.asarray([1, 3, 2, 4], dtype=np.int32)
    J_dict = {0: np.zeros((2, 2)), 1: np.ones((2, 2))}

    N, mutants = legacy_ltee_growth(
        genotypes,
        J_dict,
        lag_steps,
        growth_rate=0.2,
        mutation_rate=0,
        carrying_capacity=40,
        all_genotypes={0, 1},
    )

    assert mutants == {}
    assert np.isclose(N[0][-1], 23.61859130859375)
    assert np.isclose(N[1][-1], 19.88560676574707)


def test_growth_matches_supplied_code_with_dead_cell():
    genotypes = np.asarray([0, 0, 1, 1], dtype=np.int32)
    lag_steps = np.asarray([-1, 3, 2, 4], dtype=np.int32)
    J_dict = {0: np.zeros((2, 2)), 1: np.ones((2, 2))}

    N, _ = legacy_ltee_growth(
        genotypes,
        J_dict,
        lag_steps,
        growth_rate=0.2,
        mutation_rate=0,
        carrying_capacity=40,
        all_genotypes={0, 1},
    )

    assert np.isclose(N[0][-1], 14.975808143615723)
    assert np.isclose(N[1][-1], 28.511659622192383)


def test_antibiotic_interval_and_total_extinction_floor():
    lags = np.asarray([0, 1, 19, 20, 21], dtype=np.int32)
    kill_antibiotic(lags, 0, 20)
    assert np.array_equal(lags, [-1, -1, -1, 20, 21])

    all_killed = np.asarray([1, 2, 3, 4], dtype=np.int32)
    kill_antibiotic(all_killed, 0, 10, default_surviving_frac=0.05)
    assert np.array_equal(all_killed, [-1, -1, -1, 4])


def test_mutation_record_reconstructs_exact_matrix():
    topology = np.asarray([3, 4, 2, 5, 3], dtype=np.int32)
    rng = np.random.default_rng(99)
    ancestor = rng.normal(size=(5, 5)).astype(np.float32)
    np.fill_diagonal(ancestor, 0)
    J_dict = {0: ancestor, 1: ancestor}
    mutator = RowColumnMutator(topology)

    np.random.seed(123)
    mutator.mutate(J_dict, {0: [1]})
    reconstructed = reconstruct_j_dict(ancestor, topology, {0, 1}, mutator.records)

    assert np.array_equal(reconstructed[1], J_dict[1])


def test_complete_seeded_toy_evolution_is_reproducible(tmp_path):
    topology = np.asarray([3, 4, 2, 5, 3], dtype=np.int32)
    rng = np.random.default_rng(2026)
    ancestor = (
        j_sigma(len(topology))
        * rng.normal(size=(len(topology), len(topology)))
    ).astype(np.float32)
    np.fill_diagonal(ancestor, 0)
    common = dict(
        seed=314159,
        tw_steps=5,
        steps_per_hour=20,
        ta_steps=3,
        cycles=3,
        bottleneck_size=8,
        carrying_capacity=30,
        growth_rate_per_step=0.2,
        mutation_rate=0.05,
        survival_floor=0.05,
        equilibration_steps=10,
        relaxation_steps=20,
        spins_p=0.5,
        device="cpu",
        resume=True,
    )

    first = run_evolution(
        ancestor, topology, output_dir=tmp_path / "first", **common
    )
    second = run_evolution(
        ancestor, topology, output_dir=tmp_path / "second", **common
    )

    def scientific_history(history):
        return [
            {key: value for key, value in row.items() if key != "elapsed_seconds"}
            for row in history
        ]

    assert scientific_history(first.history) == scientific_history(second.history)
    assert first.final_counts == second.final_counts
    assert np.array_equal(first.population, second.population)
    assert np.array_equal(
        np.load(first.dominant_j_path), np.load(second.dominant_j_path)
    )
    metadata = json.loads((first.output_dir / "metadata.json").read_text())
    assert metadata["growth_rate_per_hour"] == 4.0
    assert metadata["growth_rate_per_step"] == 0.2
    assert metadata["documented_corrections"] == {
        "antibiotic_lower_boundary_inclusive": True
    }

    with pytest.raises(ValueError, match="checkpoint growth rate"):
        run_evolution(
            ancestor,
            topology,
            output_dir=tmp_path / "first",
            **{**common, "growth_rate_per_step": 0.1},
        )
