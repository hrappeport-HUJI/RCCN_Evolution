from __future__ import annotations

import numpy as np

from rccn_evolution import create_connection_matrix, gen_topology
from rccn_evolution.attractors import (
    NoStressTrajectoryConfig,
    convergence_metrics,
    make_observable_spaces,
    ridge_linear_stability,
    simulate_no_stress_trajectory,
    weighted_loop_total,
)
from rccn_evolution.rccn import _feeding_indices, _loop_magnetization


def test_no_stress_one_step_matches_manual_additive_update():
    topology = np.asarray([2, 3, 2], dtype=np.int32)
    J = np.asarray(
        [
            [0.0, 0.4, -0.2],
            [0.1, 0.0, 0.3],
            [-0.5, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    initial_spins = np.asarray(
        [
            [1, -1, 1, 1, -1, -1, 1],
            [-1, -1, 1, -1, 1, 1, 1],
        ],
        dtype=np.float32,
    )
    c_idx, fc_idx = _feeding_indices(topology)
    expected_spins = initial_spins.copy()
    expected_spins[:, fc_idx] += expected_spins[:, c_idx] @ J.T
    expected_spins[:, fc_idx] = np.sign(expected_spins[:, fc_idx])
    expected_mags = _loop_magnetization(expected_spins, topology)

    result = simulate_no_stress_trajectory(
        J,
        topology,
        config=NoStressTrajectoryConfig(
            n_realizations=2,
            n_steps=1,
            sample_every=1,
            backend="numpy",
        ),
        initial_spins=initial_spins,
    )

    assert np.array_equal(result.final_spins, expected_spins)
    assert np.allclose(result.loop_magnetization[-1], expected_mags)


def test_loop_magnetization_bounds_and_weighted_total():
    rng = np.random.default_rng(4)
    topology = gen_topology(60, L_max=15, rng=rng)
    J = create_connection_matrix(topology, rng=rng)
    result = simulate_no_stress_trajectory(
        J,
        topology,
        config=NoStressTrajectoryConfig(
            n_realizations=5,
            n_steps=12,
            sample_every=3,
            backend="numpy",
        ),
        rng=rng,
    )

    assert np.all(result.loop_magnetization >= -1)
    assert np.all(result.loop_magnetization <= 1)
    assert np.allclose(
        weighted_loop_total(result.loop_magnetization, topology),
        result.total_magnetization,
    )


def test_no_stress_trajectory_is_seed_reproducible():
    topology = np.asarray([2, 3, 4], dtype=np.int32)
    rng = np.random.default_rng(5)
    J = create_connection_matrix(topology, rng=rng)
    config = NoStressTrajectoryConfig(
        n_realizations=4,
        n_steps=8,
        sample_every=2,
        backend="numpy",
    )

    a = simulate_no_stress_trajectory(J, topology, config=config, rng=np.random.default_rng(123))
    b = simulate_no_stress_trajectory(J, topology, config=config, rng=np.random.default_rng(123))

    assert np.array_equal(a.loop_magnetization, b.loop_magnetization)
    assert np.array_equal(a.total_magnetization, b.total_magnetization)
    assert np.array_equal(a.final_spins, b.final_spins)


def test_observable_spaces_and_metrics_smoke():
    rng = np.random.default_rng(6)
    topology = gen_topology(80, L_max=25, rng=rng)
    J = create_connection_matrix(topology, rng=rng)
    result = simulate_no_stress_trajectory(
        J,
        topology,
        config=NoStressTrajectoryConfig(
            n_realizations=6,
            n_steps=10,
            sample_every=2,
            backend="numpy",
        ),
        rng=rng,
    )
    spaces = make_observable_spaces(
        result.loop_magnetization,
        result.activation_sign,
        result.total_magnetization,
        topology,
        pca_components=2,
    )

    assert "loop_all" in spaces
    assert "loop_size_bins" in spaces
    assert "loop_pca" in spaces
    assert "total_magnetization" in spaces
    row = convergence_metrics("loop_all", spaces["loop_all"], result.sample_steps)
    assert row["space"] == "loop_all"
    assert row["n_dimensions"] == len(topology)
    assert row["attractor_call"] in {"fixed", "cycle", "weak", "none"}


def test_ridge_linear_stability_recovers_synthetic_contraction():
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=(80, 3))
    x1 = 0.5 * x0

    metrics = ridge_linear_stability(x0, x1, ridge=1e-8)

    assert np.isclose(metrics["spectral_radius"], 0.5, atol=1e-6)
    assert np.isclose(metrics["largest_singular_value"], 0.5, atol=1e-6)
    assert np.isclose(metrics["mean_contraction"], 0.5, atol=1e-6)
