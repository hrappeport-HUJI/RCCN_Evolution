import numpy as np

from rccn_evolution.kernel import feeding_indices, run_lag_kernel


def fixed_problem():
    topology = np.asarray([3, 4, 2, 5, 3], dtype=np.int32)
    n_realizations = 12
    rng = np.random.default_rng(12345)
    sigma = 1.5 / np.sqrt(len(topology))
    base_js = []
    for _ in range(3):
        J = rng.normal(0, sigma, size=(len(topology), len(topology))).astype(
            np.float32
        )
        np.fill_diagonal(J, 0)
        base_js.append(J)
    Js = np.stack(base_js)[np.arange(n_realizations) % 3]

    np.random.seed(2468)
    spins = np.random.choice(
        [-1, 1],
        size=(n_realizations, int(topology.sum())),
        p=[0.5, 0.5],
    ).astype(np.float32)
    equilibration, tw, relaxation = 11, 7, 18
    lag_start = equilibration + tw
    H = np.zeros((lag_start + relaxation, len(topology)), dtype=np.float32)
    H[equilibration:lag_start, :] = 0.8 / np.sqrt(
        int(topology.sum()) / 2**14
    )
    c_idx, fc_idx = feeding_indices(topology)
    return topology, Js, spins, H, c_idx, fc_idx, lag_start


def test_kernel_matches_golden_output_from_original_rccn_sim():
    topology, Js, spins, H, c_idx, fc_idx, lag_start = fixed_problem()
    expected = np.asarray([7, 18, 18, 7, 18, 18, 7, 18, 18, 7, 18, 18])

    actual = run_lag_kernel(
        Js,
        spins,
        topology,
        H,
        c_idx,
        fc_idx,
        lag_start,
        device="cpu",
        magnetization_method="loop",
    )

    assert np.array_equal(actual, expected)

def test_scatter_magnetization_matches_original_golden_output():
    topology, Js, spins, H, c_idx, fc_idx, lag_start = fixed_problem()
    expected = np.asarray([7, 18, 18, 7, 18, 18, 7, 18, 18, 7, 18, 18])

    actual = run_lag_kernel(
        Js,
        spins,
        topology,
        H,
        c_idx,
        fc_idx,
        lag_start,
        device="cpu",
        magnetization_method="scatter",
    )

    assert np.array_equal(actual, expected)
