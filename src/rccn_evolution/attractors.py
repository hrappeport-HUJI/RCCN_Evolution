from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math

import numpy as np

from .rccn import (
    _feeding_indices,
    _has_torch_accelerator,
    _loop_magnetization,
    _loop_magnetization_torch,
    _rewind_feeders,
    _torch_device,
    _torch_tensor,
    create_spins,
)


@dataclass(frozen=True)
class NoStressTrajectoryConfig:
    """Parameters for no-stress RCCN trajectory recording."""

    n_realizations: int = 64
    n_steps: int = 10_000
    sample_every: int = 10
    spins_p: float = 0.5
    backend: str = "auto"
    device: str | None = None


@dataclass
class NoStressTrajectory:
    """Sampled no-stress trajectory in loop-magnetization observables."""

    sample_steps: np.ndarray
    loop_magnetization: np.ndarray
    total_magnetization: np.ndarray
    activation_sign: np.ndarray
    final_spins: np.ndarray


def _validate_trajectory_inputs(
    J: np.ndarray,
    topology: np.ndarray,
    config: NoStressTrajectoryConfig,
    initial_spins: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    topology_np = np.asarray(topology, dtype=np.int32)
    J_np = np.asarray(J, dtype=np.float32)
    if config.n_realizations < 0:
        raise ValueError("n_realizations must be non-negative")
    if config.n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if config.sample_every <= 0:
        raise ValueError("sample_every must be positive")
    if config.backend not in {"auto", "numpy", "torch"}:
        raise ValueError("backend must be one of: 'auto', 'numpy', 'torch'")
    if J_np.shape != (len(topology_np), len(topology_np)):
        raise ValueError("J must have shape (n_loops, n_loops)")
    if initial_spins is not None:
        spins = np.asarray(initial_spins)
        if spins.shape != (config.n_realizations, int(np.sum(topology_np))):
            raise ValueError("initial_spins must have shape (n_realizations, n_spins)")
    return J_np, topology_np


def _sample_steps(n_steps: int, sample_every: int) -> np.ndarray:
    steps = list(range(0, n_steps + 1, sample_every))
    if steps[-1] != n_steps:
        steps.append(n_steps)
    return np.asarray(steps, dtype=np.int32)


def _record_numpy(
    spins: np.ndarray,
    topology: np.ndarray,
    sample_i: int,
    loop_mags: np.ndarray,
    total_mags: np.ndarray,
    signs: np.ndarray,
) -> None:
    mags = _loop_magnetization(spins, topology)
    loop_mags[sample_i] = mags
    weights = topology.astype(np.float32)
    total_mags[sample_i] = mags @ (weights / weights.sum())
    signs[sample_i] = np.sign(mags).astype(np.int8)


def _torch_to_numpy(tensor, dtype) -> np.ndarray:
    try:
        return tensor.detach().cpu().numpy().astype(dtype, copy=False)
    except Exception:
        return np.asarray(tensor.detach().cpu().tolist(), dtype=dtype)


def simulate_no_stress_trajectory(
    J: np.ndarray,
    topology: np.ndarray,
    config: NoStressTrajectoryConfig | None = None,
    rng: np.random.Generator | None = None,
    initial_spins: np.ndarray | None = None,
) -> NoStressTrajectory:
    """Run no-stress RCCN dynamics and record sampled loop observables.

    The update intentionally mirrors the original additive RCCN rule:
    feeder spins receive ``old feeder + coupling`` and are then passed through
    ``sign``. No external field is applied.
    """

    config = NoStressTrajectoryConfig() if config is None else config
    J_np, topology_np = _validate_trajectory_inputs(J, topology, config, initial_spins)
    if config.backend == "torch" or (
        config.backend == "auto" and (config.device is not None or _has_torch_accelerator())
    ):
        return _simulate_no_stress_trajectory_torch(
            J_np, topology_np, config, rng=rng, initial_spins=initial_spins
        )
    return _simulate_no_stress_trajectory_numpy(
        J_np, topology_np, config, rng=rng, initial_spins=initial_spins
    )


def _simulate_no_stress_trajectory_numpy(
    J: np.ndarray,
    topology: np.ndarray,
    config: NoStressTrajectoryConfig,
    rng: np.random.Generator | None = None,
    initial_spins: np.ndarray | None = None,
) -> NoStressTrajectory:
    rng = np.random.default_rng() if rng is None else rng
    n_spins = int(np.sum(topology))
    spins = (
        np.asarray(initial_spins, dtype=np.float32).copy()
        if initial_spins is not None
        else create_spins(config.n_realizations, n_spins, rng=rng, p=config.spins_p)
    )
    sample_steps = _sample_steps(config.n_steps, config.sample_every)
    loop_mags = np.empty(
        (len(sample_steps), config.n_realizations, len(topology)), dtype=np.float32
    )
    total_mags = np.empty((len(sample_steps), config.n_realizations), dtype=np.float32)
    signs = np.empty(
        (len(sample_steps), config.n_realizations, len(topology)), dtype=np.int8
    )

    c_idx, fc_idx = _feeding_indices(topology)
    sample_i = 0
    _record_numpy(spins, topology, sample_i, loop_mags, total_mags, signs)
    sample_i += 1
    sample_set = set(int(x) for x in sample_steps[1:])

    for t in range(1, config.n_steps + 1):
        connector = spins[:, c_idx]
        coupling = connector @ J.T
        spins[:, fc_idx] += coupling
        spins[:, fc_idx] = np.sign(spins[:, fc_idx])
        c_idx = fc_idx.copy()
        _rewind_feeders(fc_idx, topology)
        if t in sample_set:
            _record_numpy(spins, topology, sample_i, loop_mags, total_mags, signs)
            sample_i += 1

    return NoStressTrajectory(
        sample_steps=sample_steps,
        loop_magnetization=loop_mags,
        total_magnetization=total_mags,
        activation_sign=signs,
        final_spins=spins,
    )


def _simulate_no_stress_trajectory_torch(
    J: np.ndarray,
    topology: np.ndarray,
    config: NoStressTrajectoryConfig,
    rng: np.random.Generator | None = None,
    initial_spins: np.ndarray | None = None,
) -> NoStressTrajectory:
    import torch

    rng = np.random.default_rng() if rng is None else rng
    n_spins = int(np.sum(topology))
    spins_np = (
        np.asarray(initial_spins, dtype=np.float32).copy()
        if initial_spins is not None
        else create_spins(config.n_realizations, n_spins, rng=rng, p=config.spins_p)
    )
    device = _torch_device(config.device)
    J_t = _torch_tensor(J, dtype=torch.float32, device=device)
    topology_t = _torch_tensor(topology, dtype=torch.long, device=device)
    spins = _torch_tensor(spins_np, dtype=torch.float32, device=device)
    c_idx_np, fc_idx_np = _feeding_indices(topology)
    c_idx = _torch_tensor(c_idx_np, dtype=torch.long, device=device)
    fc_idx = _torch_tensor(fc_idx_np, dtype=torch.long, device=device)
    starts_np = np.zeros(len(topology), dtype=np.int64)
    starts_np[1:] = np.cumsum(topology[:-1])
    starts = _torch_tensor(starts_np, dtype=torch.long, device=device)
    loop_slices = []
    start = 0
    for loop_len in topology:
        end = start + int(loop_len)
        loop_slices.append((start, end))
        start = end

    sample_steps = _sample_steps(config.n_steps, config.sample_every)
    loop_mags = np.empty(
        (len(sample_steps), config.n_realizations, len(topology)), dtype=np.float32
    )
    total_mags = np.empty((len(sample_steps), config.n_realizations), dtype=np.float32)
    signs = np.empty(
        (len(sample_steps), config.n_realizations, len(topology)), dtype=np.int8
    )

    def record(sample_i: int) -> None:
        mags = _loop_magnetization_torch(spins, loop_slices)
        loop_mags[sample_i] = _torch_to_numpy(mags, np.float32)
        weights = topology.astype(np.float32)
        total_mags[sample_i] = loop_mags[sample_i] @ (weights / weights.sum())
        signs[sample_i] = np.sign(loop_mags[sample_i]).astype(np.int8)

    sample_i = 0
    record(sample_i)
    sample_i += 1
    sample_set = set(int(x) for x in sample_steps[1:])
    for t in range(1, config.n_steps + 1):
        connector = spins[:, c_idx]
        spins[:, fc_idx] += connector @ J_t.T
        spins[:, fc_idx] = torch.sign(spins[:, fc_idx])
        c_idx = fc_idx.clone()
        fc_idx = (fc_idx - starts - 1) % topology_t + starts
        if t in sample_set:
            record(sample_i)
            sample_i += 1

    return NoStressTrajectory(
        sample_steps=sample_steps,
        loop_magnetization=loop_mags,
        total_magnetization=total_mags,
        activation_sign=signs,
        final_spins=_torch_to_numpy(spins, np.float32),
    )


def weighted_loop_total(loop_magnetization: np.ndarray, topology: np.ndarray) -> np.ndarray:
    """Return total spin magnetization from loop magnetizations and loop sizes."""

    weights = np.asarray(topology, dtype=np.float32)
    return np.tensordot(loop_magnetization, weights / weights.sum(), axes=([-1], [0]))


def make_observable_spaces(
    loop_magnetization: np.ndarray,
    activation_sign: np.ndarray,
    total_magnetization: np.ndarray,
    topology: np.ndarray,
    *,
    pca_components: int = 3,
) -> dict[str, np.ndarray]:
    """Create full, coarse, activation, PCA, and total-magnetization spaces."""

    topology_np = np.asarray(topology)
    spaces: dict[str, np.ndarray] = {"loop_all": loop_magnetization}
    for threshold in (10, 50, 100, 500):
        mask = topology_np >= threshold
        if np.any(mask):
            spaces[f"loop_ge_{threshold}"] = loop_magnetization[..., mask]

    bins = [
        ("size_1", topology_np == 1),
        ("size_2_4", (topology_np >= 2) & (topology_np <= 4)),
        ("size_5_15", (topology_np >= 5) & (topology_np <= 15)),
        ("size_16_49", (topology_np >= 16) & (topology_np <= 49)),
        ("size_50_199", (topology_np >= 50) & (topology_np <= 199)),
        ("size_200_plus", topology_np >= 200),
    ]
    binned = []
    for _, mask in bins:
        if np.any(mask):
            weights = topology_np[mask].astype(np.float32)
            binned.append(
                np.tensordot(loop_magnetization[..., mask], weights / weights.sum(), axes=([-1], [0]))
            )
    if binned:
        spaces["loop_size_bins"] = np.stack(binned, axis=-1).astype(np.float32)

    for threshold in (50, 100):
        mask = topology_np >= threshold
        if np.any(mask):
            spaces[f"activation_ge_{threshold}"] = activation_sign[..., mask].astype(np.float32)

    flat = loop_magnetization.reshape(-1, loop_magnetization.shape[-1])
    flat_centered = flat - flat.mean(axis=0, keepdims=True)
    n_components = min(pca_components, flat_centered.shape[0], flat_centered.shape[1])
    if n_components > 0:
        _, _, vh = np.linalg.svd(flat_centered, full_matrices=False)
        projected = flat_centered @ vh[:n_components].T
        spaces["loop_pca"] = projected.reshape(*loop_magnetization.shape[:2], n_components).astype(np.float32)

    spaces["total_magnetization"] = total_magnetization[..., None]
    return spaces


def mean_pairwise_distance(points: np.ndarray) -> float:
    """Mean Euclidean distance between rows, without materializing a full tensor."""

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(len(pts) - 1):
        d = pts[i + 1 :] - pts[i]
        total += float(np.linalg.norm(d, axis=1).sum())
        count += len(pts) - i - 1
    return total / max(count, 1)


def best_cycle_score(tail_mean: np.ndarray, max_period: int = 64) -> tuple[int, float]:
    """Return the period with the smallest normalized recurrence distance."""

    if len(tail_mean) < 4:
        return 0, math.nan
    max_p = min(max_period, max(1, len(tail_mean) // 2))
    scale = float(np.std(tail_mean) + 1e-8)
    best_period = 1
    best_score = math.inf
    for period in range(1, max_p + 1):
        diff = tail_mean[period:] - tail_mean[:-period]
        score = float(np.mean(np.linalg.norm(diff, axis=-1)) / scale)
        if score < best_score:
            best_score = score
            best_period = period
    return best_period, best_score


def fit_exponential_timescale(
    sample_steps: np.ndarray,
    dispersion: np.ndarray,
) -> tuple[float, float]:
    """Fit an exponential decay half-life to positive dispersion values."""

    x = np.asarray(sample_steps, dtype=np.float64)
    y = np.asarray(dispersion, dtype=np.float64)
    mask = np.isfinite(y) & (y > 0)
    if np.count_nonzero(mask) < 3:
        return math.nan, math.nan
    x = x[mask]
    log_y = np.log(y[mask])
    slope, intercept = np.polyfit(x - x[0], log_y, 1)
    if slope >= 0:
        return math.inf, float(slope)
    return float(np.log(2) / -slope), float(slope)


def convergence_metrics(
    space_name: str,
    trajectory: np.ndarray,
    sample_steps: np.ndarray,
    *,
    tail_fraction: float = 0.2,
) -> dict[str, float | int | str]:
    """Summarize convergence and recurrence for one observable space."""

    x = np.asarray(trajectory, dtype=np.float32)
    n_tail = max(3, int(math.ceil(len(x) * tail_fraction)))
    tail = x[-n_tail:]
    initial_dispersion = mean_pairwise_distance(x[0])
    tail_dispersion = float(np.mean([mean_pairwise_distance(frame) for frame in tail]))
    dispersion_shrinkage = tail_dispersion / (initial_dispersion + 1e-8)
    tail_speed = float(np.mean(np.linalg.norm(np.diff(tail, axis=0), axis=-1)))
    norm_scale = float(np.mean(np.linalg.norm(tail.reshape(-1, tail.shape[-1]), axis=1)) + 1e-8)
    normalized_tail_speed = tail_speed / norm_scale
    tail_mean = tail.mean(axis=1)
    best_period, cycle_score = best_cycle_score(tail_mean)
    dispersion_curve = np.asarray(
        [mean_pairwise_distance(frame) for frame in x], dtype=np.float32
    )
    half_life, slope = fit_exponential_timescale(sample_steps, dispersion_curve)
    fixed_point_score = float(
        np.linalg.norm(tail[-1] - tail[0], axis=-1).mean() / norm_scale
    )
    basin_fraction = float(np.mean(np.linalg.norm(tail[-1] - tail.mean(axis=(0, 1)), axis=-1) < 0.1 * norm_scale))
    attractor_call = (
        "fixed"
        if fixed_point_score < 0.02 and dispersion_shrinkage < 0.2
        else "cycle"
        if cycle_score < 0.05 and dispersion_shrinkage < 0.35
        else "weak"
        if dispersion_shrinkage < 0.75
        else "none"
    )
    return {
        "space": space_name,
        "n_dimensions": int(x.shape[-1]),
        "initial_dispersion": float(initial_dispersion),
        "tail_dispersion": float(tail_dispersion),
        "dispersion_shrinkage": float(dispersion_shrinkage),
        "tail_speed": float(tail_speed),
        "normalized_tail_speed": float(normalized_tail_speed),
        "fixed_point_score": fixed_point_score,
        "best_cycle_period_samples": int(best_period),
        "cycle_score": float(cycle_score),
        "half_life_steps": float(half_life),
        "dispersion_slope": float(slope),
        "basin_fraction": basin_fraction,
        "attractor_call": attractor_call,
    }


def convergence_curve(trajectory: np.ndarray) -> np.ndarray:
    """Mean pairwise dispersion at each sampled time."""

    return np.asarray([mean_pairwise_distance(frame) for frame in trajectory], dtype=np.float32)


def choose_stability_space(metrics: list[dict[str, float | int | str]]) -> str:
    """Choose the highest-dimensional nontrivial attracting space, else total."""

    priority = [
        "loop_all",
        "loop_ge_10",
        "loop_ge_50",
        "loop_ge_100",
        "loop_ge_500",
        "loop_size_bins",
        "activation_ge_50",
        "activation_ge_100",
        "loop_pca",
    ]
    by_space = {str(row["space"]): str(row["attractor_call"]) for row in metrics}
    for name in priority:
        if by_space.get(name) in {"fixed", "cycle", "weak"}:
            return name
    return "total_magnetization"


def flip_spins(
    spins: np.ndarray,
    topology: np.ndarray,
    rng: np.random.Generator,
    *,
    fraction: float,
    mode: str,
    large_threshold: int = 50,
) -> np.ndarray:
    """Return spin states with controlled global or large-loop perturbations."""

    out = np.asarray(spins, dtype=np.float32).copy()
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    if fraction == 0:
        return out
    if mode == "global":
        eligible = np.arange(out.shape[1])
    elif mode == "large_loops":
        starts = np.zeros(len(topology), dtype=np.int32)
        starts[1:] = np.cumsum(topology[:-1])
        idx = [
            np.arange(start, start + int(loop_len))
            for start, loop_len in zip(starts, topology)
            if loop_len >= large_threshold
        ]
        eligible = np.concatenate(idx) if idx else np.arange(out.shape[1])
    else:
        raise ValueError("mode must be 'global' or 'large_loops'")
    n_flip = max(1, int(round(fraction * len(eligible))))
    for row in out:
        chosen = rng.choice(eligible, size=n_flip, replace=False)
        row[chosen] *= -1
    return out


def ridge_linear_stability(
    x0: np.ndarray,
    x1: np.ndarray,
    *,
    ridge: float = 1e-3,
) -> dict[str, float]:
    """Fit ``x1 ~= x0 @ A.T`` and return spectral stability summaries."""

    X = np.asarray(x0, dtype=np.float64)
    Y = np.asarray(x1, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape != Y.shape:
        raise ValueError("x0 and x1 must be two-dimensional arrays with equal shape")
    if X.shape[0] < 2:
        return {
            "spectral_radius": math.nan,
            "largest_singular_value": math.nan,
            "mean_contraction": math.nan,
        }
    XtX = X.T @ X
    A_t = np.linalg.solve(XtX + ridge * np.eye(X.shape[1]), X.T @ Y)
    A = A_t.T
    eigvals = np.linalg.eigvals(A)
    singular_values = np.linalg.svd(A, compute_uv=False)
    norm0 = np.linalg.norm(X, axis=1)
    norm1 = np.linalg.norm(Y, axis=1)
    return {
        "spectral_radius": float(np.max(np.abs(eigvals))),
        "largest_singular_value": float(np.max(singular_values)),
        "mean_contraction": float(np.mean(norm1 / (norm0 + 1e-8))),
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
