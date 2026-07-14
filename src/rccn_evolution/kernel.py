from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


DeviceLike = str | None


@dataclass(frozen=True)
class LagSimulation:
    lag_steps: np.ndarray
    device: str
    tw_steps: int
    equilibration_steps: int
    relaxation_steps: int
    field_strength: float


def create_spins(
    n_realizations: int,
    n_spins: int,
    *,
    p: float = 0.5,
) -> np.ndarray:
    """Reproduce the supplied code's global-NumPy spin sampling."""

    return np.random.choice(
        [-1, 1],
        size=(n_realizations, n_spins),
        p=[1 - p, p],
    ).astype(np.float32)


def field_strength(topology: np.ndarray) -> float:
    """Legacy field scaling; exactly 0.8 for the 2**14-spin topology."""

    return float(0.8 / np.sqrt(int(np.sum(topology)) / 2**14))


def feeding_indices(topology: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    topology = np.asarray(topology, dtype=np.int32)
    c_idx = np.zeros(len(topology), dtype=np.int64)
    c_idx[1:] = np.cumsum(topology[:-1])
    fc_idx = np.cumsum(topology).astype(np.int64) - 1
    return c_idx, fc_idx


def _resolve_device(device: DeviceLike):
    import torch

    if device is not None:
        resolved = torch.device(device)
    elif torch.cuda.is_available():
        resolved = torch.device("cuda")
    else:
        resolved = torch.device("cpu")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return resolved


def _as_tensor(array: np.ndarray, *, dtype, device):
    import torch

    try:
        return torch.as_tensor(array, dtype=dtype, device=device)
    except Exception:
        # Supports older/local Torch wheels with a broken NumPy bridge.
        return torch.tensor(np.asarray(array).tolist(), dtype=dtype, device=device)


def _loop_layout(topology: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    slices: list[tuple[int, int]] = []
    spin_to_loop = np.empty(int(np.sum(topology)), dtype=np.int64)
    start = 0
    for loop_i, loop_len in enumerate(topology):
        end = start + int(loop_len)
        slices.append((start, end))
        spin_to_loop[start:end] = loop_i
        start = end
    return slices, spin_to_loop


def _mean_loop_magnetization(
    spins,
    topology_t,
    loop_slices: list[tuple[int, int]],
    spin_to_loop_t,
    method: Literal["loop", "scatter"],
):
    import torch

    if method == "scatter":
        sums = torch.zeros(
            (len(spins), len(topology_t)),
            dtype=spins.dtype,
            device=spins.device,
        )
        sums.scatter_add_(1, spin_to_loop_t.expand(len(spins), -1), spins)
        return (sums / topology_t).mean(dim=1)

    loop_means = torch.stack(
        [spins[:, start:end].mean(dim=1) for start, end in loop_slices],
        dim=1,
    )
    return loop_means.mean(dim=1)


def run_lag_kernel(
    Js: np.ndarray,
    spins: np.ndarray,
    topology: np.ndarray,
    H: np.ndarray,
    c_idx: np.ndarray,
    fc_idx: np.ndarray,
    lag_start_time: int,
    *,
    device: DeviceLike = None,
    magnetization_method: Literal["auto", "loop", "scatter"] = "auto",
) -> np.ndarray:
    """Torch port of the supplied synchronous RCCN lag kernel.

    ``Js`` may be one shared matrix or one matrix per realization. Recovery is
    checked before the dynamics update when ``t > lag_start_time``, matching
    the legacy off-by-one convention exactly.
    """

    import torch

    topology_np = np.asarray(topology, dtype=np.int32)
    Js_np = np.asarray(Js, dtype=np.float32)
    spins_np = np.asarray(spins, dtype=np.float32)
    H_np = np.asarray(H, dtype=np.float32)
    c_idx_np = np.asarray(c_idx, dtype=np.int64)
    fc_idx_np = np.asarray(fc_idx, dtype=np.int64)

    if Js_np.ndim not in {2, 3}:
        raise ValueError("Js must be a shared 2D matrix or a batched 3D array")
    if Js_np.shape[-2:] != (len(topology_np), len(topology_np)):
        raise ValueError("J dimensions do not match topology")
    if spins_np.shape != (len(spins_np), int(np.sum(topology_np))):
        raise ValueError("initial spins do not match topology")
    if Js_np.ndim == 3 and len(Js_np) != len(spins_np):
        raise ValueError("batched Js and spins must have the same length")
    if H_np.shape != (len(H_np), len(topology_np)):
        raise ValueError("H must have shape (simulation_steps, n_loops)")

    torch_device = _resolve_device(device)
    Js_t = _as_tensor(Js_np, dtype=torch.float32, device=torch_device)
    spins_t = _as_tensor(spins_np.copy(), dtype=torch.float32, device=torch_device)
    topology_t = _as_tensor(topology_np, dtype=torch.long, device=torch_device)
    H_t = _as_tensor(H_np, dtype=torch.float32, device=torch_device)
    c_idx_t = _as_tensor(c_idx_np, dtype=torch.long, device=torch_device)
    fc_idx_t = _as_tensor(fc_idx_np, dtype=torch.long, device=torch_device)

    starts_np = np.zeros(len(topology_np), dtype=np.int64)
    starts_np[1:] = np.cumsum(topology_np[:-1])
    starts_t = _as_tensor(starts_np, dtype=torch.long, device=torch_device)
    loop_slices, spin_to_loop = _loop_layout(topology_np)
    spin_to_loop_t = _as_tensor(
        spin_to_loop[None, :], dtype=torch.long, device=torch_device
    )
    mag_method = (
        "scatter"
        if magnetization_method == "auto" and torch_device.type == "cuda"
        else "loop"
        if magnetization_method == "auto"
        else magnetization_method
    )
    n_realizations = len(spins_t)
    lag_steps = torch.full(
        (n_realizations,),
        len(H_np) - lag_start_time,
        dtype=torch.int32,
        device=torch_device,
    )
    active_original_idx = torch.arange(
        n_realizations, dtype=torch.long, device=torch_device
    )

    for t in range(len(H_np)):
        if t > lag_start_time and len(spins_t):
            mean_mag = _mean_loop_magnetization(
                spins_t,
                topology_t,
                loop_slices,
                spin_to_loop_t,
                mag_method,
            )
            recovered = mean_mag <= 0
            n_recovered = int(torch.count_nonzero(recovered).item())
            if n_recovered:
                lag_steps[active_original_idx[recovered]] = t - lag_start_time
                if n_recovered == len(spins_t):
                    break
                keep = ~recovered
                spins_t = spins_t[keep]
                active_original_idx = active_original_idx[keep]
                if Js_t.ndim == 3:
                    Js_t = Js_t[keep]

        connector = spins_t[:, c_idx_t]
        if Js_t.ndim == 3:
            coupling = torch.bmm(Js_t, connector[:, :, None]).squeeze(-1)
        else:
            coupling = connector @ Js_t.T
        spins_t[:, fc_idx_t] += coupling + H_t[t]
        spins_t[:, fc_idx_t] = torch.sign(spins_t[:, fc_idx_t])
        c_idx_t = fc_idx_t.clone()
        fc_idx_t = (fc_idx_t - starts_t - 1) % topology_t + starts_t

    return np.asarray(lag_steps.cpu().tolist(), dtype=np.int32)


def _field_schedule(
    topology: np.ndarray,
    tw_steps: int,
    equilibration_steps: int,
    relaxation_steps: int,
    h: float | None,
) -> tuple[np.ndarray, int, float]:
    actual_h = field_strength(topology) if h is None else float(h)
    lag_start = equilibration_steps + tw_steps
    H = np.zeros(
        (lag_start + relaxation_steps, len(topology)),
        dtype=np.float32,
    )
    H[equilibration_steps:lag_start, :] = actual_h
    return H, lag_start, actual_h


def simulate_population_lag_times(
    Js: np.ndarray,
    topology: np.ndarray,
    *,
    tw_steps: int,
    equilibration_steps: int = 2000,
    relaxation_steps: int = 4000,
    spins_p: float = 0.5,
    initial_spins: np.ndarray | None = None,
    h: float | None = None,
    device: DeviceLike = None,
) -> LagSimulation:
    Js_np = np.asarray(Js, dtype=np.float32)
    n_realizations = Js_np.shape[0]
    topology_np = np.asarray(topology, dtype=np.int32)
    spins = (
        create_spins(n_realizations, int(topology_np.sum()), p=spins_p)
        if initial_spins is None
        else np.asarray(initial_spins, dtype=np.float32)
    )
    H, lag_start, actual_h = _field_schedule(
        topology_np, tw_steps, equilibration_steps, relaxation_steps, h
    )
    c_idx, fc_idx = feeding_indices(topology_np)
    lag_steps = run_lag_kernel(
        Js_np,
        spins,
        topology_np,
        H,
        c_idx,
        fc_idx,
        lag_start,
        device=device,
    )
    return LagSimulation(
        lag_steps=lag_steps,
        device=str(_resolve_device(device)),
        tw_steps=tw_steps,
        equilibration_steps=equilibration_steps,
        relaxation_steps=relaxation_steps,
        field_strength=actual_h,
    )


def simulate_lag_times(
    J: np.ndarray,
    topology: np.ndarray,
    n_realizations: int,
    *,
    tw_steps: int,
    equilibration_steps: int = 2000,
    relaxation_steps: int = 4000,
    spins_p: float = 0.5,
    initial_spins: np.ndarray | None = None,
    h: float | None = None,
    device: DeviceLike = None,
) -> LagSimulation:
    topology_np = np.asarray(topology, dtype=np.int32)
    spins = (
        create_spins(n_realizations, int(topology_np.sum()), p=spins_p)
        if initial_spins is None
        else np.asarray(initial_spins, dtype=np.float32)
    )
    if len(spins) != n_realizations:
        raise ValueError("initial_spins length does not match n_realizations")
    H, lag_start, actual_h = _field_schedule(
        topology_np, tw_steps, equilibration_steps, relaxation_steps, h
    )
    c_idx, fc_idx = feeding_indices(topology_np)
    lag_steps = run_lag_kernel(
        np.asarray(J, dtype=np.float32),
        spins,
        topology_np,
        H,
        c_idx,
        fc_idx,
        lag_start,
        device=device,
    )
    return LagSimulation(
        lag_steps=lag_steps,
        device=str(_resolve_device(device)),
        tw_steps=tw_steps,
        equilibration_steps=equilibration_steps,
        relaxation_steps=relaxation_steps,
        field_strength=actual_h,
    )
