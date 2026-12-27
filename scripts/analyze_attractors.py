from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "rccn_matplotlib_cache"),
)
os.environ.setdefault(
    "XDG_CACHE_HOME",
    str(Path(os.environ.get("TMPDIR", "/tmp")) / "rccn_cache"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rccn_evolution.attractors import (
    NoStressTrajectoryConfig,
    choose_stability_space,
    convergence_curve,
    convergence_metrics,
    flip_spins,
    make_observable_spaces,
    ridge_linear_stability,
    save_csv,
    save_json,
    simulate_no_stress_trajectory,
)


@dataclass(frozen=True)
class NetworkSpec:
    name: str
    kind: str
    path: Path


def parse_network(text: str) -> NetworkSpec:
    if "=" not in text:
        raise argparse.ArgumentTypeError("network must be formatted NAME=PATH")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("network name cannot be empty")
    kind = "ancestor" if name == "ancestor" else "evolved"
    return NetworkSpec(name=name, kind=kind, path=Path(path))


def default_networks(root: Path) -> list[NetworkSpec]:
    return [
        NetworkSpec(
            "ancestor",
            "ancestor",
            root / "outputs/ancestor_aging_additive_update/J_matrices/ancestor_J_00.npy",
        ),
        NetworkSpec(
            "rep0",
            "evolved",
            root / "outputs/evolution_j0_missing_rep0_batched_l40s_30940696/replicate_0/dominant_J.npy",
        ),
        NetworkSpec(
            "rep1",
            "evolved",
            root / "outputs/evolution_j0_5x200_Ta0_T2_200_30925436/replicate_1/dominant_J.npy",
        ),
        NetworkSpec(
            "rep2",
            "evolved",
            root / "outputs/evolution_j0_5x200_Ta0_T2_200_30925436/replicate_2/dominant_J.npy",
        ),
        NetworkSpec(
            "rep3",
            "evolved",
            root / "outputs/evolution_j0_5x200_Ta0_T2_200_30925436/replicate_3/dominant_J.npy",
        ),
    ]


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *(str(p) for p in parts)]).encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "arrays": out_dir / "arrays",
        "figures": out_dir / "figures",
        "curves": out_dir / "arrays/convergence_curves",
        "perturb": out_dir / "arrays/perturbations",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def plot_loop_heatmap(name: str, loop_mags: np.ndarray, topology: np.ndarray, out_dir: Path) -> None:
    order = np.argsort(topology)
    mean_mags = loop_mags.mean(axis=1)[:, order]
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    im = ax.imshow(
        mean_mags.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )
    ax.set_title(f"{name}: no-stress loop magnetization, sorted by loop size")
    ax.set_xlabel("sample index")
    ax.set_ylabel("loops sorted small to large")
    fig.colorbar(im, ax=ax, label="mean loop magnetization")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_loop_magnetization_heatmap.png", dpi=220)
    plt.close(fig)


def plot_total(name: str, sample_steps: np.ndarray, total_mags: np.ndarray, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    q = np.percentile(total_mags, [10, 50, 90], axis=1)
    ax.fill_between(sample_steps, q[0], q[2], alpha=0.25, label="10-90%")
    ax.plot(sample_steps, q[1], lw=2, label="median")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"{name}: total magnetization")
    ax.set_xlabel("no-stress step")
    ax.set_ylabel("total spin magnetization")
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_total_magnetization.png", dpi=220)
    plt.close(fig)


def plot_large_loops(
    name: str,
    sample_steps: np.ndarray,
    loop_mags: np.ndarray,
    topology: np.ndarray,
    out_dir: Path,
    n_loops: int = 12,
) -> None:
    large_idx = np.argsort(topology)[-min(n_loops, len(topology)) :]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    mean_mags = loop_mags.mean(axis=1)
    for idx in large_idx:
        ax.plot(sample_steps, mean_mags[:, idx], lw=1.25, label=f"L={int(topology[idx])}")
    ax.set_title(f"{name}: largest-loop magnetizations")
    ax.set_xlabel("no-stress step")
    ax.set_ylabel("mean loop magnetization")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_large_loop_trajectories.png", dpi=220)
    plt.close(fig)


def plot_pca(name: str, spaces: dict[str, np.ndarray], sample_steps: np.ndarray, out_dir: Path) -> None:
    pca = spaces.get("loop_pca")
    if pca is None or pca.shape[-1] < 2:
        return
    mean_pca = pca.mean(axis=1)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    sc = ax.scatter(mean_pca[:, 0], mean_pca[:, 1], c=sample_steps, s=12, cmap="viridis")
    ax.plot(mean_pca[:, 0], mean_pca[:, 1], lw=0.8, alpha=0.55)
    ax.set_title(f"{name}: loop-magnetization PCA trajectory")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, label="step")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_pca_phase_space.png", dpi=220)
    plt.close(fig)


def plot_convergence(
    network_name: str,
    curves: dict[str, np.ndarray],
    sample_steps: np.ndarray,
    out_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for space, curve in curves.items():
        ax.plot(sample_steps, curve, lw=1.5, label=space)
    ax.set_title(f"{network_name}: basin dispersion by observable space")
    ax.set_xlabel("no-stress step")
    ax.set_ylabel("mean pairwise distance")
    ax.set_yscale("log")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / f"{network_name}_convergence_curves.png", dpi=220)
    plt.close(fig)


def plot_stability_decay(
    rows: list[dict],
    out_dir: Path,
) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for row in rows:
        path = Path(row["decay_path"])
        if not path.exists():
            continue
        decay = np.load(path)
        label = f"{row['network']} {row['space']} {row['perturbation_mode']} {row['flip_fraction']}"
        ax.plot(decay[:, 0], decay[:, 1], lw=1.4, label=label)
    ax.set_title("Perturbation recovery")
    ax.set_xlabel("continuation step")
    ax.set_ylabel("mean perturbation norm")
    ax.set_yscale("log")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "perturbation_decay.png", dpi=220)
    plt.close(fig)


def run_stability(
    *,
    network: NetworkSpec,
    J: np.ndarray,
    topology: np.ndarray,
    baseline_spins: np.ndarray,
    space_name: str,
    args,
    dirs: dict[str, Path],
) -> list[dict]:
    rows = []
    base_config = NoStressTrajectoryConfig(
        n_realizations=len(baseline_spins),
        n_steps=args.perturb_steps,
        sample_every=args.perturb_sample_every,
        spins_p=args.spins_p,
        backend=args.backend,
        device=args.device,
    )
    base_cont = simulate_no_stress_trajectory(
        J,
        topology,
        config=base_config,
        rng=np.random.default_rng(stable_seed(args.seed, network.name, "stability_base")),
        initial_spins=baseline_spins,
    )
    base_spaces = make_observable_spaces(
        base_cont.loop_magnetization,
        base_cont.activation_sign,
        base_cont.total_magnetization,
        topology,
        pca_components=args.pca_components,
    )
    if space_name not in base_spaces:
        space_name = "total_magnetization"
    lag_i = min(args.stability_lag_samples, len(base_cont.sample_steps) - 1)

    for mode in ("global", "large_loops"):
        for fraction in parse_floats(args.perturb_fractions):
            rng = np.random.default_rng(stable_seed(args.seed, network.name, mode, fraction))
            perturbed = flip_spins(
                baseline_spins,
                topology,
                rng,
                fraction=fraction,
                mode=mode,
                large_threshold=args.large_loop_threshold,
            )
            pert_cont = simulate_no_stress_trajectory(
                J,
                topology,
                config=base_config,
                rng=np.random.default_rng(stable_seed(args.seed, network.name, "pert", mode, fraction)),
                initial_spins=perturbed,
            )
            pert_spaces = make_observable_spaces(
                pert_cont.loop_magnetization,
                pert_cont.activation_sign,
                pert_cont.total_magnetization,
                topology,
                pca_components=args.pca_components,
            )
            base_x = base_spaces[space_name]
            pert_x = pert_spaces[space_name]
            delta = pert_x - base_x
            x0 = delta[:-lag_i].reshape(-1, delta.shape[-1])
            x1 = delta[lag_i:].reshape(-1, delta.shape[-1])
            stability = ridge_linear_stability(x0, x1, ridge=args.stability_ridge)
            decay = np.stack(
                [
                    pert_cont.sample_steps,
                    np.linalg.norm(delta.reshape(len(delta), -1), axis=1) / max(1, delta.shape[1]),
                ],
                axis=1,
            )
            decay_path = dirs["perturb"] / f"{network.name}_{space_name}_{mode}_{fraction:g}_decay.npy"
            np.save(decay_path, decay.astype(np.float32))
            np.savez_compressed(
                dirs["perturb"] / f"{network.name}_{space_name}_{mode}_{fraction:g}.npz",
                sample_steps=pert_cont.sample_steps,
                baseline=base_x,
                perturbed=pert_x,
                delta=delta,
            )
            rows.append(
                {
                    "network": network.name,
                    "space": space_name,
                    "perturbation_mode": mode,
                    "flip_fraction": fraction,
                    "lag_steps": int(pert_cont.sample_steps[lag_i]),
                    "spectral_radius": stability["spectral_radius"],
                    "largest_singular_value": stability["largest_singular_value"],
                    "mean_contraction": stability["mean_contraction"],
                    "initial_delta_norm": float(decay[0, 1]),
                    "tail_delta_norm": float(np.mean(decay[-max(3, len(decay) // 5) :, 1])),
                    "decay_path": str(decay_path),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", type=Path, default=Path("data/topology_1.npy"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--network", action="append", type=parse_network)
    parser.add_argument("--n-realizations", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=10_000)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--spins-p", type=float, default=0.5)
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--pca-components", type=int, default=3)
    parser.add_argument("--perturb-steps", type=int, default=2_000)
    parser.add_argument("--perturb-sample-every", type=int, default=10)
    parser.add_argument("--perturb-fractions", default="0.01,0.05")
    parser.add_argument("--stability-lag-samples", type=int, default=10)
    parser.add_argument("--stability-ridge", type=float, default=1e-3)
    parser.add_argument("--large-loop-threshold", type=int, default=50)
    parser.add_argument("--skip-stability", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = args.out_dir or root / "outputs" / f"attractor_stability_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = ensure_dirs(out_dir)
    topology = np.load(args.topology)
    networks = args.network or default_networks(root)
    missing = [str(n.path) for n in networks if not n.path.exists()]
    if missing:
        raise FileNotFoundError("missing network J files: " + ", ".join(missing))

    metadata = {
        "topology": str(args.topology),
        "out_dir": str(out_dir),
        "seed": args.seed,
        "n_realizations": args.n_realizations,
        "n_steps": args.n_steps,
        "sample_every": args.sample_every,
        "backend": args.backend,
        "device": args.device,
        "perturb_steps": args.perturb_steps,
        "perturb_sample_every": args.perturb_sample_every,
        "perturb_fractions": parse_floats(args.perturb_fractions),
        "skip_stability": args.skip_stability,
    }
    save_json(out_dir / "metadata.json", metadata)
    save_csv(
        out_dir / "network_manifest.csv",
        [
            {
                "network": n.name,
                "kind": n.kind,
                "path": str(n.path),
                "n_loops": int(len(topology)),
                "n_spins": int(np.sum(topology)),
            }
            for n in networks
        ],
    )

    convergence_rows: list[dict] = []
    attractor_rows: list[dict] = []
    stability_rows: list[dict] = []

    for network in networks:
        print(json.dumps({"event": "network_start", "network": network.name}), flush=True)
        J = np.load(network.path)
        config = NoStressTrajectoryConfig(
            n_realizations=args.n_realizations,
            n_steps=args.n_steps,
            sample_every=args.sample_every,
            spins_p=args.spins_p,
            backend=args.backend,
            device=args.device,
        )
        trajectory = simulate_no_stress_trajectory(
            J,
            topology,
            config=config,
            rng=np.random.default_rng(stable_seed(args.seed, network.name, "trajectory")),
        )
        np.savez_compressed(
            dirs["arrays"] / f"{network.name}_no_stress_trajectory.npz",
            sample_steps=trajectory.sample_steps,
            loop_magnetization=trajectory.loop_magnetization,
            total_magnetization=trajectory.total_magnetization,
            activation_sign=trajectory.activation_sign,
            final_spins=trajectory.final_spins,
            topology=topology,
        )

        spaces = make_observable_spaces(
            trajectory.loop_magnetization,
            trajectory.activation_sign,
            trajectory.total_magnetization,
            topology,
            pca_components=args.pca_components,
        )
        network_metrics = []
        curves = {}
        for space_name, values in spaces.items():
            row = convergence_metrics(space_name, values, trajectory.sample_steps)
            row = {"network": network.name, "kind": network.kind, **row}
            network_metrics.append(row)
            convergence_rows.append(row)
            curves[space_name] = convergence_curve(values)
            np.save(
                dirs["curves"] / f"{network.name}_{space_name}_dispersion.npy",
                np.stack([trajectory.sample_steps, curves[space_name]], axis=1).astype(np.float32),
            )
            attractor_rows.append(
                {
                    "network": network.name,
                    "kind": network.kind,
                    "space": space_name,
                    "attractor_call": row["attractor_call"],
                    "dispersion_shrinkage": row["dispersion_shrinkage"],
                    "normalized_tail_speed": row["normalized_tail_speed"],
                    "fixed_point_score": row["fixed_point_score"],
                    "best_cycle_period_samples": row["best_cycle_period_samples"],
                    "cycle_score": row["cycle_score"],
                    "basin_fraction": row["basin_fraction"],
                }
            )

        plot_loop_heatmap(network.name, trajectory.loop_magnetization, topology, dirs["figures"])
        plot_total(network.name, trajectory.sample_steps, trajectory.total_magnetization, dirs["figures"])
        plot_large_loops(network.name, trajectory.sample_steps, trajectory.loop_magnetization, topology, dirs["figures"])
        plot_pca(network.name, spaces, trajectory.sample_steps, dirs["figures"])
        plot_convergence(network.name, curves, trajectory.sample_steps, dirs["figures"])

        stability_space = choose_stability_space(network_metrics)
        template = spaces[stability_space][-max(3, len(trajectory.sample_steps) // 5) :].mean(axis=0)
        np.save(dirs["arrays"] / f"{network.name}_{stability_space}_template.npy", template.astype(np.float32))
        if not args.skip_stability:
            stability_rows.extend(
                run_stability(
                    network=network,
                    J=J,
                    topology=topology,
                    baseline_spins=trajectory.final_spins,
                    space_name=stability_space,
                    args=args,
                    dirs=dirs,
                )
            )
        print(
            json.dumps(
                {
                    "event": "network_done",
                    "network": network.name,
                    "stability_space": stability_space,
                }
            ),
            flush=True,
        )

    save_csv(out_dir / "convergence_metrics.csv", convergence_rows)
    save_csv(out_dir / "attractor_calls.csv", attractor_rows)
    save_csv(out_dir / "stability_metrics.csv", stability_rows)
    plot_stability_decay(stability_rows, dirs["figures"])
    print(json.dumps({"event": "done", "out_dir": str(out_dir)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
