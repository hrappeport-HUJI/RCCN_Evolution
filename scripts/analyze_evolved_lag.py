from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rccn_evolution import RCCNParameters, simulate_lag_times


def parse_strain(text: str) -> tuple[str, Path, int]:
    """NAME=PATH:TRAIN_TW"""
    if "=" not in text or ":" not in text:
        raise argparse.ArgumentTypeError("--strain must be NAME=PATH:TRAIN_TW")
    name, rest = text.split("=", 1)
    path_str, tw_str = rest.rsplit(":", 1)
    return name.strip(), Path(path_str.strip()), int(tw_str)


def run_lag(J, topology, t_w, n_realizations, params_backend, device, rng):
    params = RCCNParameters(
        T_w=t_w,
        equilibration_time=4000,
        relaxation_time=4000,
        backend=params_backend,
        device=device,
    )
    return simulate_lag_times(J, topology, n_realizations, params=params, rng=rng)


def plot_strain(
    name: str,
    train_tw: int,
    train_lags: np.ndarray,
    sweep_tws: np.ndarray,
    sweep_p90: np.ndarray,
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    mean_lag = float(np.mean(train_lags))
    max_bin = float(np.percentile(train_lags, 99.5))
    bins = np.linspace(0, max(max_bin, mean_lag * 1.2, 10), 60)
    ax1.hist(train_lags, bins=bins, color="#3b7fbc", alpha=0.85, edgecolor="none")
    ax1.axvline(mean_lag, color="crimson", lw=1.8, label=f"mean = {mean_lag:.1f}")
    ax1.set_title(f"{name}: lag at train T_w={train_tw}", fontsize=10)
    ax1.set_xlabel("Recovery lag")
    ax1.set_ylabel("Count")
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.2)

    ax2.plot(sweep_tws, sweep_p90, marker="o", lw=1.8, color="#2a6f3f")
    ax2.axvline(train_tw, color="grey", ls="--", lw=1, label=f"train T_w={train_tw}")
    ax2.set_title(f"{name}: p90(lag) vs T_w", fontsize=10)
    ax2.set_xlabel("T_w (starvation duration)")
    ax2.set_ylabel("p90(lag)")
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_lag_analysis.png", dpi=220)
    fig.savefig(out_dir / f"{name}_lag_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_group_grid(
    strains: list[tuple[str, int]],
    train_lags_map: dict[str, np.ndarray],
    sweep_map: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    group_name: str,
) -> None:
    n = len(strains)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3 * n))
    if n == 1:
        axes = np.asarray([axes])
    for row, (name, train_tw) in enumerate(strains):
        ax1, ax2 = axes[row]
        lags = train_lags_map[name]
        mean_lag = float(np.mean(lags))
        max_bin = float(np.percentile(lags, 99.5))
        bins = np.linspace(0, max(max_bin, mean_lag * 1.2, 10), 60)
        ax1.hist(lags, bins=bins, color="#3b7fbc", alpha=0.85, edgecolor="none")
        ax1.axvline(mean_lag, color="crimson", lw=1.8, label=f"mean={mean_lag:.1f}")
        ax1.set_title(f"{name} @ T_w={train_tw}", fontsize=9)
        ax1.legend(frameon=False, fontsize=8)
        ax1.grid(alpha=0.2)
        sweep_tws, sweep_p90 = sweep_map[name]
        ax2.plot(sweep_tws, sweep_p90, marker="o", lw=1.5, color="#2a6f3f")
        ax2.axvline(train_tw, color="grey", ls="--", lw=1)
        ax2.set_title(f"{name} p90(lag) vs T_w", fontsize=9)
        ax2.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("Recovery lag")
    axes[-1, 1].set_xlabel("T_w")
    for row in range(n):
        axes[row, 0].set_ylabel("Count")
        axes[row, 1].set_ylabel("p90")
    fig.suptitle(f"{group_name}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out_dir / f"{group_name}_grid.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / f"{group_name}_grid.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strain", action="append", type=parse_strain, required=True,
                        help="NAME=PATH:TRAIN_TW; repeat for each strain")
    parser.add_argument("--topology", type=Path, default=Path("data/topology_1.npy"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-realizations", type=int, default=2000)
    parser.add_argument("--sweep-n", type=int, default=10)
    parser.add_argument("--sweep-lo-mul", type=float, default=0.25)
    parser.add_argument("--sweep-hi-mul", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="torch")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--group-name", default="strains")
    args = parser.parse_args()

    out_dir = args.out_dir
    lag_dir = out_dir / "lag_times"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    lag_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    topology = np.load(args.topology)
    strains = args.strain
    rng = np.random.default_rng(args.seed)

    metadata = {
        "topology_path": str(args.topology),
        "n_spins": int(np.sum(topology)),
        "n_loops": int(len(topology)),
        "n_realizations": args.n_realizations,
        "sweep_n": args.sweep_n,
        "sweep_lo_mul": args.sweep_lo_mul,
        "sweep_hi_mul": args.sweep_hi_mul,
        "seed": args.seed,
        "backend": args.backend,
        "device": args.device,
        "group_name": args.group_name,
        "strains": [{"name": n, "path": str(p), "train_tw": t} for n, p, t in strains],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))

    train_lags_map: dict[str, np.ndarray] = {}
    sweep_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hist_rows = []
    sweep_rows = []
    started = time.monotonic()

    for name, path, train_tw in strains:
        J = np.load(path)
        if J.shape != (len(topology), len(topology)):
            raise ValueError(f"{name}: J shape {J.shape} does not match topology")

        # 1) Lag distribution at train T_w
        t0 = time.monotonic()
        lags_train = run_lag(J, topology, train_tw, args.n_realizations, args.backend, args.device, rng)
        np.save(lag_dir / f"{name}_train_Tw_{train_tw}.npy", lags_train)
        train_lags_map[name] = lags_train
        hist_rows.append({
            "name": name, "train_tw": train_tw,
            "mean": float(np.mean(lags_train)),
            "median": float(np.median(lags_train)),
            "p90": float(np.percentile(lags_train, 90)),
            "p99": float(np.percentile(lags_train, 99)),
            "max": int(np.max(lags_train)),
        })
        print(json.dumps({
            "event": "train_done", "name": name, "train_tw": train_tw,
            "sec": round(time.monotonic() - t0, 2),
            "elapsed_sec": round(time.monotonic() - started, 2),
        }), flush=True)

        # 2) p90 vs T_w sweep
        sweep_tws = np.linspace(
            args.sweep_lo_mul * train_tw,
            args.sweep_hi_mul * train_tw,
            args.sweep_n,
        )
        sweep_tws = np.round(sweep_tws).astype(int)
        sweep_tws = np.maximum(sweep_tws, 1)
        p90s = np.empty(len(sweep_tws), dtype=np.float32)
        for i, tw in enumerate(sweep_tws):
            t1 = time.monotonic()
            lags_sw = run_lag(J, topology, int(tw), args.n_realizations, args.backend, args.device, rng)
            np.save(lag_dir / f"{name}_sweep_Tw_{int(tw)}.npy", lags_sw)
            p90s[i] = float(np.percentile(lags_sw, 90))
            sweep_rows.append({
                "name": name, "train_tw": train_tw, "sweep_tw": int(tw),
                "mean": float(np.mean(lags_sw)),
                "median": float(np.median(lags_sw)),
                "p90": float(p90s[i]),
                "p99": float(np.percentile(lags_sw, 99)),
                "max": int(np.max(lags_sw)),
            })
            print(json.dumps({
                "event": "sweep_done", "name": name, "sweep_tw": int(tw),
                "sec": round(time.monotonic() - t1, 2),
                "elapsed_sec": round(time.monotonic() - started, 2),
            }), flush=True)
        sweep_map[name] = (sweep_tws, p90s)

        plot_strain(name, train_tw, lags_train, sweep_tws, p90s, fig_dir)

    with (out_dir / "train_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hist_rows[0]))
        writer.writeheader()
        writer.writerows(hist_rows)

    with (out_dir / "sweep_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        writer.writeheader()
        writer.writerows(sweep_rows)

    plot_group_grid(
        [(name, train_tw) for name, _, train_tw in strains],
        train_lags_map,
        sweep_map,
        fig_dir,
        args.group_name,
    )
    print(json.dumps({"status": "ok", "out_dir": str(out_dir), "total_sec": round(time.monotonic() - started, 2)}, sort_keys=True))


if __name__ == "__main__":
    main()
