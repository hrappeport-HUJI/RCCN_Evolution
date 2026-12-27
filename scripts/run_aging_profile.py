from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np

from rccn_evolution import RCCNParameters, simulate_lag_times


def parse_matrix(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("--matrix must be NAME=PATH")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("matrix name cannot be empty")
    return name, Path(path)


def parse_t_ws(text: str) -> list[int]:
    return [int(float(x)) for x in text.split(",") if x.strip()]


def one_minus_cdf(lag_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(lag_times)
    ys = 1 - np.linspace(0, 1, len(xs), endpoint=False)
    return xs, ys


def tw_cmap() -> colors.LinearSegmentedColormap:
    return colors.LinearSegmentedColormap(
        "rccn_tw",
        {
            "red": ((0.0, 0.22, 0.0), (0.5, 1.0, 1.0), (1.0, 0.89, 1.0)),
            "green": ((0.0, 0.49, 0.0), (0.5, 1.0, 1.0), (1.0, 0.12, 1.0)),
            "blue": ((0.0, 0.72, 0.0), (0.5, 0.0, 0.0), (1.0, 0.11, 1.0)),
        },
    )


def plot_one_minus_cdfs(
    lag_times_by_tw: dict[int, np.ndarray],
    ax,
    title: str,
    xlim: tuple[float, float] | None,
) -> None:
    cmap = tw_cmap()
    t_ws = sorted(lag_times_by_tw)
    for color_i, t_w in zip(np.linspace(0.25, 1, len(t_ws)), t_ws):
        xs, ys = one_minus_cdf(lag_times_by_tw[t_w])
        ax.plot(xs, ys, color=cmap(color_i), lw=1.8, label=f"T_w={t_w}")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Recovery lag")
    ax.set_ylabel("1-CDF")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.1)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(alpha=0.2)


def save_per_matrix_plot(
    name: str,
    lag_times_by_tw: dict[int, np.ndarray],
    out_dir: Path,
    xlim: tuple[float, float] | None,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_one_minus_cdfs(lag_times_by_tw, ax, title=name, xlim=xlim)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_aging_1cdf.png", dpi=220)
    fig.savefig(out_dir / f"{name}_aging_1cdf.pdf", bbox_inches="tight")
    plt.close(fig)


def save_grid_plot(
    all_lags: dict[str, dict[int, np.ndarray]],
    out_dir: Path,
    xlim: tuple[float, float] | None,
) -> None:
    names = list(all_lags)
    n = len(names)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), sharex=True, sharey=True)
    axes_flat = np.asarray(axes).reshape(-1)
    for ax, name in zip(axes_flat, names):
        plot_one_minus_cdfs(all_lags[name], ax, title=name, xlim=xlim)
    for ax in axes_flat[len(names):]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle("Aging profiles: lag 1-CDFs", y=0.995)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=len(labels),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "aging_1cdf_grid.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / "aging_1cdf_grid.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", action="append", type=parse_matrix, required=True,
                        help="NAME=PATH; repeat for each J matrix")
    parser.add_argument("--topology", type=Path, default=Path("data/topology_1.npy"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-realizations", type=int, default=2000)
    parser.add_argument("--t-ws", default="20,63,200,632,2000")
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="torch")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--equilibration-time", type=int, default=4000)
    parser.add_argument("--relaxation-time", type=int, default=4000)
    args = parser.parse_args()

    out_dir = args.out_dir
    lag_dir = out_dir / "lag_times"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    lag_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    topology = np.load(args.topology)
    t_ws = parse_t_ws(args.t_ws)
    matrices = args.matrix

    metadata = {
        "topology_path": str(args.topology),
        "n_spins": int(np.sum(topology)),
        "n_loops": int(len(topology)),
        "n_matrices": len(matrices),
        "matrices": [{"name": n, "path": str(p)} for n, p in matrices],
        "n_realizations": args.n_realizations,
        "t_ws": t_ws,
        "seed": args.seed,
        "backend": args.backend,
        "device": args.device,
        "equilibration_time": args.equilibration_time,
        "relaxation_time": args.relaxation_time,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))

    rng = np.random.default_rng(args.seed)
    rows = []
    all_lags: dict[str, dict[int, np.ndarray]] = {}
    started = time.monotonic()
    for name, path in matrices:
        J = np.load(path)
        if J.shape != (len(topology), len(topology)):
            raise ValueError(f"{name}: J shape {J.shape} does not match topology")
        all_lags[name] = {}
        for t_w in t_ws:
            lag_path = lag_dir / f"{name}_T_w_{t_w}.npy"
            if lag_path.exists():
                lags = np.load(lag_path)
            else:
                t0 = time.monotonic()
                params = RCCNParameters(
                    T_w=t_w,
                    equilibration_time=args.equilibration_time,
                    relaxation_time=args.relaxation_time,
                    backend=args.backend,
                    device=args.device,
                )
                lags = simulate_lag_times(
                    J,
                    topology,
                    args.n_realizations,
                    params=params,
                    rng=rng,
                )
                np.save(lag_path, lags)
                print(json.dumps({
                    "event": "sim_done",
                    "name": name,
                    "T_w": t_w,
                    "sec": round(time.monotonic() - t0, 2),
                    "elapsed_sec": round(time.monotonic() - started, 2),
                }), flush=True)
            all_lags[name][t_w] = lags
            rows.append({
                "name": name,
                "T_w": t_w,
                "mean": float(np.mean(lags)),
                "median": float(np.median(lags)),
                "p90": float(np.percentile(lags, 90)),
                "p99": float(np.percentile(lags, 99)),
                "max": int(np.max(lags)),
            })

    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    max_lag = max(float(np.max(lags)) for by_tw in all_lags.values() for lags in by_tw.values())
    xlim = (0, max(50, max_lag * 1.05))
    for name in all_lags:
        save_per_matrix_plot(name, all_lags[name], fig_dir, xlim)
    save_grid_plot(all_lags, fig_dir, xlim)

    print(json.dumps({"status": "ok", "out_dir": str(out_dir), "total_sec": round(time.monotonic() - started, 2)}, sort_keys=True))


if __name__ == "__main__":
    main()
