from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ExperimentConfig, sha256_file
from .kernel import create_spins, simulate_lag_times
from .seeds import stable_seed


def one_minus_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(np.asarray(values))
    ys = 1.0 - np.arange(len(xs), dtype=float) / len(xs)
    return xs, ys


def lag_summary(lag_hours: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(len(lag_hours)),
        "mean_lag_hours": float(np.mean(lag_hours)),
        "median_lag_hours": float(np.median(lag_hours)),
        "p90_lag_hours": float(np.percentile(lag_hours, 90)),
        "p95_lag_hours": float(np.percentile(lag_hours, 95)),
        "p99_lag_hours": float(np.percentile(lag_hours, 99)),
        "max_lag_hours": float(np.max(lag_hours)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_p90_slope(
    tw_hours: np.ndarray,
    lag_hours_by_tw: list[np.ndarray],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float | int]:
    observed_p90 = np.asarray(
        [np.percentile(lags, 90) for lags in lag_hours_by_tw], dtype=float
    )
    observed_slope, observed_intercept = np.polyfit(tw_hours, observed_p90, 1)
    rng = np.random.default_rng(seed)
    bootstrap_p90 = np.empty((n_bootstrap, len(tw_hours)), dtype=float)
    for tw_i, lags in enumerate(lag_hours_by_tw):
        for bootstrap_i in range(n_bootstrap):
            sample = rng.choice(lags, size=len(lags), replace=True)
            bootstrap_p90[bootstrap_i, tw_i] = np.percentile(sample, 90)
    slopes = np.polyfit(tw_hours, bootstrap_p90.T, 1)[0]
    return {
        "p90_slope_hours_per_hour": float(observed_slope),
        "p90_intercept_hours": float(observed_intercept),
        "bootstrap_replicates": int(n_bootstrap),
        "p90_slope_ci95_low": float(np.percentile(slopes, 2.5)),
        "p90_slope_ci95_high": float(np.percentile(slopes, 97.5)),
        "p90_slope_bootstrap_mean": float(np.mean(slopes)),
    }


def plot_aging_1cdf(
    lag_hours_by_tw: dict[float, np.ndarray],
    *,
    title: str,
    output_prefix: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(lag_hours_by_tw)))
    for color, tw_hours in zip(colors, sorted(lag_hours_by_tw)):
        xs, ys = one_minus_cdf(lag_hours_by_tw[tw_hours])
        ax.plot(xs, ys, color=color, lw=1.8, label=f"$T_w$={tw_hours:g} h")
    ax.set_title(title)
    ax.set_xlabel("Lag time [h]")
    ax.set_ylabel("1 - CDF")
    ax.set_yscale("log")
    ax.set_ylim(max(1e-4, 0.5 / max(map(len, lag_hours_by_tw.values()))), 1.05)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=240)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def plot_p90_fit(
    rows: list[dict[str, Any]],
    fit: dict[str, float | int],
    *,
    title: str,
    output_prefix: Path,
) -> None:
    tw = np.asarray([row["tw_hours"] for row in rows], dtype=float)
    p90 = np.asarray([row["p90_lag_hours"] for row in rows], dtype=float)
    line_x = np.linspace(float(tw.min()), float(tw.max()), 200)
    line_y = (
        float(fit["p90_slope_hours_per_hour"]) * line_x
        + float(fit["p90_intercept_hours"])
    )
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.scatter(tw, p90, color="#355C9A", s=38, zorder=3)
    ax.plot(line_x, line_y, color="#355C9A", ls="--", lw=1.6)
    ax.set_title(title)
    ax.set_xlabel("Starvation duration $T_w$ [h]")
    ax.set_ylabel("Lag 90th percentile [h]")
    ax.grid(alpha=0.22)
    ax.text(
        0.03,
        0.97,
        "slope = "
        f"{fit['p90_slope_hours_per_hour']:.3f} "
        f"[{fit['p90_slope_ci95_low']:.3f}, {fit['p90_slope_ci95_high']:.3f}]",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=240)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def run_aging_assay(
    config: ExperimentConfig,
    *,
    J_path: str | Path,
    output_dir: str | Path,
    label: str,
    device: str,
    tw_hours: Iterable[float] | None = None,
    n_realizations: int | None = None,
    bootstrap_replicates: int | None = None,
    common_spin_seed_namespace: str = "candidate_selection",
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    lag_dir = output_dir / "lag_steps"
    output_dir.mkdir(parents=True, exist_ok=True)
    lag_dir.mkdir(exist_ok=True)

    topology = np.load(config.topology_path)
    J = np.load(Path(J_path).resolve())
    assay_tw = tuple(
        config.aging_assay.tw_hours if tw_hours is None else map(float, tw_hours)
    )
    n = config.aging_assay.n_realizations if n_realizations is None else n_realizations
    n_bootstrap = (
        config.aging_assay.bootstrap_replicates
        if bootstrap_replicates is None
        else bootstrap_replicates
    )

    rows: list[dict[str, Any]] = []
    lag_hours_by_tw: dict[float, np.ndarray] = {}
    resolved_seeds: dict[str, int] = {}
    for tw in assay_tw:
        tw_steps = config.hours_to_steps(tw)
        spin_seed = stable_seed(
            config.root_seed, common_spin_seed_namespace, "tw_hours", f"{tw:g}"
        )
        resolved_seeds[f"tw_{tw:g}h"] = spin_seed
        np.random.seed(spin_seed)
        spins = create_spins(n, int(topology.sum()), p=config.rccn.spins_p)
        result = simulate_lag_times(
            J,
            topology,
            n,
            tw_steps=tw_steps,
            equilibration_steps=config.rccn.equilibration_steps,
            relaxation_steps=config.rccn.relaxation_steps,
            spins_p=config.rccn.spins_p,
            initial_spins=spins,
            device=device,
        )
        np.save(lag_dir / f"tw_{tw:g}h.npy", result.lag_steps)
        lag_hours = result.lag_steps / config.steps_per_hour
        lag_hours_by_tw[tw] = lag_hours
        row = {
            "label": label,
            "tw_hours": tw,
            "tw_steps": tw_steps,
            "spin_seed": spin_seed,
            **lag_summary(lag_hours),
        }
        rows.append(row)
        print(json.dumps({"event": "aging_tw_complete", **row}), flush=True)

    tw_array = np.asarray(assay_tw, dtype=float)
    fit = bootstrap_p90_slope(
        tw_array,
        [lag_hours_by_tw[tw] for tw in assay_tw],
        n_bootstrap=n_bootstrap,
        seed=stable_seed(config.root_seed, "bootstrap", label),
    )
    _write_csv(output_dir / "summary.csv", rows)
    (output_dir / "fit.json").write_text(
        json.dumps(fit, indent=2, sort_keys=True), encoding="utf-8"
    )
    metadata = {
        "label": label,
        "j_path": str(Path(J_path).resolve()),
        "j_sha256": sha256_file(Path(J_path).resolve()),
        "topology_sha256": config.topology_sha256,
        "tw_hours": assay_tw,
        "tw_steps": [config.hours_to_steps(tw) for tw in assay_tw],
        "steps_per_hour": config.steps_per_hour,
        "n_realizations": n,
        "bootstrap_replicates": n_bootstrap,
        "common_spin_seed_namespace": common_spin_seed_namespace,
        "resolved_spin_seeds": resolved_seeds,
        "device": device,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    plot_aging_1cdf(
        lag_hours_by_tw,
        title=f"{label}: lag distributions across starvation durations",
        output_prefix=output_dir / "aging_1cdf",
    )
    plot_p90_fit(
        rows,
        fit,
        title=f"{label}: aging of the lag-distribution tail",
        output_prefix=output_dir / "p90_vs_tw",
    )
    result = {"metadata": metadata, "fit": fit, "summary": rows}
    (output_dir / "complete.json").write_text(
        json.dumps({"status": "complete", **fit}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return result


def _read_summary(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    numeric = {
        "tw_hours",
        "tw_steps",
        "spin_seed",
        "n",
        "mean_lag_hours",
        "median_lag_hours",
        "p90_lag_hours",
        "p95_lag_hours",
        "p99_lag_hours",
        "max_lag_hours",
    }
    for row in rows:
        for key in numeric:
            row[key] = float(row[key])
    return rows


def _load_lag_hours(directory: Path, steps_per_hour: int) -> dict[float, np.ndarray]:
    rows = _read_summary(directory / "summary.csv")
    return {
        float(row["tw_hours"]): np.load(
            directory / "lag_steps" / f"tw_{row['tw_hours']:g}h.npy"
        )
        / steps_per_hour
        for row in rows
    }


def compare_wt_candidates(
    config: ExperimentConfig,
    *,
    ancestor_dir: str | Path,
    candidate_dirs: list[str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    ancestor_dir = Path(ancestor_dir).resolve()
    candidates = [Path(path).resolve() for path in candidate_dirs]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_dirs = [ancestor_dir, *candidates]
    datasets = [
        _load_lag_hours(directory, config.steps_per_hour) for directory in all_dirs
    ]
    labels = ["Aging ancestor", *[f"RCCN-WT candidate {i}" for i in range(1, 4)]]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), sharex=True, sharey=True)
    for ax, label, lag_by_tw in zip(axes.flat, labels, datasets):
        colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(lag_by_tw)))
        for color, tw in zip(colors, sorted(lag_by_tw)):
            xs, ys = one_minus_cdf(lag_by_tw[tw])
            ax.plot(xs, ys, color=color, lw=1.6, label=f"{tw:g} h")
        ax.set_title(label)
        ax.set_yscale("log")
        ax.grid(alpha=0.22)
    for ax in axes[:, 0]:
        ax.set_ylabel("1 - CDF")
    for ax in axes[-1, :]:
        ax.set_xlabel("Lag time [h]")
    axes.flat[0].legend(title="$T_w$", frameon=False, fontsize=8, ncol=2)
    fig.suptitle("RCCN-WT candidate aging comparison", y=0.995)
    fig.tight_layout()
    fig.savefig(output_dir / "wt_candidate_aging_1cdf.png", dpi=260)
    fig.savefig(output_dir / "wt_candidate_aging_1cdf.pdf")
    plt.close(fig)

    train_tw = config.evolution.train_tw_hours
    fig, ax = plt.subplots(figsize=(7, 4.8))
    colors = ["#D08B1D", "#2A9D8F", "#3A6EA5", "#694F8E"]
    for color, label, lag_by_tw in zip(colors, labels, datasets):
        xs, ys = one_minus_cdf(lag_by_tw[train_tw])
        ax.plot(xs, ys, color=color, lw=2, label=label)
    ax.set_xlabel("Lag time [h]")
    ax.set_ylabel("1 - CDF")
    ax.set_yscale("log")
    ax.set_title(f"Candidate comparison at training $T_w$={train_tw:g} h")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "wt_candidates_train_tw_1cdf.png", dpi=260)
    fig.savefig(output_dir / "wt_candidates_train_tw_1cdf.pdf")
    plt.close(fig)

    combined_rows: list[dict[str, Any]] = []
    fits: dict[str, Any] = {}
    for label, directory in zip(labels, all_dirs):
        for row in _read_summary(directory / "summary.csv"):
            combined_rows.append({"comparison_label": label, **row})
        fits[label] = json.loads((directory / "fit.json").read_text())
    _write_csv(output_dir / "candidate_summary.csv", combined_rows)
    (output_dir / "candidate_fits.json").write_text(
        json.dumps(fits, indent=2, sort_keys=True), encoding="utf-8"
    )
    result = {
        "status": "awaiting_user_selection",
        "candidates": [str(path) for path in candidates],
        "fits": fits,
    }
    (output_dir / "selection_required.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _mean_ci95(values: Iterable[float]) -> tuple[float, float, float]:
    # SciPy is needed only for aggregate TBL inference.  Keep this import local
    # so the cluster simulation/aging path can run in the lean GPU environment.
    from scipy.stats import t as student_t

    values_array = np.asarray(tuple(values), dtype=float)
    mean = float(np.mean(values_array))
    if len(values_array) < 2:
        return mean, float("nan"), float("nan")
    half_width = float(
        student_t.ppf(0.975, len(values_array) - 1)
        * np.std(values_array, ddof=1)
        / np.sqrt(len(values_array))
    )
    return mean, mean - half_width, mean + half_width


def _spearman_with_exact_p(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Use an exact two-sided permutation p-value for small untied samples."""

    # See _mean_ci95: candidate evolution and characterization do not require
    # SciPy, while the final local TBL aggregation does.
    from scipy.stats import rankdata, spearmanr

    observed = float(spearmanr(x, y).statistic)
    if len(x) <= 9 and len(np.unique(x)) == len(x) and len(np.unique(y)) == len(y):
        x_rank = rankdata(x)
        y_rank = rankdata(y)
        x_centered = x_rank - np.mean(x_rank)
        denominator = float(
            np.sqrt(np.sum(x_centered**2) * np.sum((y_rank - np.mean(y_rank)) ** 2))
        )
        extreme = 0
        threshold = abs(observed) - 1e-12
        for permutation in itertools.permutations(y_rank):
            permuted = np.asarray(permutation) - np.mean(y_rank)
            rho = float(np.dot(x_centered, permuted) / denominator)
            extreme += abs(rho) >= threshold
        p_value = extreme / math.factorial(len(y_rank))
        method = "exact_two_sided_permutation"
    else:
        result = spearmanr(x, y)
        p_value = float(result.pvalue)
        method = "scipy_asymptotic"
    return {"rho": observed, "p_value": p_value, "p_value_method": method}


def _plot_tbl_train_tw_1cdf(
    config: ExperimentConfig,
    datasets: dict[float, list[dict[float, np.ndarray]]],
    wt_lags: dict[float, np.ndarray],
    output_dir: Path,
) -> None:
    train_tw = config.evolution.train_tw_hours
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.5), sharex=True, sharey=True)
    replicate_colors = ["#2A9D8F", "#3A6EA5", "#694F8E"]
    wt_x, wt_y = one_minus_cdf(wt_lags[train_tw])
    for ax, ta_hours in zip(axes.flat, config.tbl_ta_hours):
        ax.plot(wt_x, wt_y, color="#333333", lw=1.5, ls="--", label="WT")
        for replicate, (color, lag_by_tw) in enumerate(
            zip(replicate_colors, datasets[ta_hours]), start=1
        ):
            xs, ys = one_minus_cdf(lag_by_tw[train_tw])
            ax.plot(xs, ys, color=color, lw=1.5, label=f"rep {replicate}")
        ax.set_title(f"$T_{{antb}}$={ta_hours:g} h")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("1 - CDF")
    for ax in axes[-1, :]:
        ax.set_xlabel("Lag time [h]")
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"RCCN-TBL lag distributions at $T_w$={train_tw:g} h", y=0.995)
    fig.tight_layout()
    fig.savefig(output_dir / "tbl_train_tw_1cdf.png", dpi=260)
    fig.savefig(output_dir / "tbl_train_tw_1cdf.pdf")
    plt.close(fig)


def _plot_tbl_selected_tails(
    config: ExperimentConfig,
    datasets: dict[float, list[dict[float, np.ndarray]]],
    wt_lags: dict[float, np.ndarray],
    output_dir: Path,
) -> None:
    train_tw = config.evolution.train_tw_hours
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    replicate_colors = ["#2A9D8F", "#3A6EA5", "#694F8E"]
    wt_x, wt_y = one_minus_cdf(wt_lags[train_tw])
    for ax, ta_hours in zip(axes, (3.0, 5.0, 8.0)):
        ax.plot(wt_x, wt_y, color="#333333", lw=1.7, ls="--", label="WT")
        for replicate, (color, lag_by_tw) in enumerate(
            zip(replicate_colors, datasets[ta_hours]), start=1
        ):
            xs, ys = one_minus_cdf(lag_by_tw[train_tw])
            ax.plot(xs, ys, color=color, lw=1.7, label=f"rep {replicate}")
        ax.set_title(f"$T_{{antb}}$={ta_hours:g} h")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
        ax.set_xlabel("Lag time [h]")
    axes[0].set_ylabel("1 - CDF")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Tail broadening after TBL evolution ($T_w$={train_tw:g} h)")
    fig.tight_layout()
    fig.savefig(output_dir / "tbl_3_5_8_tails.png", dpi=260)
    fig.savefig(output_dir / "tbl_3_5_8_tails.pdf")
    plt.close(fig)


def _plot_tbl_aging_curves(
    config: ExperimentConfig,
    condition_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    wt_summary: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    tw_hours = np.asarray(config.aging_assay.tw_hours, dtype=float)
    colors = plt.cm.plasma(np.linspace(0.08, 0.9, len(config.tbl_ta_hours)))
    fig, ax = plt.subplots(figsize=(7.2, 5))
    wt_p90 = np.asarray([row["p90_lag_hours"] for row in wt_summary])
    ax.plot(tw_hours, wt_p90, color="#333333", lw=2, ls="--", label="WT")
    for color, condition in zip(colors, condition_rows):
        ta_hours = float(condition["ta_hours"])
        means, lows, highs = [], [], []
        for tw in tw_hours:
            values = [
                float(row[f"p90_tw_{tw:g}h"])
                for row in run_rows
                if row["status"] == "complete" and row["ta_hours"] == ta_hours
            ]
            mean, low, high = _mean_ci95(values)
            means.append(mean)
            lows.append(low)
            highs.append(high)
        means_array = np.asarray(means)
        ax.plot(tw_hours, means_array, color=color, lw=1.8, label=f"{ta_hours:g} h")
        ax.fill_between(tw_hours, lows, highs, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("Starvation duration $T_w$ [h]")
    ax.set_ylabel("Lag 90th percentile [h]")
    ax.set_title("RCCN-TBL aging curves (mean and 95% CI across replicates)")
    ax.grid(alpha=0.22)
    ax.legend(title="$T_{antb}$", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "tbl_p90_aging_curves.png", dpi=260)
    fig.savefig(output_dir / "tbl_p90_aging_curves.pdf")
    plt.close(fig)


def _plot_shifted_tbl_aging_curves(
    config: ExperimentConfig,
    condition_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    wt_summary: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    """Shift each strain and replicate so its first p90 point is at (0, 0)."""

    tw_hours = np.asarray(config.aging_assay.tw_hours, dtype=float)
    shifted_tw = tw_hours - tw_hours[0]
    colors = plt.cm.plasma(np.linspace(0.08, 0.9, len(config.tbl_ta_hours)))
    replicate_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    fig, ax = plt.subplots(figsize=(7.2, 5))
    wt_p90 = np.asarray([row["p90_lag_hours"] for row in wt_summary], dtype=float)
    wt_shifted = wt_p90 - wt_p90[0]
    ax.plot(
        shifted_tw,
        wt_shifted,
        color="#333333",
        lw=2.2,
        ls="--",
        marker="o",
        ms=4,
        label="WT",
    )
    for tw, shifted_x, original_p90, shifted_p90 in zip(
        tw_hours, shifted_tw, wt_p90, wt_shifted
    ):
        replicate_rows.append(
            {
                "strain": "WT",
                "ta_hours": "",
                "replicate": "",
                "tw_hours": tw,
                "shifted_tw_hours": shifted_x,
                "p90_lag_hours": original_p90,
                "baseline_p90_lag_hours": wt_p90[0],
                "shifted_p90_lag_hours": shifted_p90,
            }
        )
        summary_rows.append(
            {
                "strain": "WT",
                "ta_hours": "",
                "tw_hours": tw,
                "shifted_tw_hours": shifted_x,
                "shifted_p90_mean_hours": shifted_p90,
                "shifted_p90_ci95_low": "",
                "shifted_p90_ci95_high": "",
                "n_replicates": 1,
            }
        )

    for color, condition in zip(colors, condition_rows):
        ta_hours = float(condition["ta_hours"])
        rows = sorted(
            (
                row
                for row in run_rows
                if row["status"] == "complete" and row["ta_hours"] == ta_hours
            ),
            key=lambda row: int(row["replicate"]),
        )
        shifted_by_replicate: list[np.ndarray] = []
        for row in rows:
            p90 = np.asarray(
                [float(row[f"p90_tw_{tw:g}h"]) for tw in tw_hours], dtype=float
            )
            shifted = p90 - p90[0]
            shifted_by_replicate.append(shifted)
            for tw, shifted_x, original_p90, shifted_p90 in zip(
                tw_hours, shifted_tw, p90, shifted
            ):
                replicate_rows.append(
                    {
                        "strain": f"RCCN-TBL{ta_hours:g}",
                        "ta_hours": ta_hours,
                        "replicate": row["replicate"],
                        "tw_hours": tw,
                        "shifted_tw_hours": shifted_x,
                        "p90_lag_hours": original_p90,
                        "baseline_p90_lag_hours": p90[0],
                        "shifted_p90_lag_hours": shifted_p90,
                    }
                )

        shifted_matrix = np.stack(shifted_by_replicate)
        means, lows, highs = [], [], []
        for tw_i, (tw, shifted_x) in enumerate(zip(tw_hours, shifted_tw)):
            mean, low, high = _mean_ci95(shifted_matrix[:, tw_i])
            means.append(mean)
            lows.append(low)
            highs.append(high)
            summary_rows.append(
                {
                    "strain": f"RCCN-TBL{ta_hours:g}",
                    "ta_hours": ta_hours,
                    "tw_hours": tw,
                    "shifted_tw_hours": shifted_x,
                    "shifted_p90_mean_hours": mean,
                    "shifted_p90_ci95_low": low,
                    "shifted_p90_ci95_high": high,
                    "n_replicates": len(rows),
                }
            )
        ax.plot(
            shifted_tw,
            means,
            color=color,
            lw=1.8,
            marker="o",
            ms=3.5,
            label=f"TBL{ta_hours:g}",
        )
        ax.fill_between(shifted_tw, lows, highs, color=color, alpha=0.12, linewidth=0)

    ax.axhline(0, color="#777777", lw=0.8, alpha=0.45)
    ax.axvline(0, color="#777777", lw=0.8, alpha=0.45)
    ax.set_xlabel("Shifted starvation duration $T_w - T_{w,0}$ [h]")
    ax.set_ylabel("Shifted lag p90 $-\ p90_0$ [h]")
    ax.set_title("Origin-shifted RCCN aging curves")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "tbl_p90_aging_curves_shifted_origin.png", dpi=260)
    fig.savefig(output_dir / "tbl_p90_aging_curves_shifted_origin.pdf")
    plt.close(fig)
    _write_csv(output_dir / "shifted_p90_replicates.csv", replicate_rows)
    _write_csv(output_dir / "shifted_p90_summary.csv", summary_rows)


def _plot_metric_vs_ta(
    condition_rows: list[dict[str, Any]],
    *,
    mean_key: str,
    low_key: str,
    high_key: str,
    ylabel: str,
    title: str,
    correlation: dict[str, Any],
    output_prefix: Path,
) -> None:
    ta = np.asarray([row["ta_hours"] for row in condition_rows], dtype=float)
    means = np.asarray([row[mean_key] for row in condition_rows], dtype=float)
    lows = np.asarray([row[low_key] for row in condition_rows], dtype=float)
    highs = np.asarray([row[high_key] for row in condition_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.errorbar(
        ta,
        means,
        yerr=np.vstack((means - lows, highs - means)),
        color="#355C9A",
        marker="o",
        lw=1.7,
        capsize=3,
    )
    ax.set_xlabel("Antibiotic duration $T_{antb}$ [h]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.22)
    ax.text(
        0.03,
        0.97,
        f"Spearman $\\rho$={correlation['rho']:.3f}, p={correlation['p_value']:.3g}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".png"), dpi=260)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def analyze_tbl_results(
    config: ExperimentConfig,
    *,
    tbl_dir: str | Path,
    wt_aging_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Aggregate every expected TBL run, including incomplete/failed entries."""

    tbl_dir = Path(tbl_dir).resolve()
    wt_aging_dir = Path(wt_aging_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_tw = config.evolution.train_tw_hours
    selected = json.loads(
        (output_dir.parent / "wt_selection" / "selected_wt.json").read_text()
    )
    expected_wt_hash = selected["dominant_j_sha256"]

    wt_lags = _load_lag_hours(wt_aging_dir, config.steps_per_hour)
    wt_summary = _read_summary(wt_aging_dir / "summary.csv")
    wt_train = next(row for row in wt_summary if row["tw_hours"] == train_tw)
    wt_tail = float(wt_train["p90_lag_hours"] - wt_train["median_lag_hours"])

    run_rows: list[dict[str, Any]] = []
    datasets: dict[float, list[dict[float, np.ndarray]]] = {
        ta: [] for ta in config.tbl_ta_hours
    }
    for ta_hours in config.tbl_ta_hours:
        for replicate in range(1, config.tbl_replicates + 1):
            run_dir = tbl_dir / f"ta_{ta_hours:g}h" / f"replicate_{replicate}"
            row: dict[str, Any] = {
                "ta_hours": ta_hours,
                "ta_steps": config.hours_to_steps(ta_hours),
                "replicate": replicate,
                "status": "missing",
                "cycles_completed": 0,
                "seed": "",
                "ancestor_j_sha256": "",
                "dominant_genotype": "",
                "dominant_count": "",
                "median_lag_10h": "",
                "p90_lag_10h": "",
                "p99_lag_10h": "",
                "tail_p90_minus_p50_10h": "",
                "p90_slope_hours_per_hour": "",
                "p90_slope_ci95_low": "",
                "p90_slope_ci95_high": "",
                "run_dir": str(run_dir),
            }
            for tw in config.aging_assay.tw_hours:
                row[f"p90_tw_{tw:g}h"] = ""
            metadata_path = run_dir / "metadata.json"
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                row["seed"] = metadata.get("seed", "")
                row["ancestor_j_sha256"] = metadata.get("ancestor_j_sha256", "")
            history_path = run_dir / "history.csv"
            if history_path.exists():
                with history_path.open(newline="", encoding="utf-8") as handle:
                    row["cycles_completed"] = len(list(csv.DictReader(handle)))
            complete_path = run_dir / "complete.json"
            aging_complete_path = run_dir / "aging" / "complete.json"
            if complete_path.exists() and aging_complete_path.exists():
                complete = json.loads(complete_path.read_text())
                aging_complete = json.loads(aging_complete_path.read_text())
                if complete.get("status") == "complete" and aging_complete.get("status") == "complete":
                    row["status"] = "complete"
                    row["dominant_genotype"] = complete["dominant_genotype"]
                    row["dominant_count"] = complete["dominant_count"]
                    summary = _read_summary(run_dir / "aging" / "summary.csv")
                    train_row = next(item for item in summary if item["tw_hours"] == train_tw)
                    row["median_lag_10h"] = train_row["median_lag_hours"]
                    row["p90_lag_10h"] = train_row["p90_lag_hours"]
                    row["p99_lag_10h"] = train_row["p99_lag_hours"]
                    row["tail_p90_minus_p50_10h"] = (
                        train_row["p90_lag_hours"] - train_row["median_lag_hours"]
                    )
                    row["p90_slope_hours_per_hour"] = aging_complete[
                        "p90_slope_hours_per_hour"
                    ]
                    row["p90_slope_ci95_low"] = aging_complete["p90_slope_ci95_low"]
                    row["p90_slope_ci95_high"] = aging_complete["p90_slope_ci95_high"]
                    for summary_row in summary:
                        row[f"p90_tw_{summary_row['tw_hours']:g}h"] = summary_row[
                            "p90_lag_hours"
                        ]
                    datasets[ta_hours].append(
                        _load_lag_hours(run_dir / "aging", config.steps_per_hour)
                    )
            elif run_dir.exists():
                row["status"] = "incomplete"
            run_rows.append(row)

    _write_csv(output_dir / "all_runs.csv", run_rows)
    complete_rows = [row for row in run_rows if row["status"] == "complete"]
    if len(complete_rows) != len(config.tbl_ta_hours) * config.tbl_replicates:
        result = {
            "status": "incomplete",
            "expected_runs": len(config.tbl_ta_hours) * config.tbl_replicates,
            "complete_runs": len(complete_rows),
            "failed_or_incomplete_runs": [
                row for row in run_rows if row["status"] != "complete"
            ],
        }
        (output_dir / "acceptance.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        return result

    if any(row["ancestor_j_sha256"] != expected_wt_hash for row in complete_rows):
        raise ValueError("one or more TBL runs do not use the selected WT checksum")

    condition_rows: list[dict[str, Any]] = []
    for ta_hours in config.tbl_ta_hours:
        rows = [row for row in complete_rows if row["ta_hours"] == ta_hours]
        median_mean, median_low, median_high = _mean_ci95(
            float(row["median_lag_10h"]) for row in rows
        )
        slope_mean, slope_low, slope_high = _mean_ci95(
            float(row["p90_slope_hours_per_hour"]) for row in rows
        )
        tails_broader = sum(
            float(row["tail_p90_minus_p50_10h"]) > wt_tail for row in rows
        )
        condition_rows.append(
            {
                "ta_hours": ta_hours,
                "ta_steps": config.hours_to_steps(ta_hours),
                "n_complete_replicates": len(rows),
                "median_lag_10h_mean": median_mean,
                "median_lag_10h_ci95_low": median_low,
                "median_lag_10h_ci95_high": median_high,
                "p90_slope_mean": slope_mean,
                "p90_slope_ci95_low": slope_low,
                "p90_slope_ci95_high": slope_high,
                "replicates_with_tail_broader_than_wt": tails_broader,
            }
        )
    _write_csv(output_dir / "condition_summary.csv", condition_rows)

    ta_values = np.asarray([row["ta_hours"] for row in condition_rows], dtype=float)
    median_values = np.asarray(
        [row["median_lag_10h_mean"] for row in condition_rows], dtype=float
    )
    slope_values = np.asarray(
        [row["p90_slope_mean"] for row in condition_rows], dtype=float
    )
    median_corr = _spearman_with_exact_p(ta_values, median_values)
    slope_corr = _spearman_with_exact_p(ta_values, slope_values)
    median_corr["passed"] = median_corr["rho"] >= 0.8 and median_corr["p_value"] < 0.05
    slope_corr["passed"] = slope_corr["rho"] >= 0.8 and slope_corr["p_value"] < 0.05
    tail_checks = {
        f"ta_{ta:g}h": next(
            row["replicates_with_tail_broader_than_wt"]
            for row in condition_rows
            if row["ta_hours"] == ta
        )
        >= 2
        for ta in (3.0, 5.0, 8.0)
    }
    acceptance = {
        "status": "complete",
        "selected_wt_sha256": expected_wt_hash,
        "complete_runs": len(complete_rows),
        "median_lag_vs_ta": median_corr,
        "p90_slope_vs_ta": slope_corr,
        "tail_broadening_vs_wt": tail_checks,
        "paper_like_behavior": bool(
            median_corr["passed"] and slope_corr["passed"] and all(tail_checks.values())
        ),
    }
    (output_dir / "acceptance.json").write_text(
        json.dumps(acceptance, indent=2, sort_keys=True), encoding="utf-8"
    )

    _plot_tbl_train_tw_1cdf(config, datasets, wt_lags, output_dir)
    _plot_tbl_selected_tails(config, datasets, wt_lags, output_dir)
    _plot_tbl_aging_curves(config, condition_rows, complete_rows, wt_summary, output_dir)
    _plot_shifted_tbl_aging_curves(
        config, condition_rows, complete_rows, wt_summary, output_dir
    )
    _plot_metric_vs_ta(
        condition_rows,
        mean_key="median_lag_10h_mean",
        low_key="median_lag_10h_ci95_low",
        high_key="median_lag_10h_ci95_high",
        ylabel=f"Median lag at $T_w$={train_tw:g} h [h]",
        title="RCCN-TBL lag evolution",
        correlation=median_corr,
        output_prefix=output_dir / "tbl_median_lag_vs_ta",
    )
    _plot_metric_vs_ta(
        condition_rows,
        mean_key="p90_slope_mean",
        low_key="p90_slope_ci95_low",
        high_key="p90_slope_ci95_high",
        ylabel="P90 aging slope [h/h]",
        title="RCCN-TBL fragility evolution",
        correlation=slope_corr,
        output_prefix=output_dir / "tbl_fragility_vs_ta",
    )
    return acceptance
