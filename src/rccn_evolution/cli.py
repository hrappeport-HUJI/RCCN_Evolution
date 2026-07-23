from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .analysis import analyze_tbl_results, compare_wt_candidates, run_aging_assay
from .config import ExperimentConfig, load_config, sha256_file
from .evolution import j_sigma, run_evolution
from .seeds import stable_seed


def _parse_hours(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part.strip())


def _evolution_kwargs(
    config: ExperimentConfig, device: str, *, cycles: int
) -> dict:
    evo = config.evolution
    return {
        "tw_steps": config.hours_to_steps(evo.train_tw_hours),
        "steps_per_hour": config.steps_per_hour,
        "cycles": cycles,
        "bottleneck_size": evo.bottleneck_size,
        "carrying_capacity": evo.carrying_capacity,
        "growth_rate_per_step": config.growth_rate_per_step,
        "mutation_rate": evo.mutation_rate,
        "survival_floor": evo.antibiotic_survival_floor,
        "equilibration_steps": config.rccn.equilibration_steps,
        "relaxation_steps": config.rccn.relaxation_steps,
        "spins_p": config.rccn.spins_p,
        "device": device,
    }


def command_verify(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    print(json.dumps(config.verify_inputs(), indent=2, sort_keys=True))


def command_aging(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    config.verify_inputs()
    result = run_aging_assay(
        config,
        J_path=args.j,
        output_dir=args.output_dir,
        label=args.label,
        device=args.device,
        tw_hours=_parse_hours(args.tw_hours) if args.tw_hours else None,
        n_realizations=args.n_realizations,
        bootstrap_replicates=args.bootstrap_replicates,
        common_spin_seed_namespace=args.common_spin_seed_namespace,
    )
    print(json.dumps({"status": "complete", **result["fit"]}, sort_keys=True))


def _characterize_if_requested(
    args: argparse.Namespace,
    config: ExperimentConfig,
    dominant_j: Path,
    label: str,
) -> None:
    if not args.characterize:
        return
    run_aging_assay(
        config,
        J_path=dominant_j,
        output_dir=Path(args.output_dir) / "aging",
        label=label,
        device=args.device,
        common_spin_seed_namespace="candidate_selection",
    )


def command_evolve_wt(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    config.verify_inputs()
    topology = np.load(config.topology_path)
    ancestor_j = np.load(config.aging_ancestor_j_path)
    seed = stable_seed(config.root_seed, "evolve_wt", "replicate", args.replicate)
    result = run_evolution(
        ancestor_j,
        topology,
        output_dir=args.output_dir,
        seed=seed,
        ta_steps=None,
        ancestor_j_source=str(config.aging_ancestor_j_path),
        ancestor_j_sha256=config.aging_ancestor_j_sha256,
        resume=args.resume,
        **_evolution_kwargs(
            config, args.device, cycles=config.evolution.wt_cycles
        ),
    )
    _characterize_if_requested(
        args,
        config,
        result.dominant_j_path,
        f"RCCN-WT candidate {args.replicate}",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "replicate": args.replicate,
                "seed": seed,
                "dominant_genotype": result.dominant_genotype,
                "dominant_j": str(result.dominant_j_path),
            },
            sort_keys=True,
        )
    )


def command_evolve_tbl(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    config.verify_inputs()
    if args.ta_hours not in config.tbl_ta_hours:
        raise ValueError(f"T_a must be one of {config.tbl_ta_hours}")
    if not 1 <= args.replicate <= config.tbl_replicates:
        raise ValueError(f"replicate must be 1..{config.tbl_replicates}")
    topology = np.load(config.topology_path)
    ancestor_j_path = (
        Path(args.ancestor_j).resolve()
        if args.ancestor_j
        else config.nonaging_wt_j_path
    )
    ancestor_j = np.load(ancestor_j_path)
    seed = stable_seed(
        config.root_seed,
        "evolve_tbl",
        "ta_hours",
        f"{args.ta_hours:g}",
        "replicate",
        args.replicate,
    )
    result = run_evolution(
        ancestor_j,
        topology,
        output_dir=args.output_dir,
        seed=seed,
        ta_steps=config.hours_to_steps(args.ta_hours),
        ancestor_j_source=str(ancestor_j_path),
        ancestor_j_sha256=sha256_file(ancestor_j_path),
        resume=args.resume,
        **_evolution_kwargs(
            config, args.device, cycles=config.evolution.tbl_cycles
        ),
    )
    _characterize_if_requested(
        args,
        config,
        result.dominant_j_path,
        f"RCCN-TBL T_a={args.ta_hours:g} h replicate {args.replicate}",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "ta_hours": args.ta_hours,
                "replicate": args.replicate,
                "seed": seed,
                "dominant_genotype": result.dominant_genotype,
                "dominant_j": str(result.dominant_j_path),
            },
            sort_keys=True,
        )
    )


def command_compare_wt(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if len(args.candidate_dir) != config.wt_candidates:
        raise ValueError(f"expected {config.wt_candidates} candidate directories")
    result = compare_wt_candidates(
        config,
        ancestor_dir=args.ancestor_dir,
        candidate_dirs=args.candidate_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def command_analyze_tbl(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    result = analyze_tbl_results(
        config,
        tbl_dir=args.tbl_dir,
        wt_aging_dir=args.wt_aging_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def command_smoke(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and args.fresh:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    topology = np.asarray([3, 4, 2, 5, 3], dtype=np.int32)
    np.random.seed(1234)
    J = j_sigma(len(topology)) * np.random.randn(len(topology), len(topology))
    np.fill_diagonal(J, 0)
    result = run_evolution(
        J.astype(np.float32),
        topology,
        output_dir=output_dir,
        seed=stable_seed(20260714, "smoke"),
        tw_steps=5,
        steps_per_hour=20,
        ta_steps=None,
        cycles=2,
        bottleneck_size=8,
        carrying_capacity=30,
        growth_rate_per_step=0.2,
        mutation_rate=0.05,
        survival_floor=0.05,
        equilibration_steps=10,
        relaxation_steps=20,
        spins_p=0.5,
        device=args.device,
        resume=not args.fresh,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "dominant_genotype": result.dominant_genotype,
                "output_dir": str(result.output_dir),
            },
            sort_keys=True,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce RCCN adaptive-fragility evolution experiments"
    )
    parser.add_argument("--config", default="config/paper.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="verify canonical inputs")
    verify.set_defaults(func=command_verify)

    aging = subparsers.add_parser("aging", help="run a multi-T_w aging assay")
    aging.add_argument("--j", required=True)
    aging.add_argument("--output-dir", required=True)
    aging.add_argument("--label", required=True)
    aging.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    aging.add_argument("--tw-hours", help="comma-separated override")
    aging.add_argument("--n-realizations", type=int)
    aging.add_argument("--bootstrap-replicates", type=int)
    aging.add_argument(
        "--common-spin-seed-namespace", default="candidate_selection"
    )
    aging.set_defaults(func=command_aging)

    wt = subparsers.add_parser("evolve-wt", help="evolve one RCCN-WT candidate")
    wt.add_argument("--replicate", type=int, choices=[1, 2, 3], required=True)
    wt.add_argument("--output-dir", required=True)
    wt.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    wt.add_argument("--characterize", action="store_true")
    wt.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    wt.set_defaults(func=command_evolve_wt)

    tbl = subparsers.add_parser("evolve-tbl", help="evolve one RCCN-TBL run")
    tbl.add_argument(
        "--ancestor-j",
        help="non-aging WT matrix (default: the verified WT70 reference)",
    )
    tbl.add_argument("--ta-hours", type=float, required=True)
    tbl.add_argument("--replicate", type=int, required=True)
    tbl.add_argument("--output-dir", required=True)
    tbl.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    tbl.add_argument("--characterize", action="store_true")
    tbl.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    tbl.set_defaults(func=command_evolve_tbl)

    compare = subparsers.add_parser(
        "compare-wt", help="render the four-panel candidate selection figures"
    )
    compare.add_argument("--ancestor-dir", required=True)
    compare.add_argument("--candidate-dir", action="append", required=True)
    compare.add_argument("--output-dir", required=True)
    compare.set_defaults(func=command_compare_wt)

    analyze_tbl = subparsers.add_parser(
        "analyze-tbl", help="aggregate TBL replicates and acceptance figures"
    )
    analyze_tbl.add_argument("--tbl-dir", default="outputs/tbl")
    analyze_tbl.add_argument(
        "--wt-aging-dir", default="outputs/wt_candidates/replicate_2/aging"
    )
    analyze_tbl.add_argument("--output-dir", default="outputs/tbl_analysis")
    analyze_tbl.set_defaults(func=command_analyze_tbl)

    smoke = subparsers.add_parser("smoke", help="run a toy end-to-end evolution")
    smoke.add_argument("--output-dir", default="outputs/smoke")
    smoke.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    smoke.add_argument("--fresh", action="store_true")
    smoke.set_defaults(func=command_smoke)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
