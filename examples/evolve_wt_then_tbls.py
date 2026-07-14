#!/usr/bin/env python3
"""Run the paper's two-stage RCCN evolution workflow.

Stage 1 starts from the tracked aging ancestor, assays it, evolves three
no-antibiotic RCCN-WT candidates, and prepares their comparison plots.  The
workflow then stops for manual selection.  Stage 2 starts all RCCN-TBL1--8
runs from the selected candidate.

Every underlying evolution command is checkpointed and resumes by default.
Use ``--dry-run`` to inspect the complete command matrix without computing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from rccn_evolution.config import load_config


def _cli(config: Path, *arguments: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "rccn_evolution.cli",
        "--config",
        str(config),
        *arguments,
    ]


def wt_commands(config_path: Path, output_root: Path, device: str) -> list[list[str]]:
    config = load_config(config_path)
    ancestor_dir = output_root / "ancestor_aging"
    candidate_root = output_root / "wt_candidates"
    commands = [
        _cli(
            config_path,
            "aging",
            "--j",
            str(config.ancestor_j_path),
            "--output-dir",
            str(ancestor_dir),
            "--label",
            "Aging ancestor",
            "--device",
            device,
        )
    ]
    for replicate in range(1, config.wt_candidates + 1):
        commands.append(
            _cli(
                config_path,
                "evolve-wt",
                "--replicate",
                str(replicate),
                "--output-dir",
                str(candidate_root / f"replicate_{replicate}"),
                "--device",
                device,
                "--characterize",
            )
        )
    commands.append(
        _cli(
            config_path,
            "compare-wt",
            "--ancestor-dir",
            str(ancestor_dir),
            *[
                item
                for replicate in range(1, config.wt_candidates + 1)
                for item in (
                    "--candidate-dir",
                    str(candidate_root / f"replicate_{replicate}" / "aging"),
                )
            ],
            "--output-dir",
            str(output_root / "wt_selection"),
        )
    )
    return commands


def tbl_commands(
    config_path: Path,
    output_root: Path,
    selected_wt_j: Path,
    device: str,
) -> list[list[str]]:
    config = load_config(config_path)
    commands: list[list[str]] = []
    for ta_hours in config.tbl_ta_hours:
        ta_label = f"{ta_hours:g}"
        for replicate in range(1, config.tbl_replicates + 1):
            commands.append(
                _cli(
                    config_path,
                    "evolve-tbl",
                    "--ancestor-j",
                    str(selected_wt_j),
                    "--ta-hours",
                    ta_label,
                    "--replicate",
                    str(replicate),
                    "--output-dir",
                    str(
                        output_root
                        / "tbl"
                        / f"ta_{ta_label}h"
                        / f"replicate_{replicate}"
                    ),
                    "--device",
                    device,
                    "--characterize",
                )
            )
    commands.append(
        _cli(
            config_path,
            "analyze-tbl",
            "--tbl-dir",
            str(output_root / "tbl"),
            "--wt-aging-dir",
            str(selected_wt_j.parent / "aging"),
            "--output-dir",
            str(output_root / "tbl_analysis"),
        )
    )
    return commands


def _run(commands: list[list[str]], *, dry_run: bool, output_root: Path) -> None:
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", str(output_root / ".matplotlib"))
    for command in commands:
        print("$", shlex.join(command), flush=True)
        if not dry_run:
            subprocess.run(command, check=True, env=environment)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/paper.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/paper"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running them"
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)
    subparsers.add_parser("wt", help="assay the ancestor and evolve three WT candidates")
    tbl = subparsers.add_parser("tbl", help="evolve TBL1--8 from a selected WT")
    tbl.add_argument("--wt-j", type=Path, required=True, help="selected dominant_J.npy")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = args.config.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if args.stage == "wt":
        commands = wt_commands(config_path, output_root, args.device)
    else:
        selected_wt_j = args.wt_j.expanduser().resolve()
        if not args.dry_run and not selected_wt_j.is_file():
            raise FileNotFoundError(selected_wt_j)
        commands = tbl_commands(
            config_path, output_root, selected_wt_j, args.device
        )
    _run(commands, dry_run=args.dry_run, output_root=output_root)
    if args.stage == "wt":
        print(
            "\nStop here and inspect outputs/paper/wt_selection. "
            "Run the tbl stage only after selecting one candidate."
        )


if __name__ == "__main__":
    main()
