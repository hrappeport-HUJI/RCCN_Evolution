from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RCCNConfig:
    equilibration_steps: int
    relaxation_steps: int
    field_at_16384_spins: float
    spins_p: float


@dataclass(frozen=True)
class EvolutionConfig:
    train_tw_hours: float
    bottleneck_size: int
    carrying_capacity: int
    growth_rate_per_hour: float
    average_mutations_per_cycle: float
    wt_cycles: int
    tbl_cycles: int
    antibiotic_survival_floor: float

    @property
    def mutation_rate(self) -> float:
        return self.average_mutations_per_cycle / (
            self.carrying_capacity - self.bottleneck_size
        )


@dataclass(frozen=True)
class AgingAssayConfig:
    tw_hours: tuple[float, ...]
    n_realizations: int
    bootstrap_replicates: int


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    root: Path
    raw: dict[str, Any]
    root_seed: int
    steps_per_hour: int
    topology_path: Path
    aging_ancestor_j_path: Path
    nonaging_wt_j_path: Path
    topology_sha256: str
    aging_ancestor_j_sha256: str
    nonaging_wt_j_sha256: str
    rccn: RCCNConfig
    evolution: EvolutionConfig
    aging_assay: AgingAssayConfig
    wt_candidates: int
    tbl_ta_hours: tuple[float, ...]
    tbl_replicates: int

    def hours_to_steps(self, hours: float) -> int:
        steps = hours * self.steps_per_hour
        rounded = round(steps)
        if not np.isclose(steps, rounded):
            raise ValueError(
                f"{hours} hours does not map to an integer number of RCCN steps "
                f"at {self.steps_per_hour} steps/hour"
            )
        return int(rounded)

    def steps_to_hours(self, steps: int | np.ndarray) -> float | np.ndarray:
        return np.asarray(steps) / self.steps_per_hour

    @property
    def growth_rate_per_step(self) -> float:
        """Convert the configured physical growth rate to one RCCN step."""

        return self.evolution.growth_rate_per_hour / self.steps_per_hour

    def verify_inputs(self) -> dict[str, Any]:
        topology_hash = sha256_file(self.topology_path)
        ancestor_hash = sha256_file(self.aging_ancestor_j_path)
        wt_hash = sha256_file(self.nonaging_wt_j_path)
        if topology_hash != self.topology_sha256:
            raise ValueError(f"topology checksum mismatch: {topology_hash}")
        if ancestor_hash != self.aging_ancestor_j_sha256:
            raise ValueError(f"ancestor J checksum mismatch: {ancestor_hash}")
        if wt_hash != self.nonaging_wt_j_sha256:
            raise ValueError(f"non-aging WT J checksum mismatch: {wt_hash}")

        topology = np.load(self.topology_path)
        ancestor_j = np.load(self.aging_ancestor_j_path)
        nonaging_wt_j = np.load(self.nonaging_wt_j_path)
        if topology.shape != (345,):
            raise ValueError(f"expected 345 loops, found {topology.shape}")
        if int(topology.sum()) != 16384:
            raise ValueError(f"expected 16384 spins, found {int(topology.sum())}")
        if ancestor_j.shape != (345, 345):
            raise ValueError(f"unexpected ancestor J shape {ancestor_j.shape}")
        if np.count_nonzero(np.diag(ancestor_j)):
            raise ValueError("ancestor J diagonal is not zero")
        if nonaging_wt_j.shape != (345, 345):
            raise ValueError(f"unexpected non-aging WT J shape {nonaging_wt_j.shape}")
        if np.count_nonzero(np.diag(nonaging_wt_j)):
            raise ValueError("non-aging WT J diagonal is not zero")

        return {
            "topology_sha256": topology_hash,
            "aging_ancestor_j_sha256": ancestor_hash,
            "nonaging_wt_j_sha256": wt_hash,
            "n_loops": len(topology),
            "n_spins": int(topology.sum()),
            "aging_ancestor_j_shape": list(ancestor_j.shape),
            "aging_ancestor_j_dtype": str(ancestor_j.dtype),
            "nonaging_wt_j_shape": list(nonaging_wt_j.shape),
            "nonaging_wt_j_dtype": str(nonaging_wt_j.dtype),
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path = "config/paper.json") -> ExperimentConfig:
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent.parent
    inputs = raw["inputs"]
    rccn = raw["rccn"]
    evolution = raw["evolution"]
    aging = raw["aging_assay"]
    tbl = raw["tbl"]
    return ExperimentConfig(
        path=path,
        root=root,
        raw=raw,
        root_seed=int(raw["root_seed"]),
        steps_per_hour=int(raw["steps_per_hour"]),
        topology_path=(root / inputs["topology"]).resolve(),
        aging_ancestor_j_path=(root / inputs["aging_ancestor_j"]).resolve(),
        nonaging_wt_j_path=(root / inputs["nonaging_wt_j"]).resolve(),
        topology_sha256=inputs["topology_sha256"],
        aging_ancestor_j_sha256=inputs["aging_ancestor_j_sha256"],
        nonaging_wt_j_sha256=inputs["nonaging_wt_j_sha256"],
        rccn=RCCNConfig(**rccn),
        evolution=EvolutionConfig(**evolution),
        aging_assay=AgingAssayConfig(
            tw_hours=tuple(float(x) for x in aging["tw_hours"]),
            n_realizations=int(aging["n_realizations"]),
            bootstrap_replicates=int(aging["bootstrap_replicates"]),
        ),
        wt_candidates=int(raw["wt_candidates"]),
        tbl_ta_hours=tuple(float(x) for x in tbl["ta_hours"]),
        tbl_replicates=int(tbl["replicates_per_condition"]),
    )
