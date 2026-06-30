# RCCN Evolution

Python code for Randomly Connected Cycles Network (RCCN) lag-time simulations and
serial-dilution evolution. This repository accompanies the in-silico evolution
experiments described in:

> Adaptive Fragility: Evolution of Antibiotic Tolerance by Regulatory Network Disruption

The package provides:

- RCCN topology generation, connection-matrix generation, and lag-time assays.
- NumPy and Torch implementations of the RCCN simulator.
- A batched Torch path for one genotype matrix per realization, used by the
  evolution loop.
- A serial-dilution evolution model with optional antibiotic killing.
- Scripts for ancestor aging curves, replicate evolution runs, and post-hoc lag
  characterization.

## Installation

Use Python 3.10 or newer. A minimal CPU install is:

```bash
python -m pip install -e .
```

For development and tests:

```bash
python -m pip install -e ".[dev]"
pytest
```

For GPU acceleration, install PyTorch for your CUDA/ROCm/MPS environment, then:

```bash
python -m pip install -e ".[gpu]"
```

The Torch backend is selected automatically when an accelerator is available, or
explicitly with:

```python
from rccn_evolution import RCCNParameters

params = RCCNParameters(T_w=200, backend="torch", device="cuda")
```

## Quick Start

Run a small laptop-scale evolution example:

```bash
python examples/run_small_evolution.py
```

This writes ignored demonstration outputs under `examples/out/`.

## Core Concepts

An RCCN genotype is a connection matrix `J` over loop connectors. A lag-time
assay:

1. Samples random spin initial conditions.
2. Equilibrates the RCCN without stress.
3. Applies a homogeneous stress field for duration `T_w`.
4. Removes the field and records recovery lag as the first post-stress time at
   which mean loop magnetization crosses zero.

Evolution proceeds by repeated serial-dilution cycles:

1. Simulate lag times for the current bottleneck population.
2. Apply antibiotic killing if `antibiotic_duration` is set.
3. Grow survivors to carrying capacity.
4. Generate mutants during growth.
5. Resample the next bottleneck population.

## Main APIs

```python
import numpy as np
from rccn_evolution import (
    EvolutionConfig,
    RCCNParameters,
    create_connection_matrix,
    gen_topology,
    run_evolution,
    simulate_lag_times,
)

rng = np.random.default_rng(1)
topology = gen_topology(n_spins=160, L_max=40, rng=rng)
J = create_connection_matrix(topology, rng=rng)

params = RCCNParameters(T_w=40, equilibration_time=150, relaxation_time=250)
lags = simulate_lag_times(J, topology, n_realizations=128, params=params, rng=rng)

config = EvolutionConfig(
    bottleneck_size=80,
    carrying_capacity=800,
    growth_rate=0.2,
    mutation_rate=0.02,
    n_cycles=8,
    antibiotic_duration=35,
)
result = run_evolution(J, topology, config, params, rng=rng)
```

## Reproducing Larger Runs

The included `data/topology_1.npy` contains the 345-loop, 16,384-spin topology
used by the RCCN evolution bundle.

Generate ancestor aging curves:

```bash
python scripts/generate_ancestor_aging.py \
  --topology data/topology_1.npy \
  --out-dir outputs/ancestor_aging \
  --n-ancestors 10 \
  --n-realizations 2000 \
  --t-ws 20,63,200,632,2000 \
  --backend torch \
  --device cuda
```

Run one evolution replicate:

```bash
python scripts/run_evolution_replicate.py \
  --ancestor-j outputs/ancestor_aging/J_matrices/ancestor_J_00.npy \
  --topology data/topology_1.npy \
  --out-dir outputs/evolution_rep0 \
  --seed 2026062500 \
  --n-cycles 200 \
  --T-a 0 \
  --T-2 200 \
  --backend torch \
  --device cuda
```

Characterize ancestor and evolved lag distributions:

```bash
python scripts/characterize_evolved_lags.py \
  --ancestor-j outputs/ancestor_aging/J_matrices/ancestor_J_00.npy \
  --topology data/topology_1.npy \
  --out-dir outputs/evolved_lag_characterization \
  --t-ws 20,63,200,632,2000 \
  --n-realizations 2000 \
  --tail-t-w 200 \
  --tail-realizations 50000 \
  --evolved rep0=outputs/evolution_rep0/dominant_J.npy \
  --backend torch \
  --device cuda
```

All `outputs/` files are intentionally ignored by git. Store publication output
artifacts separately or archive them in an external data repository.

See [docs/reproducibility.md](docs/reproducibility.md) for a compact checklist
of metadata and artifacts to archive with paper-scale results.

## Runtime Probe

Estimate backend throughput on the current machine:

```bash
python scripts/runtime_probe.py \
  --backend torch \
  --device cuda \
  --n-realizations 200 \
  --repeats 3
```

The probe prints JSON-lines environment and timing records. It is a rough
scaling estimate; full evolution runtime also depends on lag distributions and
growth/mutation dynamics.

## Tests

Run the portable tests with:

```bash
pytest
```

The legacy kernel equivalence tests compare against an external copy of the
original RCCN script and are skipped by default. To enable them:

```bash
RCCN_OLD_SIM_PATH=/path/to/RCCN_sim.py pytest tests/test_batched_against_old.py
```

The runtime comparison is opt-in:

```bash
RCCN_BENCH=1 pytest tests/test_batched_against_old.py::test_batched_kernel_runtime_is_at_least_as_fast_as_old_code
```

## Repository Layout

```text
src/rccn_evolution/rccn.py       RCCN topology, dynamics, and lag simulation
src/rccn_evolution/evolution.py  Serial-dilution evolution model
examples/run_small_evolution.py  Minimal runnable example
scripts/                         Reproduction and analysis scripts
data/topology_1.npy              Included paper-scale topology
tests/                           Portable tests plus opt-in legacy comparisons
```

## Release Notes

This repository is intended to be code-first: generated arrays, figures, and
logs live outside version control. For a publication release, tag the exact
commit used for the archived outputs and record the command lines and random
seeds used to produce them.
