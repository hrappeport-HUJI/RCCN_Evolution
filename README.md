# RCCN Evolution

Reproducible code and canonical inputs for the Randomly Connected Cycles
Network (RCCN) simulations in:

> **Adaptive Fragility: Evolution of Antibiotic Tolerance by Regulatory
> Network Disruption**<br>
> Hagai Rappeport, Ben Havshush, Mor Nitzan, and Nathalie Q. Balaban (2026)

This repository implements the computational RCCN part of the paper. It does
not contain the experimental bacterial datasets.

![Model and experimental workflow from Figure 2](docs/figures/model_workflow.png)

*Figure 2 overview. This repository implements the theoretical RCCN evolution
shown in panels A-C and G-H; the experimental panels are outside its scope.*

## What is included

- The 345-loop, 16,384-spin topology used in the simulations.
- The AA_3 aging ancestor and the exact WT70 non-aging reference matrix used in
  the duration experiment, with SHA-256 provenance.
- A manifest freezing the example protocol at 15 RCCN steps per hour.
- The supplied synchronous lag kernel and serial-dilution evolution semantics,
  refactored into a checkpointed command-line workflow.
- Golden and differential tests for lag dynamics, growth, killing, mutation,
  input checksums, and the complete workflow command matrix.
- An example that evolves no-antibiotic RCCN-WT candidates and five independent
  RCCN-TBL1--8 lineages from the verified non-aging WT70 reference.

Generated checkpoints, populations, lag arrays, and plots are intentionally
not tracked. Each run records its inputs, seed, software environment, time
conversion, and both hour- and step-valued parameters in its output metadata.

## Installation

The reference environment is Python 3.11 with NumPy 1.26.4, SciPy 1.12.0,
Matplotlib 3.8.4, and Torch 2.6.0. [`uv`](https://docs.astral.sh/uv/) gives the
most reproducible installation:

```bash
uv sync --extra dev --frozen
uv run rccn-evolution verify
uv run pytest -q
uv run rccn-evolution smoke --device cpu --fresh --output-dir outputs/smoke
```

The smoke run is small enough for a CPU. Paper-scale evolution should use an
NVIDIA GPU and `--device cuda`; requesting CUDA fails explicitly if CUDA is not
available.

## Default AA_3/WT70 protocol

[`config/paper.json`](config/paper.json) is the single scientific manifest.
Its principal settings are:

| Parameter | Value |
|---|---:|
| Aging ancestor | AA_3 |
| Included non-aging reference | AA_3 WT lineage 3, generation 70 |
| Time conversion | 15 RCCN steps/hour |
| Equilibration / maximum relaxation | 2,000 / 4,000 steps |
| Training starvation, `T_w` | 12 h = 180 steps |
| Antibiotic durations, `T_antb` | 1-8 h = 15-120 steps |
| Bottleneck / carrying capacity | 1,000 / 50,000 cells |
| Growth rate | 2.0 per hour = 2/15 per growth step |
| Mutation probability | `5 / (50000 - 1000)` per new cell |
| Evolution length | WT: 70 cycles; TBL: 100 cycles |
| TBL replicates | 5 per duration |
| Aging assay | 500 realizations at `T_w` = 1, 2, 4, ..., 24 h |

The lag time is the first recovery-time mean-loop-magnetization crossing at or
below zero. Antibiotic killing uses the left-closed interval
`0 <= lag_steps < T_antb_steps`; `T_antb=0` disables killing. The supplied 5%
survival floor is applied only if the interval would kill the entire
population. See [reproducibility details](docs/reproducibility.md).

All public duration and growth-rate settings are in physical units. The
implementation converts hours to RCCN steps and computes
`growth_rate_per_step = growth_rate_per_hour / steps_per_hour`; output metadata
records both values.

## Reproduce the WT to TBL workflow

First inspect the complete command sequence without computing:

```bash
uv run python examples/evolve_wt_then_tbls.py --dry-run wt
```

Then assay AA_3 and evolve three RCCN-WT candidates at `T_w=12 h`,
growth `2.0 h^-1`, and `T_antb=0`:

```bash
uv run python examples/evolve_wt_then_tbls.py --device cuda wt
```

This writes candidate-specific 1-CDFs, a common `T_w=12 h` comparison, p90
aging fits, and `outputs/paper/wt_selection/selection_required.json`. **Stop
and validate a candidate before using it as a non-aging WT.** The workflow
never silently labels a newly evolved matrix non-aging.

Evolve five independent lineages for each `T_antb=1,...,8 h` from the included
WT70 non-aging reference:

```bash
uv run python examples/evolve_wt_then_tbls.py --device cuda tbl
```

To use a different manually validated WT, pass
`--wt-j path/to/dominant_J.npy`. The 40 TBL runs are independent and may be
distributed as a job array; the example executes them sequentially for
portability. Re-running any command resumes from the last atomic
`checkpoint.pkl`.

Full-scale evolution should use an NVIDIA GPU. The 40 independent TBL runs are
intended for a multi-GPU cluster rather than sequential laptop execution;
actual timing depends on the evolving genotype mixture.

## Outputs

Each evolution directory contains:

- `metadata.json`: parameters, units, seed, provenance, and environment;
- `checkpoint.pkl`: compact resumable state, replaced after every cycle;
- `history.csv`: one record per completed cycle;
- `dominant_J.npy`: dominant pre-bottleneck connection matrix;
- `mutation_records.pkl`: exact mutation lineage needed for reconstruction;
- `final_population.npy`, `final_counts.csv`, and `complete.json`.

Characterization directories additionally contain all raw lag-step arrays,
summary tables, p90 fits and confidence intervals, and PNG/PDF plots.

## Repository map

```text
config/paper.json                 frozen AA_3/WT70 example experiment
data/                             topology, AA_3 ancestor, and non-aging WT70
src/rccn_evolution/kernel.py      synchronous RCCN lag dynamics
src/rccn_evolution/evolution.py   supplied serial-dilution evolution behavior
src/rccn_evolution/analysis.py    aging, candidate, and TBL analyses
src/rccn_evolution/cli.py         checkpointed command-line interface
examples/evolve_wt_then_tbls.py   complete two-stage example
tests/                            portable CPU validation suite
```

For the relationship to the originally supplied scripts and every intentional
packaging change, see [provenance](docs/provenance.md).

## Citation

Please cite the accompanying manuscript and this software release. GitHub can
format the repository citation from [`CITATION.cff`](CITATION.cff).

## License

Copyright (c) 2026 Hagai Rappeport. Source code, configuration, examples, and
tests are released under the [MIT License](LICENSE). Canonical data,
documentation, and the manuscript figure are released under
[CC BY 4.0](LICENSES/CC-BY-4.0.txt). See the complete
[license scope](LICENSES/README.md).
