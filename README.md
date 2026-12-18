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
- The corresponding aging connection matrix used as the ancestor.
- A manifest freezing the paper protocol at 20 RCCN steps per hour.
- The supplied synchronous lag kernel and serial-dilution evolution semantics,
  refactored into a checkpointed command-line workflow.
- Golden and differential tests for lag dynamics, growth, killing, mutation,
  input checksums, and the complete workflow command matrix.
- An example that first evolves three no-antibiotic RCCN-WT candidates,
  deliberately pauses for manual selection, and then evolves RCCN-TBL1-8.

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

For paper-scale simulations we recommend an NVIDIA GPU with CUDA support.
The `--device cuda` option requires an available CUDA device.

### Tested system and typical times

We tested the CPU demo on macOS 26.2 (Apple M1 Pro, 16 GB RAM) with
Python 3.11.14 and uv 0.9.13. The full dependency versions are pinned in
[uv.lock](uv.lock). No special hardware is needed for the demo.

- **Installation.** With Python and uv already installed, the successful
  `uv sync --extra dev --frozen` run took 12 seconds, including downloads
  of the six remaining packages after a network timeout. With all packages
  cached, installation into a new environment took 0.4 seconds (median of
  three runs). First-time installation depends on connection speed.
- **Demo.** The `smoke` command took 19 seconds on first use and 1-2 seconds
  on repeat runs. It generates a small synthetic network, prints
  `"status": "complete"` on success and writes `history.csv`, `complete.json`
  and other outputs to `outputs/smoke/`. The `--fresh` option clears that
  directory before each run.

### Using your own inputs

The software accepts network arrays only. To use
your own compatible arrays, copy `config/paper.json` to `config/custom.json`.
In the copy, set `inputs.topology` and `inputs.ancestor_j` to the paths of
your NumPy files relative to the repository root. Set `inputs.topology_sha256`
and `inputs.ancestor_j_sha256` to their respective SHA-256 hashes. See
[data/README.md](data/README.md) for the required dimensions.

Run `uv run rccn-evolution --config config/custom.json verify` to check the
files. Use the same `--config config/custom.json` option before the subcommand
for runs with those inputs. The self-contained demo always generates its own
inputs.

## Paper protocol

[`config/paper.json`](config/paper.json) is the single scientific manifest.
Its principal settings are:

| Parameter | Value |
|---|---:|
| Time conversion | 20 RCCN steps/hour |
| Equilibration / maximum relaxation | 2,000 / 4,000 steps |
| Training starvation, `T_w` | 10 h = 200 steps |
| Antibiotic durations, `T_antb` | 1-8 h = 20-160 steps |
| Bottleneck / carrying capacity | 1,000 / 50,000 cells |
| Growth rate | 0.2 per growth step |
| Mutation probability | `5 / (50000 - 1000)` per new cell |
| Evolution length | 200 cycles |
| Aging assay | 2,000 realizations at `T_w` = 2, 5, 8, 10, 12, 15, 20 h |

The lag time is the first recovery-time mean-loop-magnetization crossing at or
below zero. Antibiotic killing uses the supplied strict interval
`0 < lag_steps < T_antb_steps`; `T_antb=0` disables killing. The supplied 5%
survival floor is applied only if the interval would kill the entire
population. See [reproducibility details](docs/reproducibility.md).

## Reproduce the WT to TBL workflow

First inspect the complete command sequence without computing:

```bash
uv run python examples/evolve_wt_then_tbls.py --dry-run wt
```

Then assay the aging ancestor and evolve three RCCN-WT candidates at
`T_w=10 h`, `T_antb=0`:

```bash
uv run python examples/evolve_wt_then_tbls.py --device cuda wt
```

This writes candidate-specific 1-CDFs, a common `T_w=10 h` comparison, p90
aging fits, and `outputs/paper/wt_selection/selection_required.json`. **Stop
and choose a candidate manually.** The workflow never chooses a WT silently.

After selection, evolve three replicates for each `T_antb=1,...,8 h`:

```bash
uv run python examples/evolve_wt_then_tbls.py --device cuda tbl \
  --wt-j outputs/paper/wt_candidates/replicate_2/dominant_J.npy
```

Replace `replicate_2` with the selected candidate. The 24 runs are independent
and may be distributed as a job array; the example executes them sequentially
for portability. Re-running any command resumes from the last atomic
`checkpoint.pkl`.

On an RTX 2080 Ti, one 200-cycle evolution task is typically on the order of
10-20 minutes. The complete grid is therefore intended for a multi-GPU cluster
rather than a laptop. Actual timing depends on the evolving genotype mixture.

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
config/paper.json                 frozen paper experiment
data/                             canonical topology and aging ancestor J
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
