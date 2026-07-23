# Reproducibility specification

## Scope

The repository reproduces the RCCN simulations and computational analyses. It
does not reproduce experimental culture, microscopy, survival, or Keio-mutant
panels.

## Time and dynamics

The public unit is hours. The default manifest fixes 15 synchronous RCCN
updates per hour, so the training starvation duration `T_w=12 h` is 180
updates and `T_antb=1,...,8 h` is 15,...,120 updates.

The growth rate is also specified in physical units: `2.0 h^-1`. The
configuration loader derives the simulation value as
`growth_rate_per_step = 2.0 / 15`. Both values are written to each run's
metadata, avoiding an implicit change in physical growth when the time
conversion changes.

Each lag realization uses 2,000 equilibration updates, the specified positive
field during starvation, and at most 4,000 recovery updates. Recovery is the
first time the mean of the per-loop magnetizations is at or below zero. The
check occurs before the dynamics update and only when `t > lag_start`, matching
the supplied kernel's boundary convention.

## Evolution semantics

The implementation preserves the supplied code's behavior except for the
documented inclusive antibiotic lower-bound correction:

1. Sample one lag per member of the 1,000-cell bottleneck population.
2. For positive `T_antb`, kill cells with the left-closed condition
   `0 <= lag_steps < T_antb_steps`. Thus zero-lag cells are killed;
   `T_antb=0` performs no killing.
3. If that condition would kill every cell, retain the longest-lag 5%.
4. Grow to a carrying capacity of 50,000 with growth rate `2/15` per RCCN
   step (`2.0 h^-1`).
5. Draw mutations with probability `5 / (50000 - 1000)` per new cell.
6. Mutate one randomly selected row or column, renormalize `J`, and zero its
   diagonal.
7. Preserve the supplied growth-count convention that adds starting cells to
   the reported final genotype counts.
8. Select the dominant connection matrix from final pre-bottleneck counts,
   then sample the next 1,000-cell bottleneck.

These conventions are tested rather than silently corrected.

## Randomness and checkpoints

The root seed is 20260722. Stage, replicate, antibiotic duration, and assay
labels derive deterministic 32-bit seeds. WT candidates share the same
per-`T_w` initial-spin seeds during characterization, enabling fair comparison
without coupling their evolution histories.

Every cycle atomically replaces `checkpoint.pkl` after saving the NumPy random
state, compact mutation lineage, population, counts, and history. A resumed run
validates seed, time conversion, `T_w`, `T_antb`, physical growth rate, and
requested cycle count before continuing.

## Frozen example matrices

The default aging input is AA_3 (formerly generated candidate 17). The bundled
non-aging reference is the exact dominant matrix from WT lineage 3 at
generation 70 under the default condition. It was selected in the completed
`wt_tbl_transient_param_search_20260720` experiment and then used as the source
for the AA_3 duration panel. Their full SHA-256 digests and source fields are
stored in `data/manifest.json`; `rccn-evolution verify` checks both matrices
before any configured command runs.

## Exact versus statistical reproduction

Given the locked environment, same backend, inputs, command, and uninterrupted
or checkpoint-resumed random stream, a run is intended to be exactly
repeatable. CPU and CUDA floating-point execution can differ, so independently
rerun evolutionary outcomes should also be evaluated statistically across the
declared replicates. Raw lag-step arrays are retained in each run directory for
auditing and re-analysis.
