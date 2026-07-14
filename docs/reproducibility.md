# Reproducibility specification

## Scope

The repository reproduces the RCCN simulations and computational analyses. It
does not reproduce experimental culture, microscopy, survival, or Keio-mutant
panels.

## Time and dynamics

The public unit is hours. The paper manifest fixes 20 synchronous RCCN updates
per hour, so the training starvation duration `T_w=10 h` is 200 updates and
`T_antb=1,...,8 h` is 20,...,160 updates.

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
4. Grow to a carrying capacity of 50,000 with growth rate 0.2.
5. Draw mutations with probability `5 / (50000 - 1000)` per new cell.
6. Mutate one randomly selected row or column, renormalize `J`, and zero its
   diagonal.
7. Preserve the supplied growth-count convention that adds starting cells to
   the reported final genotype counts.
8. Select the dominant connection matrix from final pre-bottleneck counts,
   then sample the next 1,000-cell bottleneck.

These conventions are tested rather than silently corrected.

## Randomness and checkpoints

The root seed is 20260714. Stage, replicate, antibiotic duration, and assay
labels derive deterministic 32-bit seeds. WT candidates share the same
per-`T_w` initial-spin seeds during characterization, enabling fair comparison
without coupling their evolution histories.

Every cycle atomically replaces `checkpoint.pkl` after saving the NumPy random
state, compact mutation lineage, population, counts, and history. A resumed run
validates seed, time conversion, `T_w`, `T_antb`, and requested cycle count
before continuing.

## Exact versus statistical reproduction

Given the locked environment, same backend, inputs, command, and uninterrupted
or checkpoint-resumed random stream, a run is intended to be exactly
repeatable. CPU and CUDA floating-point execution can differ, so independently
rerun evolutionary outcomes should also be evaluated statistically across the
declared replicates. Raw lag-step arrays are retained in each run directory for
auditing and re-analysis.
