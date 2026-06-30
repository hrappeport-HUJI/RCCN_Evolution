# Reproducibility

This repository keeps code and small static inputs in git. Generated simulation
outputs are intentionally ignored because paper-scale runs create large arrays,
logs, and figures.

For each released result, archive:

- The git commit hash.
- The Python version and package versions.
- The command line.
- The random seed.
- The input topology and ancestor/evolved `J` matrices.
- The output metadata JSON written by the script.

## Suggested Workflow

1. Install the package:

   ```bash
   python -m pip install -e ".[gpu]"
   ```

2. Run a small smoke test:

   ```bash
   pytest
   python examples/run_small_evolution.py
   ```

3. Generate ancestors and aging curves:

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

4. Run each evolution replicate with an explicit seed:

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

5. Characterize evolved lag distributions:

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

## Notes On Determinism

The code uses NumPy random generators seeded by the caller. GPU arithmetic and
library versions can still affect exact runtime and, in rare tie cases, exact
trajectories. For exact archival reproducibility, preserve the generated `J`
matrices and lag arrays along with the command metadata.
