# Canonical RCCN inputs

This directory contains exactly the two inputs needed to start the paper
workflow:

- `topology_1.npy`: lengths of the 345 cycles, totaling 16,384 spins.
- `topology_1_J_1.npy`: the 345 x 345 zero-diagonal connection matrix used as
  the aging ancestor.

Their checksums and structural metadata are frozen in `manifest.json` and
`config/paper.json`. Run `rccn-evolution verify` before computation; the
command refuses to proceed if either file differs.

The aging ancestor is an input, not an output selected after seeing the new
runs. Under the canonical assay it has a positive starvation-duration
dependence in the p90 lag statistic.

Copyright (c) 2026 Hagai Rappeport. These canonical data files and their
metadata are licensed under CC BY 4.0; see `../LICENSES/README.md`.
