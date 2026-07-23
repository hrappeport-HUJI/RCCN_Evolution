# Canonical RCCN inputs

This directory contains the topology and three frozen, checksum-verified
connection matrices:

- `topology_1.npy`: lengths of the 345 cycles, totaling 16,384 spins.
- `aa3_aging_ancestor.npy`: the AA_3 aging ancestor used by the default
  non-aging WT/TBL example.
- `aa3_wt70_nonaging.npy`: the exact non-aging WT70 matrix selected from AA_3
  and used as the default source for TBL1--8 evolution.
- `topology_1_J_1.npy`: the originally supplied aging ancestor (AA_1), retained
  for provenance and backwards comparison.

Their checksums and structural metadata are frozen in `manifest.json` and
`config/paper.json`. Run `rccn-evolution verify` before computation; the
command refuses to proceed if a configured input differs.

The AA_3 and WT70 matrices are byte-for-byte copies from the completed
experiments named in the manifest. WT70 is lineage 3 at generation 70 under
`T_w=12 h`, growth `2.0 h^-1`, and 15 RCCN steps/hour; it is supplied so the
TBL example begins from a known non-aging source rather than silently selecting
a favorable new WT.

Copyright (c) 2026 Hagai Rappeport. These canonical data files and their
metadata are licensed under CC BY 4.0; see `../LICENSES/README.md`.
