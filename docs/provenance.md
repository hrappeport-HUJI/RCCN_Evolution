# Code provenance

The scientific behavior in this release comes from the code supplied with the
manuscript, not from the earlier public repository refactor.

| Supplied component | Publication module | Treatment |
|---|---|---|
| `RCCN_sim.py` / missing `gloop_net_sim` dependency | `kernel.py` | Matching synchronous Torch implementation; fixed golden lag vector tests the original boundary behavior. |
| `ltee.py` growth, mutation, and sampling helpers | `evolution.py` | Preserved, including growth-count reporting and random-number order. |
| `ltee_RCCN.py` experiment driver | `cli.py` and `examples/evolve_wt_then_tbls.py` | Personal paths and implicit cluster state replaced by explicit paths, a manifest, deterministic seeds, metadata, and checkpoints. |
| `exp_log.py` / `util.py` analysis helpers | `analysis.py` | Paper-relevant aging, 1-CDF, percentile, confidence-interval, and aggregate plots collected behind portable commands. |

Packaging changes are intentional but do not alter the frozen model:

- hours are accepted at the interface and converted by the manifest;
- input checksums are verified before computation;
- CPU and CUDA devices are explicit;
- a checkpoint is written after each cycle;
- seeds are label-derived instead of relying on process launch order;
- run metadata records all scientific and software parameters;
- author-machine paths, implicit `git pull`, runtime probes, unused topologies,
  exploratory matrices, and generated run dumps are excluded.

The total-extinction survival floor, zero-crossing lag, right-open antibiotic
boundary, and legacy growth counts are declared in `config/paper.json`,
documented, and covered by tests. The antibiotic lower boundary is an explicit
correction: zero-lag cells are exposed and killed (`0 <= lag < T_antb`) rather
than surviving under the supplied script's strict-open condition.
