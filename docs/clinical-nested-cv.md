# Nested masked-profile clinical evaluation

This CPU-only experiment compares the expanded query GNN (`graph`), base query-local scorer (`pair`), and a fixed blend of the expanded GNN and scorer (`combined`). It uses the frozen five non-test CV folds and the existing typed candidate catalog. This is exploratory development evidence, not a new independent test or a clinical recommendation. The consumed final test is not an input.

## Reproduce on wenceslaus

Use the existing read-only frozen artifact root and production control artifacts; do not fetch or rebuild the underlying graphs. Sync the source tree before starting and do not update it during a registered run. Run in a detached tmux session on wenceslaus. From the remote checkout:

```sh
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8 CED_DUCKDB_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1
export UV_OFFLINE=1
uv run --no-sync python scripts/run_clinical_nested_cv.py \
  --production .ced/production \
  --artifacts "$CED_FROZEN_ARTIFACTS" \
  --graphs .ced/production/us024-nested-graphs-v2 \
  --output .ced/production/us026-nested-cv-v2
uv run --no-sync python scripts/run_clinical_nested_cv.py --verify .ced/production/us026-nested-cv-v2
```

`CED_FROZEN_ARTIFACTS` contains the versioned snapshot, dataset and derived clinical-group index. The production directory contains the immutable non-test controls, cached text vectors and registered candidate catalog. The graph directory must match `src/ced/config/clinical-nested-cv-v1.yaml`. Use a fresh output directory. To resume an interrupted run, add `--resume` to the same arguments with unchanged code, config and artifact paths.

`registration.json` binds the inputs, partitions and code. `selection.json` binds the inner ranks and choices before any outer scoring. `oof.json` holds the exact ranks, including the 768 frozen controls. `report.json` contains outer metrics, paired group-cluster intervals, family-size-weighted results, coverage and the adoption gate. `implementation/` preserves source hashes; `--verify` replays selection and reports against the saved ranks without fitting or reading clinical statements.
