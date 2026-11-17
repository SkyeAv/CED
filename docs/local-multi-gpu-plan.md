# Multi-GPU training: known gaps and the fix order

Status: updated 2026-11-17. Single-GPU training is the production path and is now correct and
resumable. `train_local` **refuses** a distributed launch outright rather than silently training
independent models, so items 1 and 2 remain the gate on re-enabling multi-rank.

Do not re-enable multi-rank training until items 1 and 2 are done. The failure is silent: every
rank trains an independent model on a disjoint slice of batches, only rank 0 saves, and the
reported loss is summed across all ranks, so the logs look healthy.

## Evidence

- `ced.model.training.train_step` ends with `loss.backward()`, `clip_grad_norm_(..., 10)` and
  `optimizer.step()`, then returns `float(loss.detach())`. There is no seam between backward and
  step in which to all-reduce.
- `RelationalAutoencoder` defines no `forward()`, and nothing in `training.py` calls `model(...)`.
  `DistributedDataParallel` synchronises through forward hooks, so wrapping it registers nothing.
- `local_training._reduce_gradients` is defined and never called (verified by grep). It is kept
  only because it is the missing piece; the refusal in `train_local` cites it.

## Done since this plan was written

- Item 3 (OOM handling): `train_local` now delegates to `train_batches`, which retries a CUDA OOM
  by thinning message-passing edges and counts the thinned batches in `reductions`. The duplicate
  loop that had dropped this is deleted.
- Item 4 (partially): periodic resumable checkpoints via `checkpoint_every` (default 500 batches,
  about 11 minutes at production rate). A validation-metric hook for REQ-MODEL-5 selection is still
  missing, so hyperparameter selection is not yet supported.
- Item 5 (provenance): `metrics.json` now records `text_store`, `device`, `threads`,
  `auxiliary_weight`, `attribute_weight`, `world_size` and `resumed`. `prepare_run_directory` still
  hashes the Modal config into the run identity; that is unchanged.
- Run format: local runs now write `checkpoint.pt` + `checkpoint.sha256` + `checkpoint.json` with
  `config_hash`, the layout `modal_plan.validate_checkpoint` requires. The previous local writer
  emitted only `checkpoint.pt` with a `config_sha256` key. Note this was **not** blocking
  deliverables A/B: `analysis.pipeline._binding` hashes `checkpoint.pt` directly and never calls
  `validate_checkpoint`. It mattered only for the Modal artifact-recovery paths.

## Throughput: where the time actually goes

Measured on the production dataset (66,346 train batches, 4,096 nodes, ~26k edges per batch),
per-phase medians over 12 batches on one P100 with `device_fp16` and `auxiliary_weight=0`:

| phase | median s |
| --- | --- |
| load | 0.0096 |
| mask | 0.0016 |
| node_features | 0.0187 |
| statement_features | 0.0267 |
| encoder | 0.2814 |
| decode | 0.0035 |
| backward | 1.0161 |
| `clip_grad_norm_(model.parameters())` | 1.1263 |
| `optimizer.step()` | 0.0139 |

The dense text store is **not** the bottleneck: load plus both feature gathers total 0.055 s of
2.48 s. Optimising store placement bought nothing end-to-end, which earlier profiling of an
isolated `index_select` (4 ms device versus 329 ms host) wrongly suggested it would.

Fixed, with measured effect (2,782 -> 1,135.8 ms/batch, 2.45x):

- `clip_grad_norm_` walked 543,248 parameter tensors when only 4,230 are trainable and 1,301 hold
  gradients, because `AuxiliaryAttributeDecoder` builds one `nn.Linear` per categorical field
  (`modules=271,648`). Clipping the optimizer's own parameters instead costs 0.0130 s and is
  bit-identical: entries with `grad is None` contribute nothing to the norm and are never updated.
- At `auxiliary_weight=0` the attribute decoder is parked in host memory (it receives no gradient,
  so AdamW never touches it). Peak allocation fell 15.50 -> 13.35 GiB.
- `FeatureIndex` is skipped at zero auxiliary weight; it cost 24.7 s to build and ~1.1 GiB of VRAM
  on a run that never read it.
- The attribute decoder is now never sent to the accelerator at all. Placing it on the GPU and then
  moving it back still counts toward peak memory, because `max_memory_allocated` records the
  high-water mark: measured 15,917 MiB transient against 14,415 MiB steady on a 16,384 MiB card.
  `train_batches` now places submodules individually instead of calling `model.to(device)`.
- Reported throughput is training-only. `ms_per_batch` used to divide total wall clock by batch
  count, folding ~275 s of model construction and store loading into a 45 s training measurement on
  a 40-batch run: it reported 7,991 ms/batch against a true 1,135.8. `train_batches` now returns
  `train_seconds`, and `metrics.json` carries `train_seconds` and `setup_seconds` separately. A
  resumed run carries prior training time forward so the rate stays cumulative like the loss.
- Beware `max_memory_allocated` as a fit criterion. It reports PyTorch-allocated bytes only, so it
  read 13.35 GiB while nvidia-smi showed 15,917 MiB for the same run; the difference is CUDA context
  plus reserved-but-unallocated caching-allocator blocks. Judge headroom against nvidia-smi.

Still open, and the dominant remaining cost:

- `projections_per_forward=4170`. `RelationalAttentionEncoder` instantiates 695 edge-type-specific
  `nn.Linear(32,32)` modules per projection per layer, so forward is 0.28 s and backward 1.02 s of
  almost pure kernel-launch and autograd-node overhead on a 2.79M-parameter model. Batching these
  into one grouped matmul is the single largest remaining win and should cut the step to a few
  hundred milliseconds. It needs the bit-exactness tests in `tests/test_training_equivalence.py`
  revisited, since fused accumulation will not be bitwise identical to 695 separate accumulations.

## Fix order

1. Split `train_step` into `forward_backward(...) -> float` (populates gradients, does not step)
   and `apply_step(model, optimizer)` (clip, step, zero). Keep `train_step` as their composition so
   the single-process path stays bit-identical and the existing tests keep passing.
2. Insert `all_reduce(SUM) / world_size` over `p.grad` between the two, and add a test that hashes
   every rank's parameters after N steps and asserts they are identical. Verification must be
   mechanical; arguing that replicas "stay in lockstep because they share a seed" is how this bug
   survived review.
3. Batch the 695 per-edge-type projections into one grouped matmul (see above). Largest remaining
   throughput win, and independent of items 1-2.
4. Add a validation-metric hook. REQ-MODEL-5 requires exact filtered `ced_family.hits@10` over the
   complete clinical-group cohort, selected on validation only.
5. Re-select the learning rate on validation before any 5-seed run. Averaging gradients over N ranks
   makes the effective batch N times larger; `DEFAULT_LEARNING_RATE = 1e-3` was chosen for the
   single-process batch, so multi-GPU runs are not comparable to single-GPU ones until this is done.

## Separate, cheaper wins found along the way

- `validate_checksums` in `src/ced/kg/audit.py` is a serial loop over every file. The production
  dataset has 995,372 entries, so it costs about 7 minutes of single-core work before any GPU
  starts -- measured 115 s of the 497 s total for a 40-batch smoke run. Parallelise it, and add a
  flag to skip re-validation for a dataset already verified this session.
- `.venv-gpu` must live outside the checkout. `pyproject.toml` extends ruff's exclude with `.ced`
  and `.venv` only, so an in-checkout venv makes `ruff check .` report errors inside
  `activate_this.py`. The GPU venv is at `/local_raid1/sgoetz/.ced-venv-gpu`.
- Dense text store row count: the production manifest declares `features.dense.rows = 14,767,841`
  while its 39 parts sum to 2,493,102. Training is unaffected -- the resident matrix is sized from
  the parts, and 2,493,102 x 2560 x fp16 = 12.76 GiB matches the observed 12,751 MiB exactly -- but
  the declared field is wrong by 5.9x and should not be trusted by any future caller.

## Environment facts, verified

- 4x Tesla P100-PCIE-16GB, compute capability 6.0, 16270 MiB free each, no NVLink.
- `torch==2.8.0+cu126` works (`arch_list` includes `sm_60`, NCCL 2.27.3). `torch 2.11.0+cu128` and
  nixpkgs torch 2.15 do not; they fail with `cudaErrorNoKernelImageForDevice`.
- Build the venv from the lockfile, then swap only torch. Installing dependencies ad hoc pulls
  duckdb 2.0.0, which removed `fetch_record_batch` and breaks 66 tests.
- 80 CPUs, 2 NUMA nodes. Intra-op threads peak near 16 per process and regress hard above 32
  (measured 0.33 s/batch at 16 threads versus 1.86 s at 80).
- Export `LANG=C.UTF-8` before pytest. `tablassert` opens YAML without an explicit encoding and the
  GeneReviews table contains a UTF-8 Turkish `ş`; under a non-UTF-8 locale it fails with
  `ReaderError: unacceptable character #x009f`.
- Host-resident text stores (`host_fp32`, `host_fp16`) require the host-side row mirror in
  `SemanticFeatureProvider`. `text_rows` is a registered buffer, so `build_model(...).to(cuda)`
  moves it while `_text_vectors` stays in host memory, and indexing a CPU tensor with CUDA indices
  raises. This made every host-store GPU run fail on its first batch, including the Modal path.
