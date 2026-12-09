# Unseen candidate experiments

These masked-profile experiments reuse non-test grouped CV. They do not modify the frozen models,
reopen the consumed final test, or establish independent generalization. An unseen candidate is in
its fixed catalog but has no positive reference label in that partition. This is not cold-group CV.

## Diagnose the original scorers

Run on wenceslaus in a detached tmux session, with the synced source tree and the original US-024
and US-026 artifacts. Do not sync during a run. Select a fresh output directory.

```sh
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8 CED_DUCKDB_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1
export UV_OFFLINE=1
uv run --no-sync python scripts/run_clinical_unseen_diagnostics.py \
  --source .ced/production/us026-nested-cv-v2 --output .ced/production/us027-unseen-v10
uv run --no-sync python scripts/run_clinical_unseen_diagnostics.py --verify .ced/production/us027-unseen-v10
```

- `full` reproduces the saved weight-1.0 ranks. `no_prior` removes the additive log-frequency
  score but retains canonical frequency tie-breaking and does not remove popularity learned by a
  model. Diagnostic variants include phenotype/mutation only; treatment and location remain solely
  under the untouched `frozen` rows. `shuffled` and `shuffled_no_prior` substitute another group
  in the same held-out fold.
  The recipient target is re-masked in the donor profile. Targets and known-positive filters
  remain those of the recipient. A single seeded shuffle is a sensitivity check, not a formal
  randomization test.
- The GNN learning curve uses the same inner partitions, two seeds and expanded graph as US-026.
  It recovers the overwritten 25- and 100-epoch states by checking their loss prefixes against the
  archived 300-epoch histories; the 300-epoch states are loaded unchanged. It does not select
  an epoch. The 300-epoch inner ranks are checked against the archive. Repeated inner ranks are
  clustered by clinical group for paired intervals; those intervals do not account for training
  variability or turn these groups into independent validation.
- The variant audit counts recognizable allele notation in existing candidate names and retained
  graph incidence. It does not validate alleles, infer identifiers, or construct features.

`registration.json` binds the source artifacts, code and settings. `ranks.json` records per-fold
ranks, donor groups and training loss evidence. `report.json` contains aligned metrics and paired
clinical-group bootstrap intervals. `--verify` checks the same code, artifact hashes, frozen rank
replay, and report arithmetic without reopening clinical statements.

## Simulated cold-start phenotype scoring

After the diagnostic run and its gate finish, use a separate fresh output directory:

```sh
uv run --no-sync python scripts/run_clinical_cold_start.py \
  --source .ced/production/us026-nested-cv-v2 --output .ced/production/us028-cold-start-v3
uv run --no-sync python scripts/run_clinical_cold_start.py --verify .ced/production/us028-cold-start-v3
```

Three stable group buckets and three phenotype-object buckets create nine possible training
settings. Each training target is assigned to one setting. Its query is built from the original
masked rows, but its reference profiles exclude the whole group bucket and every statement whose
subject, object, or qualifier names the held object bucket. The resulting designs are pooled into
one shared regularized listwise fit. `ordinary` uses the same feature set without episode
restriction. `episodic_no_path` zeroes path features in both fitting and scoring. All fits remove
the exact reference-label feature and additive training frequency offset; scoring at prior zero
therefore tests content transfer rather than an unseen candidate being promoted by a frequency
offset. Unrelated target kinds are evaluated with frequency internally and discarded from these
variant rows; treatment/location controls are not ablated.

The inner-only guarded policy considers episodic/path-off at additive priors 0, 0.25, and 1.0,
selecting unseen Hits@10 then MRR subject to the frozen -0.02 family-size-weighted overall Hits@10
margin. Choices are written before outer fits. `oof.json` contains fixed arms, selected policy,
matched path control, and treatment-free sensitivity. `report.json` adds paired group-cluster
intervals and connected/disconnected strata from the existing expanded graph coverage. These
results are exploratory; the repeated CV folds cannot establish a new confirmatory claim.

## Verified exploratory outcome

US-027 report `16efb3384522c361415d2329c6fb80a3530825363cd233a3ae6c748c77f9c4ab`
verified 768 outer rows and 40 recovered prefixes. Mean training loss fell from 3.676978 at epoch
25 to 1.949644 at epoch 300. Inner phenotype seen Hits@10 rose from 0.517528 to 0.734403, but
unseen Hits@10 stayed at zero. All outer graph, pair, and combined phenotype variants also had
zero unseen Hits@10. Mutation had ten unseen targets in six groups; none had expanded-graph
edges, despite all ten having allele-like names. Longer training therefore improves fit to seen
candidates without demonstrating late unseen overfitting or unseen transfer.

US-028 report `45a4642f2c0b583282ce6238f9d2819f03c08ae704b50f8afd328c04c6b6aaa7`
verified 768 OOF rows. No-prior ordinary scoring gained 0.037267 unseen Hits@10 over frozen
(95% paired CI [0.009615, 0.077519]) but lost 0.500 overall Hits@10. Episodic scoring did not
beat ordinary unseen scoring (difference -0.006211, CI [-0.022901, 0]). The ordinary and episodic
unseen Hits@10 were both 5/6 in the connected stratum, versus 1/155 and 0/155 disconnected. This
is a small stratum, not evidence for a deployable topology gate. The inner-selected
policy retained zero unseen Hits@10 and reduced MRR, so no approach was adopted. The frozen
controls and consumed final test remain unchanged.
