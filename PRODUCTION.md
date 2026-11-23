# CED production decisions and limitations

Scope: DELIVERABLES A and B only. Deliverable C is explicitly deferred. No HF
upload is authorized for this run. Use `--no-upload` on `build`, `prepare`,
and `encode-text`; these commands currently publish unless explicitly disabled.
`analyze` writes local artifacts and does not upload.

## Current v9 local execution

The active topology-v9 pair is full dataset
`fdcc54bf47f4d2b15e8626af55ee167e1c59ec2d418f4e5c7b4628566dbd42a9` and treatment-free
dataset `d1c9ff07a8c011ef03ee4a10c0f1a24b9e6982fd9cd529f17215f22eb0b6ec67`.
Both carry the shared 2560-dimensional ensemble text store. Statement-attribute and MedCPT
publication features are absent, so these models are a disclosed ablation rather than the complete
feature configuration required by the original specification. Do not attach those features in
place: checkpoint identity includes the statement-attribute configuration, and the trained runs
must remain reproducible.

Training and exact validation use local GPUs, not new Modal jobs. Validation-only selection must
be frozen before any test report is produced. Analysis inference defaults to Modal for backward
compatibility; the production local path is explicit and runs on wenceslaus:

```sh
CED_REMOTE_WORKER=1 CED_INFERENCE_BACKEND=local CED_INFERENCE_TEXT_STORE=host_fp16 \
  CED_REQUIRE_SEMANTIC_FEATURES=false \
  /local_raid1/sgoetz/.ced-venv-gpu/bin/ced analyze \
  <full-seed-1> <full-seed-2> <full-seed-3> <full-seed-4> <full-seed-5> \
  --treatment-free-run <free-seed-1> --treatment-free-run <free-seed-2> \
  --treatment-free-run <free-seed-3> --treatment-free-run <free-seed-4> \
  --treatment-free-run <free-seed-5>
```

Local inference writes the same hidden-state, raw-score, treatment-calibration and scorecard
artifacts as Modal inference, plus device/text-store identity and zero transferred bytes. Cached
artifacts remain reusable without a GPU. `CED_REQUIRE_SEMANTIC_FEATURES=false` is specific to this
feature-incomplete ablation and is recorded in `analysis-configuration.json`; the strict default
remains true and US-004 stays open. The laptop RTX 5070 Ti uses the `local-gpu` dependency
branch (`uv sync --no-group cpu --extra local-gpu`); the default `cpu` group keeps remote gates on
the CPU torch index. Do not combine the CPU group with `--all-extras`; `ced sync` explicitly
excludes only the `local-gpu` extra.

## Clinical curation and holdout

- All 24 type 1 families and 34 PMCID report groups remain in the graph. Reports
  are population-level aggregates, not individual patient records; some are
  reviews and may overlap earlier family publications. This is not independent
  prospective clinical validation.
- Fullmap maps both `camurati-englemann disease` and the corrected
  `camurati-engelmann disease` to `MONDO:0007542`. The spelling was corrected in
  every encoded table value; source quotations and numeric annotations were not
  rewritten.
- `nsaids` was expanded to the existing family label
  `non-steroidal anti-inflammatory drugs`; `zoledronate` was normalized to
  `zoledronic acid` (`CHEBI:46557`). Corticosteroids, glucocorticoids, individual
  agents, doses, and procedures remain distinct.
- Bare `UK` resolved to a PubChem compound in the installed fullmap. Family and
  report locations now use `United Kingdom`, which resolves to the geographic
  UMLS concept. The original Tonga/Oceania label was not shortened to `Tonga`:
  the latter resolved to an organism taxon, so that ambiguous geography remains
  explicitly local.
- Case-report mutation subjects now prioritize
  `PopulationOfIndividualOrganisms`, not `Disease`. Case populations receive
  deterministic `CED:Case_Report_<PMCID>` IDs. Protein-level substitutions in
  family tables now prioritize `SequenceVariant`, matching reports and
  GeneReviews. Original mutation strings remain unchanged; no transcript-free
  HGVS equivalence is inferred.
- Every direct family/report subject or object and every scalar/list population
  qualifier shares one deterministic clinical split group. Conflicting contexts
  raise an error. Dataset schema 5 records each group's sole split and support.
  Direct clinical endpoints are not supplied again as decoder context, avoiding
  an endpoint-identity shortcut. Clinical grouping takes precedence over a
  row's schema-only role so one population cannot occupy two splits.
- With split seed `20261110`, the audited clinical snapshot has 19 training,
  4 validation, and 1 test families, plus 26 training, 5 validation, and 3 test
  report groups. Validation families are 5, 6, 15, and 17; test family is 24.
  Exact PMCID membership and checksums are recorded in the remote dataset
  manifest and `.ced/gates/us002-clinical-validation.json`. Production preflight
  must require nonempty family and report validation/test cohorts; a hash split
  alone does not guarantee support for an arbitrary subset or seed.
- Held-out groups never enter training supervision or message passing. This
  strict cold-group protocol is conservative: a completely held-out population
  has no learned graph neighborhood. Clinical profiles used for descriptive
  clustering are not evidence of inductive treatment accuracy.

## Integrity and execution

- Dataset preparation selects its shard sampler explicitly. `auto` (the default) keeps
  the conservative threshold: in-memory sampling at or below 100k statements and 200k
  nodes, disk-backed sampling above. Production preparation forces the in-memory
  sampler with `CED_SAMPLING_BACKEND=memory`:

  ```sh
  CED_SAMPLING_BACKEND=memory uv run --no-sync ced prepare <snapshot-id> --no-upload
  ```

  On the 6.245M-statement, 1.41M-node production snapshot the in-memory sampler stays
  under a 1 GiB peak RSS; the disk sampler's per-shard sqlite OFFSET negatives and
  neighborhood scans are slower there. Batch settings (`node_limit`,
  `neighbor_fanout`, `sampling_backend`) are part of the dataset identity (topology-v9):
  negative outputs are pinned equal across samplers, but neighborhood outputs are not
  byte-identical, so memory-mode and disk-mode preparations never share a dataset id
  and partial/resume runs cannot mix them.

- Batch-shard tensors are plain safetensors by default. The lossless `zstd` option
  writes checksummed `.safetensors.zst` frames (zstandard level 3, single-threaded)
  instead; arrays decode byte-exactly, so scientific content, sampling, splits and
  negatives are unchanged. Compression is part of the dataset identity, so the opt-in
  run gets its own id. Production opt-in combines the three explicit overrides:

  ```sh
  CED_SAMPLING_BACKEND=memory CED_BATCH_TENSOR_COMPRESSION=zstd CED_SPLIT_NEGATIVES=32 \
    uv run --no-sync ced prepare <snapshot-id> --no-upload
  ```

  Measured on three production shards at 62 positives each: raw safetensors 1.16-1.26 MB
  compress to 123-132 KB with 8-9 ms compress+decode per shard. The uncompressed 6.245M-statement
  shard set at 62 positives would occupy roughly 95 GiB per view against about 110 GiB free,
  so compression recovers the capacity headroom that pair, embedding and publication sources
  need. Verified end-to-end on the completed production pair: the full view's 82,941 zstd
  shards occupy a 16 GiB dataset directory (about 200 KiB per shard) and the treatment-free
  view's 32,340 shards occupy 8.4 GiB, so the shard-sample projection was conservative.

  Keep the checked-in defaults (`auto`, `none`) static; every production override stays
  explicit. `read_tensor` decodes `.safetensors.zst` transparently and refuses corrupt,
  truncated or oversized frames before allocating, and `TensorRef` checksums validate the
  compressed bytes.

- Resolve the primary fullmap symlink before lookup so Rust can find its sibling
  shards. Reuse the installed fullmap; never download/build it here.
- Canonical node merging now orders mapping status deterministically. Previously
  tied native IDs could alternate between `fullmap` and `source_native` across
  builds. The canonical adapter version was increased to invalidate earlier snapshot identities.
- Run CPU work on wenceslaus with up to all 80 CPU workers and matching
  process/thread limits, and `PYTHONUTF8=1`. The host's legacy locale otherwise corrupts UTF-8 YAML
  reads in dependencies. Long jobs run in tmux; use detached `new-session -d`
  plus a blocking `wait-for`, an exit file, and a hard orchestration timeout.
- A first clinical build accidentally reached the default HF create-repository
  call; the server rejected it with 401 before any upload. No artifact was
  uploaded. Subsequent builds explicitly use `--no-upload`. This operational
  error is recorded rather than presented as an upload-free command history.

## Verified production artifacts

Snapshot `98977e9253c50266871682613e5c37f668a00c31bbb25d352f695e27ca6b0c95`
(15 sources, 6,245,162 statements, 1,412,806 nodes, 75,654,121 attributes,
0 conflicts) was prepared into the analysis pair at split seed `20261110`,
negatives 32, `node_limit` 4096, fanout `[16, 8]`, memory sampler, zstd shards.
Both views ran concurrently, two CPU workers each, every thread pool pinned to one.

| View | Dataset id | Statements | Entities | Relations | Shards | Directory | Wall clock (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | `ecfa4bbdf6247d405726fee1aa5b3d30a54f325d0a89a914f5b43b1a486e6193` | 6,244,760 | 1,301,468 | 36 | 82,941 | 16 GiB | 11:40:06 - 16:12:08 (4h32m) |
| treatment_free | `920c4a5d9384fa7a591c87f08807e69942654f01a321b6618f98f828dd314039` | 2,667,304 | 316,252 | 24 | 32,340 | 8.4 GiB | 11:40:06 - 14:00:17 (2h20m) |

Isolation pruning removed 111,338 nodes in 110,936 components and 402 statements
from the full view, and 118,137 nodes in 117,272 components and 865 statements
from the treatment-free view (input 434,389 nodes / 2,668,169 statements after the
view filter dropped treatment and management predicates). Both manifests record
schema version 5, 58 clinical groups (24 families, 34 case reports), zero
unresolved family contexts, `fit_split=train`, and 995,316 / 388,104 checksum
entries. Fitted feature fields differ sharply by view: 269,544 full against 869
treatment-free. 96 GiB remained free on `/local_raid1` after both completed.

Two read-only audits back the pair (`.ced/production/audit-pair.py` and
`.ced/production/audit-ablation.py`, reports beside them as JSON):

- Splits. Full: 4,113,432 train, 514,090 validation, 514,732 test, 1,102,506
  schema-only. Treatment-free: 1,604,892 train, 200,148 validation, 199,924 test,
  662,340 schema-only. Both views carry the same 58 clinical groups with
  identical splits (19 train, 4 validation, 1 test family; 26 train, 5 validation,
  3 test case reports), so validation and test cohorts are nonempty for both kinds
  in both views and no group changes split between views.
- Ablation. The treatment-free view drops 12 of 36 relations and every one of the
  977,999 entities carrying an excluded category, leaving zero excluded relations
  and zero excluded-category entities. Three dropped relations are excluded
  predicates (`biolink:applied_to_treat` 110,824 statements, `biolink:treats`
  79,822, `biolink:contraindicated_in` 30,619). The other nine (`has_side_effect`
  139,874 statements, `has_metabolite` 2,127, `has_substrate` 2,096,
  `in_preclinical_trials_for` 60, `treats_or_applied_or_studied_to_treat` 54,
  `predisposes_to_condition` 26, `has_chemical_role` 24, `diagnoses` 9,
  `ameliorates_condition` 7) disappear because every one of their statements
  touches an excluded-category entity, which the category filter removes.

Encoding is not attached yet: `features.dense`, `statement_attributes` and
`publications` are null in both manifests. Two credential gaps block it. The
untracked wenceslaus `.envrc` exports `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`
with empty values, so the SDK raises `modal.exception.AuthError: Token missing`
and every paid encode/train/evaluate/infer stage fails before doing work;
`glusman-team/medcpt-ae` answers HTTP 401 anonymously, so the pinned
20,449,885,518-byte publication parquet needs an `HF_TOKEN`.
`.ced/production/run-encode.sh` refuses to start a stage whose credential is
empty instead of failing partway. Planned cache footprints are about 23.8 GiB
for text (2,493,804 unique texts at 2560 dimensions, float32) and about 35.9 GiB
for statement attributes (3,763,246 unique texts), which leaves little room for
the 19 GiB publication download without reclaiming space first.

## Masked clinical-profile evaluation (2026-11-19)

The separate `masked_profile` protocol predicts one clinical-group phenotype or
mutation object from the group's other structured statements, with train-only
reference profiles. It is not the whole-group `cold_group` metric. Validation
selected kernel ridge for phenotypes (Hits@10 66.67%, 99 targets) and
co-occurrence for mutations (71.43%, 14 targets). Semantic label propagation
did not improve validation and was frozen at zero.

The single frozen test evaluation reports phenotype Hits@10 58.59% (58/99) and
MRR 0.3457 against 391 candidates, below the 70% target. Frequency alone scores
54.55%. Mutation Hits@10 is 100% (9/9) against 49 candidates, but frequency also
scores 100%; this four-group, nine-target result is exploratory and does not
show an architecture gain. The audited artifacts are
`.ced/production/clinical-profile-test.json` and
`clinical-profile-test-audit.json` on wenceslaus. Report SHA-256:
`990c9584f849fa6d711c093895c5014faf2806ec2c02de4ec2be5ef3fed47771`.
No further test-set tuning is permitted.

## Loop 2 source refresh and HPO audit (2026-11-20)

The isolated post-PR #26 CED build includes 24 families and 38 case reports.
The audit reconciled 1,076 curated phenotype-valued slots with the canonical
snapshot; 183 distinct local phenotype IDs remain, including 177 used by
`has_phenotype`. None matched a label in the 16,420 direct `HP:` records in
[cached Ubergraph release 1.0.4](https://kgx-storage.ci.transltr.io/releases/ubergraph/1.0.4/)
(source version 2026-10-02). The cached records do not establish EXACT synonym
scope, so the audit cannot rule out synonym matches in a full HPO release.
No identifiers or source annotations changed. Per-ID evidence and provenance
are in `wenceslaus:.ced/production/curation-audit.json` (SHA-256
`96843d4b0176d8c6462b88a11c3764251fbd025d7ed2bb2924e5b29de7fe11c7`).

The rebuilt canonical snapshot is
`661e8a5aa97805511c75e08d5d8ce12614778b3d0adbb296c218bab4dd238c5e` and the
prepared dataset is `b8e1c6b41803d50612352ed9055a9383725e156e71decd8b9eb46f6a642bcc65`.
They contain 62 groups and 1,362 clinical statements. The cache-only text
finalizer reused 2,493,099 of 2,493,125 unique text hashes and stopped on 26
missing hashes without invoking an encoder. No replacement model or precision
was substituted. The pinned weights are not available offline and the existing
CUDA 12.8 Torch pins do not support the P100's sm_60 architecture, so
`rebuild-encode-report.json` remains explicitly `blocked`; no new text vectors
or GPU use are claimed.

The reconciled census is `.ced/production/clinical-census.json` on wenceslaus
(SHA-256 `1780467344bc698f4fc6bf514c3f4a378c3ef9a28f66d0b50cfd3a98301580f2`).
It contains 892 phenotype, 101 mutation, 99 treatment, and 62 location target
units. Section lineage recovers 68 treatment count observations across 94
statements and 53 mutation count observations across 53 statements without
duplicating counts across canonical mappings. Phenotype quantities include 118
observed-zero records across 135 statements. Another 897 phenotype statements
have an odds ratio and denominator but are not interpreted as affected
fractions. Missing quantities and lineage are explicit; `treats` remains
separate from `applied_to_treat`.

## US-013 topology-v10 and frozen clinical split (2026-11-20)

Pinned Biolink Model 4.4.6 supplies 39 symmetric predicates and 104 unique
inverse pairs (208 directed mappings). Python and DuckDB use the same
canonicalization for split grouping only; relation IDs, raw predicates, and
provenance are unchanged. `treats`, `applied_to_treat`, and
`treats_or_applied_or_studied_to_treat` remain distinct.

The topology-v10 dataset is
`5166a4ca2b824988730ef59665d952a8173e382c4989de004dd2bbaf2c681d3c`, prepared
from snapshot `661e8a5aa97805511c75e08d5d8ce12614778b3d0adbb296c218bab4dd238c5e`
with cached inputs and `--no-upload`. Its manifest SHA-256 is
`25528d1d3ca4372d4f09a8bebe391807f58a15ae74f71887f9ef68589b4db478`.
The independent audit is `.ced/production/us013-topology-audit.json` on
wenceslaus (SHA-256 `71812a104eb7c1fc7de4d7cc94dd68f33b6a84dc8466438093d6b061f9d7dcb7`).
It verified 992,796 dataset checksums and 23 snapshot statement checksums,
recomputed all 6,231,711 statement groups and splits, and found zero group,
split, clinical-transition, or raw-identity mismatches. The topology change
moved 2,808,150 background statements between groups and changed 953,974 split
assignments without changing the 62
clinical groups or 1,362 clinical statements. The v9 baseline had 62,058
split-discordant mirrored inverse pairs and 57,121 split-discordant mirrored
symmetric pairs; both counts are zero after canonicalization.

The frozen registry is `.ced/production/clinical-split-v2-manifest.json`, split
ID `4a26342c76b92c7d646ead5699947322ee649379e7a3ac374b2a144092be235b`,
manifest SHA-256 `8c0ed1a7dabfa126db4485231e0f26fdb073513b14a9487c0797703c48284134`.
Its start sentinel was written before the manifest and validated by a guarded
test-read hook. The audit is `.ced/production/clinical-split-v2-audit.json`
(SHA-256 `bdf6aea1d19c65e33d868fd099995fb9b659dfe8a09b7709ce92196bac121fb7`).
The registry covers 62 groups with 13 burned groups, 12 final-test groups, and
five CV folds (10/9/9/9/9 groups). The four old test groups are train-only
references; the nine old validation groups remain CV-eligible. All four target
kinds have positive support in test, train, every fold, and every complementary
training pool. Final-test evaluation remains `masked_profile`; background graph
evaluation remains `cold_group`. No held-out evaluation or test-statement rows
were read during this story.

## US-014 generic masked targets and fractions (2026-11-20)

`clinical_profile.py` now derives phenotype, mutation, treatment, and location
targets from the predicate registry. Treatment targets are qualifier-derived
`applied_to_treat` subjects, mutation predicates share one target kind, and
`located_in` exon statements remain object-side context. Strict masking covers
subject, object, and nested qualifier positions. Frozen CV loading binds the
snapshot, dataset, group index, and split manifest; masked final-test reads
require the sentinel-guarded entry point.

The candidate-only DuckDB query returns distinct registry-typed CED endpoints,
with treatment in subject position, and no clinical statement rows. On split
`4a26342c76b92c7d646ead5699947322ee649379e7a3ac374b2a144092be235b`, the
397/49/82/25 phenotype/mutation/treatment/location universes exactly reproduce
the census. The CV/train-only load contains 1,069 statements and 891 target
units (685 phenotype, 80 mutation, 76 treatment, 50 location).

`clinical_fraction.py` reconciles edge and supporting-study denominators,
uses the census fraction-compatible quantity contract, and collapses identical
quantities across curated sections while retaining all lineage. All five CV
folds have supported fraction evaluation: 197 distinct non-test targets with
MAE and fold-specific train-mean baselines. This is a measurement artifact,
not an above-baseline claim. The smoke artifact is
`wenceslaus:/local_raid1/sgoetz/Code/ISB/CED/.ced/production/us014-contract-smoke.json`,
SHA-256 `e0e99d01a23b1b41f5300bc5279a172d28e126f5af94ec154d3d63ae3d8a2e6f`.
It records `test_consulted=false` and `test_statement_rows_read=0`.

## US-015 grouped-CV baselines (2026-11-20)

`clinical-baselines-v2.json` contains four preregistered baseline families on
five masked-profile CV folds: frequency, normalized-PMI cooccurrence,
nearest-profile cosine, and one cosine-kernel-ridge configuration. The four
old test groups are train-only references. Evaluation support is 586 phenotype,
71 mutation, 65 treatment, and 46 location targets, exactly matching the frozen
fold registry. Reported study denominators provide family sizes for all 50
non-test groups (155 total); no target-count weighting fallback was used.

Hits@10 is primary and MRR secondary. Cooccurrence treatment is the only
baseline with an above-frequency Hits@10 paired cluster-bootstrap CI: 0.646154
versus 0.507692, difference 0.138462, 95% CI [0.016949, 0.267612]. Its MRR is
0.438350 versus 0.193358, difference 0.244992, 95% CI [0.116016, 0.353793].
Phenotype and mutation Hits@10 improvement intervals include zero; their
significant gains are in secondary or Hits@1/3 metrics. No location method has
an above-frequency Hits@10 interval. These are CV baseline results, not
final-test or clinical-benefit claims.

Artifact: `wenceslaus:/local_raid1/sgoetz/Code/ISB/CED/.ced/production/clinical-baselines-v2.json`,
SHA-256 `4bcad64f2c32c06ae5620105fb6f166148c364944ecf6ec01196a198e92ffec1`.
The independent audit is `clinical-baselines-v2-audit.json`, SHA-256
`03a3a1338a45d7e4c1f4e2ace3a6e7f5b58becaefe35b8814d41e05c977cd8b6`.
It verifies fold identities, support, candidate counts, CI/claim logic, and
zero final-test rows. The artifact records `test_consulted=false`.

## US-016 leak-free background encoder and context features (2026-11-20)

The bound exclusion artifact is
`wenceslaus:/local_raid1/sgoetz/Code/ISB/CED/.ced/production/us016-clinical-exclusion.json`
(SHA-256 `fab925ba7518eb4c3ff62815277f5c0d7f0c4788a5c76bba5b4c50c46898686b`).
It selects all 62 clinical groups and 1,362 clinical statement positions from the
validated group index; its statement-exclusion hash is
`c718962b68ce50060152f2b840c2b84dadb327609465bd7014d428518ebe7b86`.

The bounded P100 smoke used the existing Torch `2.8.0+cu126` environment, no
network, no Modal, and no held-out evaluation. Two training batches had finite
losses `0.7150453925132751` and `0.7171241044998169`. The independent filter
boundary observed 24 clinical message edges before filtering and zero after;
zero clinical positive statements remained after filtering. The checkpoint was
verified at SHA-256 `668ba7e3a3cb238d38cbfb56f68a80adea62efbfe85a0e47fec909829a363094`.
The smoke report is
`wenceslaus:/local_raid1/sgoetz/Code/ISB/CED/.ced/production/encoder-smoke.json`
(SHA-256 `7295cad524df405104e1567c44d69be810290225e07b31846a5764b055885bc5`),
run `train-5166a4ca2b82-01a204ba395eb73f`.

Production checkpoint resume was not claimed: deserialization of the measured
547,790-entry production checkpoint was stopped after the bottleneck was
identified. A separate synthetic P100 resume probe completed one batch and
resumed to two with finite loss and a verified checkpoint; its report is
`wenceslaus:/local_raid1/sgoetz/Code/ISB/CED/.ced/production/us016-tiny-resume.json`
(SHA-256 `25276bfeb59a536ead3fa052992d2fb78a1facf8379e8303fc7234bc7eec6ecc`).
This limitation does not change the checkpoint format or the sealed evaluation.
No full encoder run, CV selection, or final-test read was performed.

## Compute and scientific scope

The hard Modal allowance is $30. Do not change it. Record actual billing around
paid batches and reserve final training/evaluation capacity before optional
sweeps. Every paid attempt appends one JSON line to `.ced/modal/spend-ledger.jsonl`
and `ced spend` prints the aggregate: mode, GPU, run id, wall seconds, transfer
bytes, and outcome, failures included. The ledger holds measured GPU-seconds, not
dollars; Modal pricing is external, so currency totals come from the Modal
dashboard and are reconciled against these records. Validation exact filtered Hits@10 is primary; MRR is secondary. Unknown
links and predicted therapies are hypotheses, not verified negatives or clinical
benefit probabilities.

The planned weekend source set excludes Amalgam, multiomics, and Ubergraph.
Their scale is 47.4M, 12.6M, and 9.84M relations respectively; the cached broad
build was 71% Ubergraph `subclass_of` edges. This is a compute/information-density
tradeoff, not a claim that the omitted evidence lacks scientific value. Record
actual included sources, encoder coverage, seeds, selected hyperparameters,
failed runs, and remaining limitations alongside the final report.

## Future HF publication reference only

Do not execute these during the production run:

```sh
ced publish --snapshot <snapshot-id>
ced publish --dataset <dataset-id>
ced publish --analysis ced-paper-deliverables
```

The verified snapshot/dataset IDs and report root will be listed in the final
production manifest under `.ced/production/` on wenceslaus. Credentials and
`.ced/` remain untracked and are never synchronized to public storage.
