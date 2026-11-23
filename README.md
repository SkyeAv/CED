# CED

CED builds an extensible biomedical knowledge graph from declarative sources and trains a relational graph autoencoder for ordinary held-out link prediction. It preserves arbitrary source predicates and attributes, mixes Biolink and Amalgam terms verbatim, mints explicit `CED:` identifiers only for configured unresolved CED entities, and separates CPU preparation on `wenceslaus` from GPU execution on Modal.

## Safety boundary

- The local workstation edits, reads, syncs, and orchestrates. It does not run tests, builds, downloads, or CPU-heavy Python.
- `wenceslaus` runs all hermetic tests, lint/type checks, fetches, builds, canonicalization, tensor preparation, and CPU evaluation with up to all 80 CPU workers.
- Modal runs GPU training and inference only. It never downloads sources, builds the graph, prepares tensors, or performs CPU preprocessing.
- Routine verification uses synthetic fixtures and mocks. Large downloads, full builds, dataset preparation, Modal smoke jobs, and paid GPU runs require explicit approval.
- `ced fetch` is the only source acquisition command. Publication embeddings may be downloaded only by an explicit `ced encode-publications --download --yes`; cached artifacts are the default and builds never download implicitly.
- Never download fullmap. Use the existing read-only database through `CED_FULLMAP` or `--fullmap-path`.

## Setup

Copy `.envrc.example` to `.envrc`, adjust machine-specific values, and run `direnv allow`. direnv exports these variables into every shell in the checkout; remote commands also run under `direnv exec`, so run `direnv allow` once in the wenceslaus checkout (and again whenever its `.envrc` changes). Do not commit or print credentials.

```sh
export PATH=/home/sgoetz/.local/bin:$PATH
ced sync
ced check
```

`ced sync` rsyncs the local checkout to `CED_REMOTE_PROJECT` and installs the frozen uv environment. It excludes `.git`, `.venv`, `.ced`, `.envrc`, `.tablassert`, `plans`, and caches, so each machine keeps its own untracked `.envrc`. Run `uv run prek install` in each wenceslaus Git checkout after hook changes to install or refresh both hook stages.

Important environment variables:

| Variable | Purpose |
| --- | --- |
| `CED_REMOTE_HOST` | SSH host for CPU work; default `wenceslaus` |
| `CED_REMOTE_PROJECT` | Isolated remote checkout |
| `CED_ARTIFACT_ROOT` | Gitignored artifact directory, relative to the remote project |
| `CED_FULLMAP` | Existing fullmap database path |
| `CED_CPU_WORKERS` | CPU worker count; default and maximum `80` on wenceslaus |
| `CED_DUCKDB_THREADS` | Per-process DuckDB threads; `ced` derives it from the CPU budget and uses `1` per pytest worker |
| `CED_DOWNLOAD_JOBS` | Artifacts downloaded concurrently by `ced fetch`; `1`-`4` |
| `CED_TEXT_GPU` | Modal text inference GPU; default `L4` |
| `CED_DOWNLOAD_CONNECTIONS` | Connections per file for `aria2`, and the segment cap for `http`; `1`-`32` |
| `CED_MEMORY_LIMIT` | Process memory budget for canonicalization, merge, and reports |
| `CED_DISK_RESERVE_GB` | Minimum free disk before downloads/builds |
| `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` | Modal credentials, only in the untracked wenceslaus `.envrc` or environment |
| `HF_TOKEN` | Hugging Face write token for `SkyeAv/ced`, only in the untracked wenceslaus `.envrc` or environment |

The current production protocol, clinical holdouts, scientific limitations, and
upload prohibition are recorded in [PRODUCTION.md](PRODUCTION.md).

## Commands

```sh
ced config validate
ced sources list
ced fetch --source chembl --yes
ced fetch --group translator
ced build --source ced --source amalgam --fullmap-path /home/sgoetz/Desktop/fullmap
ced build --group translator
ced prepare <snapshot-id>
ced encode-text <dataset-id> --provider random
# Optional: encode statement attributes (e.g. effect size/type) as per-edge model inputs
# through the configured text encoder for categorical values and z-scored numerics.
ced encode-attributes <dataset-id> --provider random
ced encode-publications <dataset-id> --download --yes
ced train <dataset-id> --epochs 1 --seed 20261110 --yes
ced train <dataset-id> --resume <run-id> --yes
ced evaluate <run-id> --split test --ranking exact --yes
ced spend
ced publish --snapshot <snapshot-id>
ced publish --dataset <dataset-id>
```

### Leak-free local background training

For the loop-2 background-graph encoder, use the local wenceslaus entry point rather than Modal. The exclusion artifact is derived from the validated clinical group index and binds the dataset, topology, group-index, and statement-position hashes. All listed clinical statements are removed from supervision, message passing, and degree features; candidate query targets remain scoreable. The checkpoint records the exclusion hash and refuses resume or inference with different options.

```sh
python -m ced.local_training <dataset-id> \
  --clinical-exclusion <clinical-exclusion.json> --threads 4
# Optional independent feature ablation:
python -m ced.local_training <dataset-id> \
  --clinical-exclusion <clinical-exclusion.json> --without-publications --threads 4
```

`--without-publications` disables publication features without changing clinical exclusions. The local inference wrapper reads the registered exclusion artifact and publication setting from `run-config.json`; it rejects stale cached embeddings or scores produced with different background inputs.

`ced check` runs the full remote gate: `uv lock --check`, Ruff, Pyright, pytest, and strict YAML lint. The gate runs pytest with 80 xdist workers and one BLAS/OpenMP/DuckDB thread per worker (`CED_DUCKDB_THREADS=1`), excludes `network`, `gpu`, `fullmap`, and `perf` tests by default, and fails below 90% coverage of `src/ced` (`pytest-cov`, configured in `pyproject.toml`); use `uv run pytest -n 0` remotely for serial debugging. The prek pre-push hook runs this gate on wenceslaus. On the laptop, run `ced check` first and use `git push --no-verify` so no check executes locally.

## Acquisition and concurrency

Sources declare one of four backends: `local`, `huggingface`, `aria2`, and `http`. The `http` backend is dependency-free and segmented: it probes with `Range`, splits each artifact into `segment_bytes` chunks (default 16 MiB) up to `CED_DOWNLOAD_CONNECTIONS`, retries transient failures with exponential backoff, resumes an interrupted partial, and verifies the declared size and SHA-256 before an atomic rename into the store. Pre-signed query strings never reach logs, exceptions, or manifests. `src/ced/acquisition/README.md` documents the boundary in full.

`ced build` canonicalizes each selected source in its own worker process, writing `raw/<source>/` partitions under the snapshot staging directory, with the biolink vocabulary in `raw/_ontology`. `CED_MEMORY_LIMIT` is divided across those workers so the pool stays inside the configured ceiling. The serial merge and report stages give DuckDB 75% of that budget, leaving 25% for Python, Arrow, and allocations outside DuckDB's buffer manager. Merge reads the sorted union of every partition, so counts and merged output do not depend on the worker count. A source that fails canonicalization raises an error naming that source, and no snapshot is promoted.

The 13 Translator KGX releases are declared as the `translator` group (623 MiB total). Fetch them, then build them:

```sh
ced fetch --group translator
ced build --group translator
```

Every artifact in those sources is pinned to a concrete release directory with the exact byte size reported by the release host, so `/latest/` can never move underneath a build. Groups are declarative (`groups:` in the source YAML); an unknown group name fails loudly instead of selecting nothing. `--source`, `--group`, and `--all-enabled` are mutually exclusive, `fetch` requires exactly one of them, and a selection above 1 GiB needs `--yes`.

The production graph is built with `ced build --group production`: exactly fifteen sources (the twelve direct Translator releases plus `ced`, `clinical-trials`, and `drug-approvals`). Three declared sources stay out of that group on purpose: `amalgam` (alternate ontology surface, fetched explicitly when an Amalgam-side build is wanted), `multiomics` (the 21 GB Translator mega-release; build per-group instead so a 618 MiB translator fetch never drags it along), and `ubergraph` (redundant integrated edges that duplicate per-source provenance). All three remain enabled for targeted `--source` fetches.

## Artifact layout

Generated data stays under `.ced/` on the remote worker:

```text
.ced/
  downloads/         # fetched archives and member stores
  snapshots/         # canonical Parquet/KGX source snapshots and reports
  graphs/            # merged canonical graph snapshots
  datasets/          # split tensors, feature stores, batch shards, manifests
  runs/              # Modal checkpoints, metrics, progress, and recovered artifacts
  text-embeddings/   # append-only Sentence Transformers caches: parts/ vectors plus index/ sha->row maps
```

Every snapshot, graph, and dataset writes checksums. Preparation and Modal planning validate them before use.

`scripts/bench_prepare.py` measures preparation on a synthetic snapshot (no download, no fullmap) and reports wall seconds plus peak RSS. It runs only on `wenceslaus` and is covered by `pytest -k bench`.

## Adding a source

Adding a compatible KGX, Translator-release, Hugging Face, direct-URL, archive, or local source should require YAML only.

1. Create `src/ced/config/sources/<name>.yaml`.
2. Pin the exact revision, release, file, archive member, checksum, size, license, and provenance.
3. Select the existing adapter (`tablassert`, `kgx_ndjson`, or `amalgam_compact`) or add a narrow adapter only for a genuinely new canonical format.
4. Preserve source predicates and attributes. Do not force Amalgam terms into Biolink or fabricate ontology mappings.
5. Run `ced config validate` and `ced sources list` remotely.
6. Fetch only the new source explicitly after approval: `ced fetch --source <name> --yes`.
7. Build or prepare only when the user explicitly approves that operation.

Source YAML owns URLs, artifact selection, field mappings, licenses, and source-specific semantics. Python owns reusable acquisition, canonical records, merging, tensors, and models.

### Clinical Trials KG

`ced fetch --source clinical-trials` selects the checksum-pinned ISB v4.2.6 nodes and edges. It is a separate source group, not a duplicate of the Translator `multiomics` release.

Use `ced build --source clinical-trials --no-upload` until the producer's redistribution terms are confirmed. The supplied files do not declare a license, so `publication.publish_snapshot` now refuses to upload any snapshot whose `license_name` still starts with `Not specified` (`src/ced/publication.py`); this is enforced in code, not just documented here. The adapter streams gzip JSONL and preserves bare `NaN` values as nonfinite attribute events, not zeros. Missing trial categories become `biolink:ClinicalTrial`; existing identifiers, predicates, qualifiers, study references, mapping evidence, and source chains remain unchanged.

Explicit intervention/condition memberships become `CED:trial_has_intervention` and `CED:trial_has_condition` schema edges (`relation_role="schema"`, never prediction targets), while the producer's own `biolink:in_clinical_trials_for`/`biolink:treats` edges stay target-eligible, matching every other KGX source. They describe registry membership, not treatment efficacy. `has_supporting_studies` remains statement evidence under its original name in the attributes table (see `StatementRecord.publications` below for its embedding role). `provenance_ref` is retained, but its separately hosted TSV is not fetched by this source.

Isolated-tree pruning (`src/ced/model/pruning.py`) is a general graph policy, not clinical-trials specific: a trial node whose only member is itself unconnected elsewhere would be pruned like any other 2-node tree. Verified against the real v4.2.6 payload, this shape does not occur - every one of the 22,720 members referenced by exactly one trial also appears in at least one producer edge, so no NCT node is at risk of pruning in practice. No special-case exemption was added, since it would be dead code for this dataset.

`CLINICALTRIALS:NCT...` IDs and trial titles remain available to text encoders, and the producer's `has_supporting_studies` values are mapped onto statement `publications` (dataset-local `CLINICALTRIALS:` CURIE prefix stripped) so the already-merged `ced encode-publications` MedCPT pipeline resolves them as `NCT...` evidence embeddings without further changes. This integration does not fetch trial abstracts or install MedCPT; the pinned `glusman-team/medcpt-ae` artifact covers the NCT ids natively.

## Hugging Face publication

`ced build`, `ced prepare`, and `ced encode-text` publish to `SkyeAv/ced` by default; pass `--no-upload` to keep artifacts local. Build uploads the complete post-QC snapshot to `graph/<snapshot-id>`, including isolated trees, canonical tables, KGX exports, provenance, checksums, and reports, while excluding raw staging and spill files. Preparation and text encoding upload to `encoded/<dataset-id>`, including the isolated-tree pruning report, Parquet topology/features, safetensors, batch shards, and the portable `text-<encoder>/` artifact, whose manifest is retained per encoder as an immutable copy.

`src/ced/publication.py` regenerates `README.md` from completed local manifests on every upload. Its YAML maps the Parquet tables to `graph` and `encoded` splits, for example `load_dataset("SkyeAv/ced", "graph-nodes", split="graph")` and `load_dataset("SkyeAv/ced", "encoded-topology", split="encoded")`. Use `ced publish --snapshot <snapshot-id>` or `ced publish --dataset <dataset-id>` to resume a failed upload without rebuilding. Tests mock the Hub and never upload artifacts.

## Modal workflow

Modal jobs use an ephemeral anonymous volume, not a persistent named dataset volume. The CPU worker:

1. Validates the dataset manifest and checksums.
2. Creates a run directory under `.ced/runs/`.
3. Plans bounded batch groups from `modal.max_batch_group_bytes`.
4. Requires interactive `RUN` confirmation or explicit `--yes`.
5. Uploads shared topology/features once, then one bounded batch group at a time in epoch order.
6. Reads the mounted dataset directly and allows trusted containers to be reused, reloading volume changes before each call.
7. Downloads each group's checkpoint and metrics into a `.partial` directory, validates its SHA-256 and configuration, then publishes an immutable `checkpoints/group-XXXXX/` directory for epoch zero or `checkpoints/epoch-XXXXX/group-XXXXX/` for later epochs.
8. Atomically records the completed group in `progress.parquet`, updates the latest checkpoint pointers, and uploads that checkpoint before starting the next group.
9. Removes uploaded batch files and remote outputs, then destroys the ephemeral volume in `finally`.

`progress.parquet` contains `run_id`, `group_index`, `batch_start`, `batch_end` (exclusive), `epoch`, `cursor`, `config_sha256`, `checkpoint_path`, and `checkpoint_sha256`. Rows form contiguous `(epoch, group)` steps across the requested epochs. Only completed rows count as progress; temporary files and unpublished checkpoint directories do not. Root `checkpoint.pt`, `checkpoint.sha256`, and `checkpoint.json` are replaceable pointers to the latest completed group. Model, optimizer, and RNG state remain coupled in the PyTorch checkpoint, not in a second Safetensors representation.

Resume continues the same run directory. It validates the run identity, configuration, ledger, and latest immutable checkpoint before paid confirmation, skips ledger-complete groups, and keeps group-local offsets separate from global checkpoint cursors. A failure inside a group repeats that group from the previous completed checkpoint; it does not repeat earlier groups. Keep the dataset, seed, and batch-group plan unchanged when resuming. Increasing `epochs` extends the same ledger; decreasing it below recorded progress is rejected. Legacy checkpoint-only or `progress.json` runs are not automatically migrated.

```sh
ced train <dataset-id> --resume <run-id> --seed <original-seed> --yes
```

Evaluation remains a single cloud stage with final `metrics.json` and `evaluation.json`; interrupted ranking is recomputed rather than partially resumed.

Evaluation supports exact filtered ranking and explicitly labeled sampled ranking:

```sh
ced evaluate <run-id> --ranking sampled --yes
```

Use sampled ranking for very large candidate spaces; exact ranking remains the default for CED-scale evaluation.

## Text encoding

Sentence Transformers support is optional and centralized in `src/ced/model/encoding.py`. The checked-in default provider is `none`; tests use deterministic random encoders or mocked models and never download weights. Configure `text_encoding.provider=sentence_transformers` and a locally available model before running `ced encode-text` or `ced encode-attributes`, or pass `--provider modal_ensemble --yes` for the paid GPU ensemble. The two commands share one append-only embedding cache keyed by `text_sha256(text)`; `encode-attributes` additionally materializes the statement-attribute tensors consumed by `StatementAttributeProvider` in `src/ced/model/statement_features.py`.

Tensor artifacts use dataset schema 2. After upgrading, run `ced prepare` and then `ced encode-text` again; Parquet-backed datasets and embedding caches are not migrated or deleted automatically.

### Modal ensemble and semantic nodes

`ced encode-text <dataset-id> --provider modal_ensemble --yes` runs one encoding call on `CED_TEXT_GPU` (`L4` by default), independent of training's `L40S`. Models load once with BF16, SDPA, and length-grouped dynamic padding. Each block is L2-normalized before concatenation:

- `RenaissanceComputing/SapBERT-PubMedBERT-BabelSynonyms-v2025-01-23`: CLS, 768 dimensions.
- `google/embeddinggemma-2`: text-only documents, 768 dimensions.
- `Qwen/Qwen3-Embedding-0.6B`: documents without a query prompt, 1024 dimensions.

The 2560-dimensional vectors cover names, class labels, predicates, qualifiers, and long attributes. All missing unique texts share one Modal generator and the append-only cache. The encoder loads once and yields completed parts of at most 65,536 texts. Wenceslaus validates each vector/index pair's filenames, SHA-256, input order, global rows, dimension, and finite values, then publishes that part before consuming the next stream result. A failed stream preserves its adopted prefix; rerunning computes only the remaining texts. Dataset manifests include all referenced artifacts for training and evaluation.

### Relational cache and recovery

The shared cache lives at `.ced/text-embeddings/<encoder-key>/` by default. The encoder key includes the model configuration and pinned revisions; incompatible encoders do not share vectors.

| Artifact | Relation or value | Completion boundary |
| --- | --- | --- |
| `index/part-XXXXXX.parquet` | `text_sha256` string, global `row` int64 | Listed in the atomically published cache manifest |
| `parts/part-XXXXXX.safetensors` | `value[part_rows, dimension]` float32 | Paired with the published index; global rows remain stable |
| `manifest.json` | Encoder metadata, total rows, ordered completed parts | Updated after every validated part |
| Dataset `text-<encoder-key>/text-index.parquet` | Owner/field IDs joined to cached vector rows | Final dataset manifest and checksums |

Missing work is a relational anti-join, not a vector scan. The workflow deduplicates requested text hashes, excludes published keys, encodes the remainder, then joins owner IDs back to cached rows. Conceptually:

```sql
SELECT DISTINCT r.text_sha256, r.text
FROM requested_text r
ANTI JOIN published_cache_index c USING (text_sha256);
```

Only manifest-listed indexes participate. Orphan or partial files never count as hits; duplicate incoming or already cached keys fail before publication. Appending never rewrites or renumbers existing vectors, allowing many datasets to reference the same text. Empty missing relations return before paid confirmation or Modal volume creation.

After interruption, rerun the original command without deleting the cache:

```sh
ced encode-text <dataset-id> --provider modal_ensemble --yes
```

Final dataset-local semantic tensors may be rebuilt on CPU, but published GPU vectors are reused. If only the HF upload failed, use `ced publish --dataset <dataset-id>` instead. HF publication is a completed-artifact backup, not an automatic shared-cache or training-run restore service.

Offline verification exercises real synthetic Parquet/Safetensors artifacts with fake Modal runners and volumes, including failed streams and partial checkpoint downloads. It does not launch paid Modal jobs or establish live-cloud performance guarantees.

Six node tokens - name text, BERT class text, learned CURIE prefix, learned category, topology, and training-edge-only `log1p` degree - pass through attention and a residual 32-dimensional bottleneck autoencoder. Identical class labels share cached vectors. The node head composes with the predicate/qualifier autoencoder above, preserving learned direction features and statement reconstruction loss. Heads process at most 4096 owners per chunk.

Prepared schema-2 topology remains reusable; run `ced encode-text` again to create dense schema-1 semantic node artifacts. Legacy sidecar-only dense artifacts require re-encoding.

## Publication encoding

`ced encode-publications` attaches precomputed document embeddings to prepared statements without changing graph topology or splits. The default artifact is the pinned private `glusman-team/medcpt-ae` Parquet at revision `3c923644c682a9664f1409ce07ae4e78b622bcf5`: 128-dimensional, L2-normalized vectors for `PMID`, `PMC`, and `NCT` identifiers. The command uses the local Hugging Face cache by default. `--download --yes` explicitly permits the 20,449,885,518-byte download on wenceslaus and verifies the pinned size and SHA-256 before use.

For each statement, CED mean-pools resolved publication vectors and computes `log1p` of the distinct cited-publication count as evidence strength. Missing IDs and unsupported sources, including DailyMed, contribute a zero vector while retaining their citation in evidence strength. A bias-free learned projection adds these features to the existing relation vector, so statements with no publication evidence retain the original statement-feature path. Publication tensors are non-persistent model buffers: they move to the training device but are not duplicated into checkpoints. Modal transfers them as shared dataset artifacts for training and evaluation.

Publication features change the training configuration hash. Prepare and encode the dataset before starting a new run; checkpoints created before publication encoding are not resumed into the new model contract.

## Reproducible deliverable A/B analyses

The analysis pipeline implements family clustering/datamaps (A) and global/family-conditioned treatment association scoring (B). It does not implement deliverable C explanations. It requires prepared dataset schema 4 or newer, at least five distinct full-model checkpoints for a paper run, non-random semantic features, and an explicit canonical CED CURIE. Set the latter in untracked machine configuration after checking the fullmap mapping:

```sh
export CED_ENTITY_ID=PREFIX:IDENTIFIER
```

Prepare a separate treatment-free dataset before training comparison checkpoints. Treatment and management statements are removed before feature preparation, splitting, negative sampling, and training, rather than only during inference.

```sh
uv run --no-sync ced prepare <snapshot-id>
uv run --no-sync ced prepare <snapshot-id> --treatment-free
uv run --no-sync ced encode-text <dataset-id> --provider modal_ensemble --yes
uv run --no-sync ced encode-attributes <dataset-id> --provider modal_ensemble --yes
uv run --no-sync ced train <dataset-id> --seed 20261110 --yes
# Repeat for the prespecified seeds and the treatment-free dataset.
```

Run analysis on `wenceslaus`. Only hidden-state/scoring inference runs on Modal; extraction, clustering, ranking, calibration, stats finalization, and figures stay on the machine. Existing validated analyses and completed per-seed inference are reused.

```sh
uv run --no-sync ced analyze run-seed-1 run-seed-2 run-seed-3 run-seed-4 run-seed-5 \
  --treatment-free-run free-seed-1 --treatment-free-run free-seed-2 \
  --treatment-free-run free-seed-3 --treatment-free-run free-seed-4 \
  --treatment-free-run free-seed-5 --yes
uv run --no-sync ced figures <analysis-id>
uv run --no-sync ced publish --analysis <analysis-id>
```

`analyze` prints the local report path and `evaluation/inference-stats.parquet`. Each `runs/<run-id>/inference-stats.json` records device, checkpoint/request hashes, row counts, timing, memory, downloaded bytes, and artifact checksums. Candidate and calibration request parquet files freeze declared pools and deterministic negatives before paid inference.

### Stable analysis artifacts

Each `.ced/reports/<analysis-id>/` is content-versioned and immutable after completion. A partial directory preserves completed seed downloads for resume. The manifest contains SHA-256, byte size, row count, and table identity for every artifact.

| Path | Contents |
| --- | --- |
| `schemas.json` | Explicit Arrow fields, nullability, parquet paths, and HF configs |
| `inputs/` | Frozen candidate/calibration requests and empty embedding-only requests |
| `runs/<run-id>/` | Exact-ID Parquet node embeddings, raw scores, checksums, stats |
| `families/` | Profiles, clinical fractions, assignments, stability, co-assignment, assignment frequencies, evidence |
| `datamap/` | UMAP coordinates and exact entity-selection rules |
| `treatments/` | Candidate/regulatory metadata, observed evidence, exclusions, global/family rankings, novel shortlists, procedures, scorecards |
| `evaluation/` | Calibration predictions/metrics/bins, personalization comparison, inference stats |
| `paper/` | Reproducible PNG/PDF figures, three CSV tables, analysis summary |

Full rankings retain `applied_to_treat` and `treats` separately, raw-score mean/standard deviation across seeds, context deltas, ranks, calibration-scope scores, evidence IDs, regulatory status, and safety flags. Novel shortlists exclude known associations and contraindication-flagged candidates. Unknown regulatory or safety status is not called unapproved or safe. Calibrated values are association probabilities only; insufficient validation support produces null probabilities with an explicit status.

`ced figures <analysis-id>` reads only stored parquet and `analysis-configuration.json`. It never loads a checkpoint, rebuilds a dataset, recomputes UMAP, or invokes Modal. Figure changes therefore leave frozen input/score checksums unchanged.

### Hugging Face splits

`ced publish --analysis` places the report under `analysis/<analysis-id>/` in the existing `SkyeAv/ced` dataset and regenerates one card covering graph, encoded, and analysis artifacts. Each table has an analysis-specific config and a split matching its directory:

```python
from datasets import load_dataset

features = load_dataset("SkyeAv/ced", "analysis-<analysis-id>-family-features", split="families")
rankings = load_dataset("SkyeAv/ced", "analysis-<analysis-id>-family-treatment-rankings", split="treatments")
```

Raw per-seed scores and embeddings include `run_id`. The same dataset contains the schemas and data needed to reproduce every figure without another model run.

### Clustering implementation

Family-size weighting (`n`, `sqrt_n`, or `1`) is applied inside deterministic weighted k-means++ fitting, with multiple initializations, five or more model seeds for paper runs, bootstrap family resampling, and leave-one-family-out resampling. Cluster IDs are aligned by maximum overlap. k is selected by the prespecified `0.5 * mean_ARI + 0.3 * scaled_silhouette + 0.2 * parsimony` rule on the primary full-graph view only.

cuML was evaluated rather than added as a dependency. Current [cuML KMeans](https://docs.rapids.ai/api/cuml/stable/api/generated/cuml.cluster.KMeans/) supports `sample_weight`, and [cuML UMAP](https://docs.rapids.ai/api/cuml/stable/api/generated/cuml.manifold.UMAP/) is available, but 24-family weighted fits and their many resamples are dominated by GPU launch/transfer overhead. CPU weighted k-means is the efficient reproducible choice here. Reassess GPU UMAP only with a measured, much larger neighborhood workload.

## Development

Keep code typed, concise, Ruff-formatted, and Pyright-clean. Use PyTorch for model and matrix math. NumPy and Arrow handle in-memory arrays and DuckDB handoff, with conversion to Torch tensors before computation. Persist topology, feature, batch, and embedding tensors as `.safetensors` files read through `TensorRef`; reserve Parquet for tabular KG data, vocabularies, and indexes. Preparation streams DuckDB results and never iterates per statement. Tests must remain offline and hermetic unless explicitly marked and approved.
