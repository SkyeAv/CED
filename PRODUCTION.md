# CED production decisions and limitations

Scope: DELIVERABLES A and B only. Deliverable C is explicitly deferred. No HF
upload is authorized for this run. Use `--no-upload` on `build`, `prepare`,
and `encode-text`; these commands currently publish unless explicitly disabled.
`analyze` writes local artifacts and does not upload.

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

- Resolve the primary fullmap symlink before lookup so Rust can find its sibling
  shards. Reuse the installed fullmap; never download/build it here.
- Canonical node merging now orders mapping status deterministically. Previously
  tied native IDs could alternate between `fullmap` and `source_native` across
  builds. The canonical adapter version was increased to invalidate earlier snapshot identities.
- Run CPU work on wenceslaus with all worker/thread limits set to at most four
  and `PYTHONUTF8=1`. The host's legacy locale otherwise corrupts UTF-8 YAML
  reads in dependencies. Long jobs run in tmux; use detached `new-session -d`
  plus a blocking `wait-for`, an exit file, and a hard orchestration timeout.
- A first clinical build accidentally reached the default HF create-repository
  call; the server rejected it with 401 before any upload. No artifact was
  uploaded. Subsequent builds explicitly use `--no-upload`. This operational
  error is recorded rather than presented as an upload-free command history.

## Compute and scientific scope

The hard Modal allowance is $30. Do not change it. Record actual billing around
paid batches and reserve final training/evaluation capacity before optional
sweeps. Validation exact filtered Hits@10 is primary; MRR is secondary. Unknown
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
