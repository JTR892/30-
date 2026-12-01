# Research agreement v0.7 · data-sized design 2026-11-29

## Objective
Study how spatial attention affects multiclass clustering of supplied weld-region radiographs in a source-reference-screened population. Original directory/XML references may select eligibility; good is the researcher-defined no-defect reference. Learning receives images only, with references compared after outputs are frozen. The v0.7 design proposes source-group 60/10/30 partitions, nested 25/50/100% training sizes, disclosed known K=9 and matched/common-fit analyses. Counts are planning arithmetic, not existing splits. This is empirical work, not a new attention mechanism or established causal explanation.

## Evidence discipline
- Never invent counts, paths, metrics, citations, logs, permissions or publication/sync status. Separate measured facts, researcher statements, literature claims, designs and hypotheses.
- Raw industrial images, XML, user literature PDFs, real paths, filenames, hashes and private manifests stay outside public Git. Publish code and aggregate conclusions only.
- A full structural audit is not professional defect-label certification. The 2026-11-29 user instruction defines good as the study no-defect reference; disclose this source rather than calling it independent visual or industrial certification. Missing XML outside that explicit population does not create a normal label. Weld region is provisionally auxiliary; other-defect labels remain heterogeneous until defined.
- The researcher defers industrial acceptance standards and acceptance grades: they are outside the current clustering study and are not entry gates for engineering or research pilots. Record industrial origin as the researcher-supplied provenance statement. Source-component isolation, reproducible reference definitions and test-access controls remain research requirements. Do not turn the deferred standards into a request for renewed user approval.
- Retain negative/null findings, conflicts and audit history. Do not fix labels, resize boxes or remove original files silently.
- Pixel-unique files are not independent welds. The same weld/source film/duplicate component must stay in one partition. Unknown provenance must remain unknown; do not replace this with image-only random splitting and call it independent.
- Source labels may determine candidate eligibility as authorized on 2026-11-29. Disclose this label-assisted dataset construction. After eligibility is fixed, no class labels, class-bearing paths, filenames, XML or source TIFF text metadata enter representation training, PCA/K-means fitting, checkpoint or hyperparameter selection. Size subsets are sampled without reference labels within the fixed pool unless a further design change is explicitly recorded. Disclose externally supervised pretraining.
- The model-facing cache contains opaque IDs and lossless uint16 arrays, with a separate private reference mapping. Existing pixel marks are not automatically removed or claimed absent. A masked candidate cache is not a train/test split or authorization for a data-dependent pilot.
- Screening cycles precede protocol/results freezing. Post-training disagreement is not proof that a reference label is wrong. Any later reference correction needs independent evidence and a new version, not relabeling to agree with clusters.
- No training, PCA/K-means fitting, checkpoint selection or tuning on a frozen final test. This receipt was a prepartition audit of all supplied directories, including their labels; the supplied train/val/test folders are not an untouched final test.
- Before data-dependent pilots, freeze a separate pilot protocol defining allowable training/cluster-fit images and prohibiting final-test access. Freeze the final protocol after pilot evidence and before final runs. Current gates are not passed.
- On 2026-12-02 the researcher authorized prioritizing real training with the received files. The separately registered FC-P01 studies a fixed existing cohort. Representation updates and center fitting use that cohort, and descriptive reference comparison follows output freeze. The run has no independent evaluation role. Keep outside images and all per-image references unavailable to the learning process, preserve unknown physical provenance, and register these runs outside the v0.7 source-independent matrix. [FC-P01 protocol](docs/FIXED_CORPUS_PILOT_2026-12-02.md)
- Heatmaps, geometry and perturbation are different evidence levels. They alone do not prove a causal mechanism. Mean gray level is not measured exposure. Dimensions alone do not establish crop lineage.

## Current evidence and entrypoints
- Local receipt/audit exists; actual path is only in ignored `config/paths.local.json`.
- Versioned private outputs: `reports/audit/`; all image/XML records, figures and detailed issues remain ignored.
- Public aggregate: `docs/DATA_AUDIT_2026-11-27.md`; code review: `docs/CODE_REVIEW_2026-11-27.md`.
- `python -m weldstudy.xml_audit --root /actual/root --config config/xml_audit.local.json --out reports/audit/NEW_VERSION`
- `python scripts/verify_xml_audit.py --root /actual/root --audit reports/audit/VERSION`
- `python scripts/check_content_overlap.py --root /actual/root --audit reports/audit/VERSION` (limited candidate search, not full near-duplicate/provenance verification).
- `python -m unittest discover -s tests -v`
- `python -m weldstudy.protocol --config config/protocol.json` (current DRAFT must exit 2).
- `python -m weldstudy.prepare --audit reports/audit/VERSION --root /actual/root --out reports/audit/NEW_SCREEN_VERSION --model-view work/masked-pool/NEW_VERSION`
- `make split` and the legacy split CLI remain disabled. Binary helpers are retained only for historical synthetic tests, not authorized formal partitioning.
- `config/protocol.legacy_v0.4.json`, `config/protocol.legacy_v0.5.json` and `config/protocol.legacy_v0.6.json` are archival. Active config is v0.7 DRAFT. Reference classes, ratios and known-K rule are specified as design choices. Source-qualified splits, real Pilot validation and budgets remain pending. `docs/EXPERIMENT_DESIGN_v0.7.md` and `config/experiment.v0.7.draft.json` define the current plan. Original audit/annotation/selection artifacts remain versioned.
- Source relations and investigated pair coverage are recorded in `docs/SOURCE_SURVEY_2026-11-30.md`. Source qualification is still unverified. The paired encoder, contrastive updates, frozen-output scoring, geometry and checkpoint recovery have run on generated arrays on CPU and MPS. See `docs/EVALUATION_AND_REPRODUCTION_2026-11-30.md` and `make test-network`.
- Independent real-image pilot draft: `docs/PILOT_PROTOCOL_DRAFT_v0.7.md`. Freeze actual source-qualified scopes, access and settings before executing it.
- Manuscript: `paper/main.tex`; build `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex` in `paper/`. Generic skeleton, not official journal template.

## Verification and change control
Run relevant tests after audit/split changes. Preserve audit versions, label dictionaries, exclusions, seeds, coordinate conventions and scripts/hashes. Interpret the current envelope rejection as a provisional continuous-coordinate check: equal endpoints may mean one pixel under an inclusive convention. Do not silently convert conventions.

Per the researcher's November 30 instruction, complete weekly checks within the project and record the actual evidence and results. Advance a dependent task when its inputs and scientific prerequisites are verified. Independent tasks may run in parallel. Treat stage dates as planning targets and update the schedule using actual resources and review time. The supervisor handles final acceptance. The [weekly rules](docs/WEEKLY_DELIVERY_PLAN_2026-11-29.md) and [record template](docs/WEEKLY_ACCEPTANCE_RECORD_TEMPLATE.md) cover the internal checks and December 19 submission.

A final protocol requires reviewed taxonomy, source-connected groups, duplicate/near-duplicate resolution, permission, valid pilot and training implementation, frozen split and analysis, and locked final evaluation. Administrative flags do not substitute for reviewed artifacts. Post-test changes are exploratory and cannot overwrite primary results.

Every literature update must synchronize registry, relevant comparison table, bibliography/manuscript to the authorized GitHub repository as applicable; verify the remote commit and report failure. Organization status and access/reading depth are distinct. For L06 and L13–L17 retain existing records and do not revisit solely for additional verification unless the user changes that instruction.
