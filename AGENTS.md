# Research agreement v0.6 · researcher clarification 2026-11-29

## Objective
Study how spatial attention affects multiclass clustering of supplied weld-region radiographs in a source-reference-screened population. The researcher explicitly authorizes using original directory categories and XML to select candidate defect types and defines good as the study no-defect reference category. After eligibility selection, learning receives images only, with reference labels reserved for comparison after results are frozen. Compare low/mid/high unlabeled training sizes; final split, K and budgets remain pending. This is empirical work, not a new attention algorithm or a demonstrated causal mechanism.

## Evidence discipline
- Never invent counts, paths, metrics, citations, logs, permissions or publication/sync status. Separate measured facts, researcher statements, literature claims, designs and hypotheses.
- Raw industrial images, XML, user literature PDFs, real paths, filenames, hashes and private manifests stay outside public Git. Publish code and aggregate conclusions only.
- A full structural audit is not professional defect-label certification. The 2026-11-29 user instruction defines good as the study no-defect reference; disclose this source rather than calling it independent visual or industrial certification. Missing XML outside that explicit population does not create a normal label. Weld region is provisionally auxiliary; other-defect labels remain heterogeneous until defined.
- Retain negative/null findings, conflicts and audit history. Do not fix labels, resize boxes or remove original files silently.
- Pixel-unique files are not independent welds. The same weld/source film/duplicate component must stay in one partition. Unknown provenance must remain unknown; do not replace this with image-only random splitting and call it independent.
- Source labels may determine candidate eligibility as authorized on 2026-11-29. Disclose this label-assisted dataset construction. After eligibility is fixed, no class labels, class-bearing paths, filenames, XML or source TIFF text metadata enter representation training, PCA/K-means fitting, checkpoint or hyperparameter selection. Size subsets are sampled without reference labels within the fixed pool unless a further design change is explicitly recorded. Disclose externally supervised pretraining.
- The model-facing cache contains opaque IDs and lossless uint16 arrays, with a separate private reference mapping. Existing pixel marks are not automatically removed or claimed absent. A masked candidate cache is not a train/test split or authorization for a data-dependent pilot.
- Screening cycles precede protocol/results freezing. Post-training disagreement is not proof that a reference label is wrong. Any later reference correction needs independent evidence and a new version, not relabeling to agree with clusters.
- No training, PCA/K-means fitting, checkpoint selection or tuning on a frozen final test. This receipt was a prepartition audit of all supplied directories, including their labels; the supplied train/val/test folders are not an untouched final test.
- Before data-dependent pilots, freeze a separate pilot protocol defining allowable training/cluster-fit images and prohibiting final-test access. Freeze the final protocol after pilot evidence and before final runs. Current gates are not passed.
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
- `config/protocol.legacy_v0.4.json` and `config/protocol.legacy_v0.5.json` are archival. Active config is v0.6 DRAFT; final taxonomy/K/budgets and qualification gates remain pending. The original taxonomy/annotation drafts are preserved; the new selection policy records the researcher clarification.
- Training, geometry and semantic-analysis pipelines are not implemented or validated. Synthetic tests are not real performance evidence.
- Manuscript: `paper/main.tex`; build `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex` in `paper/`. Generic skeleton, not official journal template.

## Verification and change control
Run relevant tests after audit/split changes. Preserve audit versions, label dictionaries, exclusions, seeds, coordinate conventions and scripts/hashes. Interpret the current envelope rejection as a provisional continuous-coordinate check: equal endpoints may mean one pixel under an inclusive convention. Do not silently convert conventions.

A final protocol requires reviewed taxonomy, source-connected groups, duplicate/near-duplicate resolution, permission, valid pilot and training implementation, frozen split and analysis, and locked final evaluation. Administrative flags do not substitute for reviewed artifacts. Post-test changes are exploratory and cannot overwrite primary results.

Every literature update must synchronize registry, relevant comparison table, bibliography/manuscript to the authorized GitHub repository as applicable; verify the remote commit and report failure. Organization status and access/reading depth are distinct. For L06 and L13–L17 retain existing records and do not revisit solely for additional verification unless the user changes that instruction.
