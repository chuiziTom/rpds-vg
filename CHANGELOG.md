# Changelog

## [0.3.0] - 2026-11-22

### Features
- v2 Phase 0 code audit and bug fixes: one-relation-per-anchor assignment, nearest-neighbour ranking, front/behind uncertainty, `uncertain_margin`, all-auxiliary-region anchor matching, and versioned cache invalidation.
- Added `src/rpds/evaluation/anchor_matching.py`, `scripts/audit_multi_anchor_v2.py`, `scripts/eval_anchor_recall_v2.py`, and 29 new unit tests (94 total).
- Corrected Anchor Recall on cached v1 detections: 89.09% over 165 matched auxiliary GT anchors (v1 regions[1]-only: 83.70%).

### Design Rationale
- Relation phrases are extracted as spans and assigned once using local grammar (pre/post modifiers, coordination, proximity), instead of scanning overlapping pre/post text windows.
- `nearest` ranks semantically compatible candidates by distance and is scale-invariant; strict semantic filtering keeps attribute-conflicting instances out of the ranking pool.
- `front/behind` stays in the parse for reporting but is marked geometry-unsupported; it cannot produce a high-confidence distractor.
- Cache keys now include parser, detector, SAM, SigLIP2 and role-assignment versions plus the full role config; old per-sample caches are invalidated.

### Notes & Caveats
- Phase 0 did not implement SigLIP2 or feature-level gating, and did not rerun AerialVG or any perception model.
- Candidate counts remain high (22.53 target / 25.25 anchor); attribute-aware disambiguation is the Phase 1 task.
- The first-round 150-sample evaluation set was used only for Phase 0 diagnostics and vocabulary-gap inspection; it must be excluded from the v2 confirmatory test.

## [0.2.0] - 2026-11-22

### Features
- Completed the training-free RPDS-VG MVE: AerialVG baseline, instruction parsing (rules + Qwen fallback), Grounding DINO detection, SAM 2.1 segmentation, multi-label role assignment, and five image-level conditions.
- Validated the official AerialVG evaluation on the full 4723-sample test split: Top-1 50.67% / Top-5 87.95% (paper: 50.01 / 87.00).
- Added paired bootstrap/sign-test analysis, subgroup analysis, four-case visualizations, and the experiment/implementation/feasibility reports.
- Added 65 unit tests covering geometry, parser direction, role assignment, mask priority, caching and GT isolation.

### Design Rationale
- **Recall-first roles**: Grounding DINO attribute labels are noisy, so attribute conflicts are soft penalties and target/anchor thresholds are low. This keeps 85%/84% candidate recall but produces 22/25 candidates per image.
- **Two-pass GT isolation**: all five predictions are generated before any evaluation metadata is loaded.
- **Shared instance cache**: all five conditions reuse the same detections, masks and roles; the random control matches RPDS soft suppression by total weight loss and neutral fill.
- **No feature-level suppression**: deferred because the image-level results do not support investing in a trainable module yet.

### Notes & Caveats
- Final verdict: **NO-GO** for the current training-free image-level RPDS. H1 and H3 are unsupported; H2 is only partially supported (relation/small-target/3–5 candidate subgroups) and not significant overall.
- The 150-sample evaluation is stratified and exploratory; the full test split was used only for baseline validation.
- Six of 150 instructions required the terminal-punctuation workaround; one sample had no target candidate and skipped suppression.
- The custom deformable-attention CUDA extension remains uncompiled; latency uses the verified PyTorch fallback.
- Dataset access is gated and non-commercial; data/weights/tokens are not committed.

## [0.1.0] - 2026-11-22

### Features
- Initialized the RPDS-VG MVE project skeleton (configs, scripts, src package layout, reports).
- Added `scripts/check_environment.py`, a dependency-tolerant environment probe that records GPU, CUDA/PyTorch, packages, disk, Hugging Face access and asset hashes.
- Verified the official AerialVG checkpoint and single-image inference on the RTX PRO 6000 Blackwell machine.

### Design Rationale
- Reuse the existing, already-validated `aerialvg_env` venv instead of rebuilding a conda environment while conda channels are unreachable.
- Link the upstream AerialVG repository and checkpoint instead of copying 725MB of weights into the project.
- Keep all configuration paths relative to the project root; the official config's author-specific absolute BERT path is overridden at adapter level, not by editing upstream code.

### Notes & Caveats
- The AerialVG dataset (`IPEC-COMMUNITY/AerialVG`) is gated and currently blocks Phase 1 batch experiments until the user accepts the non-commercial terms and provides an HF token.
- `huggingface.co`, `github.com` and `conda.anaconda.org` are unreachable from this machine; `hf-mirror.com`, ModelScope and the Aliyun PyPI mirror work.
- The custom deformable-attention CUDA extension is not compiled (system nvcc 12.0 cannot target sm_120); inference uses the numerically verified PyTorch fallback.
