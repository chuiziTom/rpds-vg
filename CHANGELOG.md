# Changelog

## [0.5.0] - 2026-12-01

### Features
- **R0.2 attention-guided query re-ranking** — the final Go/No-Go experiment of the
  training-free attention line. The frozen AerialVG's own Top-5 candidates are re-ordered
  using the H2 target-token attention of HCA layer 5, with an area-corrected enrichment
  score `S(b) = log((M_b+eps)/(N_b/N+eps))` and a rank-level fusion `Q = Q_o + lam*Q_a`.
- New `src/rpds/reranking/`: `evidence.py` (single-forward capture of layers 4 and 5),
  `enrichment.py` (multi-scale box evidence + area correction + rank primitives),
  `rank_fusion.py` (methods, controls and the random-attention null), `stats.py`
  (paired bootstrap, exact McNemar, permutation test).
- New `scripts/r02/`: manifest builder with full historical-image exclusion, Phase-0 gate,
  one-pass inference, validation/test analysis with a frozen-config contract, subgroup
  analysis and figures.
- New `configs/r02_reranking.yaml` (frozen before the test split was touched) and
  `reports/R02_reranking_report.md` (12 sections + the "what does a failure prove" section).
- 36 new unit tests (191 total, all passing): layer/head targeting, multi-scale coordinates,
  cxcywh/xyxy, mass, area correction, uniform-attention invariance, rank fusion, tie
  stability, random-control reproducibility and correspondence-only permutation,
  candidate-set invariance, GT isolation.

### Results
- Validation (200 new image-disjoint samples): original Top-1 0.520 / mIoU 0.4696 →
  frozen `fusion_L5_lam1.0` 0.570 / 0.5126 (+5.0 pp / +0.043); the random-attention null
  (100 permutations) has mean 0.3837 and 95th percentile 0.4302, so the real ordering is at
  the 100th percentile.
- Held-out test (300 new image-disjoint samples, evaluated once): original Top-1 0.5133 /
  mIoU 0.4606 → reranked **0.5367 / 0.4776** (**+2.33 pp / +0.0171**).
  Paired 95% CI for Top-1 is **[-0.0100, +0.0567]**, exact McNemar **p = 0.21**, mIoU
  permutation p = 0.226. Top-5 Hit and Best-of-5 IoU are unchanged by construction.
- **Decision: NO-GO.** Top-1 gain (2.33 pp) is below the pre-registered 3 pp, the CI crosses
  zero and McNemar is not significant, although mIoU and the null-distribution checks pass.

### Design Rationale
- R0.2 deliberately does **not** touch the model: the attention is a read-only signal used
  for selection, because R0.1 showed that reallocating it does not move the metric.
- Rank-level fusion is used instead of adding the two scores, because the model score and the
  attention enrichment live on different scales; `lam=0.25` therefore never changes the order,
  which is a documented mathematical property rather than a bug.
- The random control fixes the R0.1 defect: it permutes **only** the box ↔ score
  correspondence, keeping the candidate set, the model scores and the attention values intact.
- Area correction uses token counts rather than geometric area, because the four FPN levels do
  not give a uniform token density; under uniform attention the enrichment is exactly 0 for
  every box size (unit-tested).

### Notes & Caveats
- All 570 images used by earlier experiments are excluded from both new splits
  (val↔test overlap 0, one instruction per image).
- The effect halves from validation (+5.0 pp) to test (+2.33 pp) — the expected optimism of
  selecting one configuration out of six on validation.
- On the test split the *unselected* attention-only variant scores slightly higher
  (0.5433) than the frozen fusion (0.5367), which by itself shows that differences of this
  size are within noise.
- The method fixes 15 and breaks 8 samples; it fixes **zero** of the 31 failures whose Top-5
  contains no correct box, which is both the method's boundary and the strongest evidence
  against ground-truth leakage.
- Same MSDeformAttn PyTorch fallback as R0.1, so latency is comparable only between conditions.

## [0.4.0] - 2026-12-01

### Features
- **R0.1 role-aware, relation-preserving attention reallocation (R2AR).** Training-free
  intervention on AerialVG's cross-modal attention (`attn_probs_l`) at the last HCA block
  (`transformer.encoder.fusion_layers[5].attn`), with six conditions A–F (original, global
  sharpening, visual sink suppression, role-only, role+relation, random relation prior).
- New `src/rpds/attention/` package: `capture.py` (source-preserving instrumentation),
  `token_roles.py` (parser → WordPiece role mapping), `spatial_prior.py` (multi-scale token
  geometry, relation kernel, role/relation priors), `reallocation.py` (R2AR operators),
  `metrics.py` (online attention diagnostics), `gt_roles.py` (GT-side reduction).
- New `src/rpds/model_runner.py` (single-GPU AerialVG inference with a 35 % memory cap),
  `src/rpds/evaluation/selection.py` (top-k selection + GT guard), `src/rpds/common.py`.
- New scripts under `scripts/r01/`: architecture audit, manifest builder, reallocation runner,
  diagnostic runner, analysis, diagnostics reduction, attention-map extraction,
  visualisation, environment snapshot, baseline-reproduction check, third-party bootstrap.
- New `configs/r01_attention.yaml` with the frozen R0.1 hyper-parameters.
- ~90 new unit tests (155 total, all passing) covering instrumentation identity, attention
  shape/normalisation, padding, multi-scale geometry, left/right/above/below direction
  (including mirror and transpose checks), role mapping, condition semantics, random-control
  determinism and GT isolation.
- New artefacts: attention diagnostics (17 832 rows), intervention attention mass,
  per-sample / paired / stratified metrics, 7 figures, architecture audit, diagnostic report
  and feasibility assessment.

### Results
- Instrumentation is **bit-exact**: capture-only inference reproduces the baseline exactly
  (`max|Δlogits| = 0`, `max|Δboxes| = 0`, 20 samples).
- The new pipeline reproduces the previous round's validated baseline on the full-test dump
  (200/200 samples matched, median `|Δ top-1 box| = 1.05e-6`).
- Held-out test (200 image-disjoint samples), Top-1 / Top-5 / mIoU:
  A 53.0 / 89.0 / 0.4723 · B 51.5 / 88.0 / 0.4592 · C 53.0 / 89.0 / 0.4723 ·
  D 54.0 / 87.5 / 0.4814 · **E 52.0 / 88.5 / 0.4660** · F 52.0 / 89.5 / 0.4630.
- E vs A: −1.0 pp Top-1 (95 % CI [−3.5, +1.5]), −0.0063 mIoU ([−0.028, +0.016]).
  E is significantly *worse* than A on val mIoU, worse than the random control F on val
  (p = 0.016) and worse than the role-only variant D on test.
- **Decision: NO-GO.** The method is implementable and directionally correct at the attention
  level (D/E raise target-box attention 17.4 % → 21.8 % / 19.8 %, while the random control
  lowers it to 14.6 %) but the change does not transfer to the grounding metric.

### Design Rationale
- The intervention is confined to `attn_probs_l` (text→visual) after the softmax and before
  the dropout, so `attn_probs_v`, all Q/K/V projections, all weights and the visual feature
  stream stay bit-identical. This is verified by a unit test and by the identity gate.
- Only the last HCA block is touched, as mandated by the task book; the diagnostic
  afterwards showed that this is the layer at which target-role specificity is *weakest*
  (1.14× over the all-token control versus 2.8× at layer 0) — a finding that is reported but
  was not used to change the pre-registered configuration.
- The relation kernel is evaluated exactly in a reduced space of coordinate groups
  (≤ ~300 distinct x/y values instead of 20 906 tokens), which is why the intervention adds
  < 1 % latency instead of the ~40 % of a naive N×N kernel.
- `similarity_update`'s hard-coded `num_heads = 4` is dead code (`bs` is never used); the real
  head count is `nhead // 2 = 4`, and the two numbers only coincide. Documented and unit-tested.

### Notes & Caveats
- Splits are stratified (50 % single-anchor directional) and image-disjoint; absolute numbers
  are not comparable to the paper or to the full-test baseline of v0.2.0.
- The prior-round manifests (`results/eval_manifest.csv`, `results/debug_manifest.csv`) were
  recovered from the repository, and their 170 images are excluded from **both** new splits
  (realised overlap 0).
- The compiled MSDeformAttn CUDA op is unusable in this environment (built for CUDA 11, no
  toolkit to rebuild); upstream's exact PyTorch reference implementation is used. Predictions
  agree with the native-kernel baseline to 1e-6, but absolute latency is not the published one.
- No training, no weight update, no hyper-parameter search, single GPU only.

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
