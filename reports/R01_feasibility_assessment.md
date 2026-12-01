# R0.1 — Feasibility Assessment
## Role-aware, Relation-preserving Attention Reallocation (R2AR) for AerialVG

**Round:** RPDS-VG R0.1 (minimal feasibility experiment, no training, frozen weights)
**Date:** 2026-12-01
**Branch:** `exp/r0.1-attention-reallocation`
**Decision: NO-GO**

---

## 1. Executive Summary

This round moved the research position out of pixel space (the NO-GO of the
previous, image-level round) into the model's own cross-modal attention. The
question was simple: *does AerialVG put its visual attention in the wrong
places, and can we fix it at inference time by re-allocating the text→visual
attention according to the role of each word (target / anchor / relation)?*

We built the full instrument first: an exact, source-preserving interception of
`attn_probs_l` in the last HCA block, a text-only rule parser for roles, a
multi-scale visual-token geometry, a role prior, a relation prior and a random
prior control, plus six conditions A–F on two image-disjoint 200-sample splits.

**What we found**

1. The model *does* have a diagnosable attention problem: on failures only
   8.6 % of target-token attention lands inside the ground-truth target box,
   versus 23.1 % on successes. One head (H2) carries 6.2× more target-directed
   attention than the weakest head. The top 1 % of visual tokens absorb 60 % of
   the attention mass.
2. But the problem is **not role-specific** (an All-token control shows the same
   2.7× success/failure contrast), the **anchor role is not encoded** at the
   intervention layer (6.1 % in the anchor box vs 5.8 % for arbitrary tokens),
   and the instructed **spatial relation is absent** from attention:
   relation consistency R = 0.466, i.e. chance.
3. Nevertheless the intervention *works at the attention level*: role-aware
   reallocation raises target-box attention from 17.4 % to 21.8 % (D) / 19.8 %
   (E), while the randomised control *lowers* it to 14.6 %.
4. It does **not** transfer to localisation. On the held-out test split
   E (Role+Relation) is 52.0 % Top-1 / 0.4660 mIoU versus 53.0 % / 0.4723 for the
   untouched model; the paired 95 % CI of the difference is
   [−3.5, +1.5] pp (Top-1) and [−0.028, +0.016] (mIoU). On validation E is
   significantly *worse* than A on mIoU (CI [−0.032, −0.0002]).
5. E is **not better than the role-only variant D** (test: D − E = +2.0 pp,
   CI [+0.5, +4.0] pp), and **not better than the random control F**
   (validation: F − E = +3.5 pp, p = 0.016; test: no difference).
   On validation E is even beaten by plain attention sharpening (B − E = +3.0 pp).

**Verdict.** The R0.1 hypothesis chain fails at its second link. Attention
reallocation is implementable, measurable and directionally correct, but the
relation-aware prior adds no value over a role prior, over a random prior, or
over doing nothing, and it does not improve the final grounding metric. Per the
pre-registered criteria of the task book (§14.3, criteria 3/4/5/6 and partially
2) this is a **NO-GO**. The next round should not scale this method; §13 proposes
one narrower direction that the diagnostics actually support.

---

## 2. Environment

| item | value |
|---|---|
| host | `s8030`, 96 CPU, 94 GB RAM, 4× NVIDIA RTX 5090 32 GB |
| GPU used | **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`), `torch.cuda.set_per_process_memory_fraction(0.35)` |
| peak GPU memory | **1 911 MB** (of a 32 607 MB card; the 35 % cap = 11.4 GB was never approached) |
| concurrent jobs | `igta-r10` (16.6 GB on GPU 1, contexts on 0/2) and a CPU-only `ICR-MER` training — **untouched**; GPU 0 utilisation stayed at 0–65 % |
| driver / CUDA runtime | 595.99.02 / CUDA 13.2 (driver), torch built for CUDA 12.8 |
| python | 3.10.22 |
| env | `~/venvs/rpds-r01` — a venv (`--system-site-packages`) over the existing conda env `igta-r10`; no existing environment was modified, no package was upgraded |
| torch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| transformers / timm / numpy | 4.48.1 / 0.9.16 / 1.26.4 |
| experiments started / finished | 2026-12-01 15:05 (inspection) · 16:50–17:16 (runs) · 17:30 (analysis) |
| new downloads | `aerialvg.pth` (725 198 638 B, sha256 `f563437f…`) from `Ideallll/AerialVG`; `nvidia-cuda-nvcc-cu12` into the venv. Dataset was already on disk. |
| `/data` | **read-only**; nothing created, moved or deleted |
| model weights | **never modified** (all parameters `requires_grad_(False)`, `model.eval()`) |

**Known environment deviation — MSDeformAttn.** The compiled
`MultiScaleDeformableAttention` shipped with the upstream repository was built
against CUDA 11 and cannot be imported here (`libcudart.so.11.0` missing); the
machine has no CUDA toolkit to rebuild it. Upstream's own exact reference
implementation (`multi_scale_deformable_attn_pytorch`, bilinear sampling with
identical weights) is used instead. Consequence: predictions agree with the
previous round's *native-kernel* baseline dump to a median of 1.05 × 10⁻⁶
(200/200 samples, 99.5 % below 10⁻³) — so the substitution is numerically
harmless — but **absolute latency is not the published latency**. All latency
numbers below are only meaningful as *ratios between conditions*.

---

## 3. Architecture Audit

Full detail in `reports/R01_attention_architecture_audit.md`. Summary:

| question | answer |
|---|---|
| Is there a usable cross-modal attention entry point? | yes — 6 `BiAttentionBlock`s, one per deformable-encoder layer, **all executed once per forward** |
| Real head count | **4** (`nhead // 2 = 8 // 2`), *not* `args.nheads = 8` |
| Real embed dim | 1024 (`dim_feedforward // 2`), head dim 256 |
| `attn_probs_l` shape | `[B·H, N_text, N_visual]` = `[4, 19, 20906]` for a 750×1333 input |
| Meaning | **text token → visual token** distribution; every row sums to 1.0 |
| `attn_probs_v` | the dual (visual → text); **never modified** in R0.1 |
| Module modified | `transformer.encoder.fusion_layers[5].attn`, all 4 heads |
| Why that one | it is the last HCA module that actually runs; it also has the largest learned text-side layer scale (`max|gamma_l| = 0.179`) |
| `similarity_update`'s `num_heads = 4` | **dead code** (`bs` is assigned and never used); proven statically and by unit test |
| Visual token geometry | `N_visual = Σ_l H_l·W_l`, level-major, row-major inside a level; verified at runtime and against a synthetic grid |
| Effect path of `attn_probs_l` | `delta_l = out_l_proj(attn_probs_l · V_vis)`; `memory_text += gamma_l · delta_l`; the text branch therefore changes while the visual branch stays **bit-identical** |

The upstream repository is **not modified**: the instrumented forward is a
verbatim copy of the upstream body with exactly one hook inserted after
`softmax` and before `dropout`, installed by rebinding the method at runtime and
restored on exit.

---

## 4. Method

### 4.1 Role-aware prior (condition D)

With `A[h,t,p]` the (already softmaxed) text→visual attention of head `h`, and
`T`, `A_t` the sets of target-token and anchor-token indices:

```
M_T(p) = mean_{t∈T} A[h,t,p]            M_A(q) = mean_{t∈A_t} A[h,t,q]
A'[h,t,p] = Norm[ A[h,t,p] · (ε + M_r(p))^γ ]     r = role(t)
```

with `ε = 1e-6`, `γ = 1.0`, `Norm` renormalising over valid visual tokens.
Context / Other tokens keep their original distribution.

### 4.2 Relation-aware prior (condition E, R2AR)

The canonical relation is the **target-frame** one ("where is the target
relative to the anchor"), obtained from the parser's
`anchor.target_relative_to_anchor`; the annotation field is the mirror image and
this was verified empirically on 5.4 k anchor pairs (`on the left` ⇒ anchor.x <
target.x in 99 % of cases).

Compatibility kernel, with `s` the coordinate selected by the relation
(`x` for left/right, `y` for above/below, sign-flipped so that all four share
one formula):

```
G(p,q) = σ( (s_q − s_p − m) / τ )          m = 0.02, τ = 0.05
C_T(p) = Σ_q M_A(q) G(p,q)                 C_A(q) = Σ_p M_T(p) G(p,q)
P_T = Norm[M_T · (ε + C_T)^γ]              P_A = Norm[M_A · (ε + C_A)^γ]
P_R = Norm[P_T + P_A]
```

Target tokens are re-weighted by `P_T`, anchor tokens by `P_A`, relation tokens
by `P_R`; everything else is untouched. `G` depends only on a 1-D coordinate, so
tokens sharing a coordinate give identical results — we group by coordinate
(≤ ~300 distinct values at four levels) and apply a tiny dense kernel there,
which is **exact** and makes the prior essentially free (latency overhead < 1 %).

### 4.3 Controls

| condition | operation |
|---|---|
| **A** Original | no modification (`callback` returns `None`) |
| **B** Global sharpening | `A' = Norm(A^1.25)`, no role, no geometry |
| **C** Visual sink suppression | per head, the top 1 % of `mean_t A[h,t,p]` damped by 0.5, protected by the top 5 % of the target/anchor priors, then renormalised. **This is not a reproduction of IGAR** — it is only a visual-side sink control. |
| **D** Role-only | `M_T` / `M_A` only (no geometry) |
| **E** Role+relation | full R2AR above |
| **F** Random relation prior | identical to E, but the compatibility maps `C_T`, `C_A` are replaced by a fixed pseudo-random spatial permutation seeded from `(sample_key, head, 20261201)` |

### 4.4 Scope and safety guards

* Only the **last** HCA module (layer 5), all 4 heads. Layers 0–4, the text
  encoder, the deformable encoder/decoder and the relation transformer are
  untouched.
* `attn_probs_v`, all Q/K/V projections, all weights: untouched.
* No NaN/Inf: every modified tensor is asserted finite and row-normalised; the
  padded visual tokens keep exactly zero attention.
* Batch size is fixed to 1; a batch > 1 raises.
* Samples whose instruction cannot be parsed to `single anchor + left/right/
  above/below` receive **no relation prior** (and D is skipped if there is no
  anchor at all) — no anchor is ever invented.
* The *same* terminal-punctuation workaround as the previous round is applied
  (one `.` appended when the caption lacks `.`/`?`/`!`, required because upstream
  `bertwarper` crashes otherwise). It is applied identically to every condition,
  so it cannot bias the comparison.

---

## 5. Dataset

| item | value |
|---|---|
| source | `IPEC-COMMUNITY/AerialVG` (already on disk at `~/datasets/AerialVG`, 1.3 GB, 5 000 images) |
| annotation | `vg_val_odvg.jsonl`, `vg_test_odvg.jsonl` (4 723 queries each) |
| official val ∩ test images | **1 896** of 2 946 / 2 970 — confirming the overlap reported in the task book |
| new val split | **200** samples, 200 distinct images, 200 distinct captions |
| new test split | **200** samples, 200 distinct images, 200 distinct captions |
| val ↔ test image overlap in the new manifests | **0** |
| test-only image pool | 1 015 images (test images minus val images minus prior-round images) |
| prior-round exclusion | `results/debug_manifest.csv` (20 images) and `results/eval_manifest.csv` (150 images) recovered from the repository; their union (170 images) is excluded from **both** new splits; realised overlap = **0** in both |
| empty-caption records | 2 val records have an empty caption upstream (unusable); dropped |
| seed | 20261201 |
| one instruction per image | enforced and unit-tested |

Stratification (per split):

| stratum | val | test |
|---|---|---|
| single anchor + left/right/above/below | 100 | 106 |
| single anchor, other relation (top-left, front, …) | 45 | 56 |
| multiple anchors | 30 | 30 |
| attribute-only (no reference object) | 25 | 8 |

Directional coverage in test: left 34, right 31, above 19, below 22 → **106 ≥ 80**,
so the relation-aware condition is evaluated on enough directional samples for
the task book's sufficiency clause.

`small_target` is not a sampling stratum; it is derived from the GT target area
at analysis time (20th percentile of relative area = 8.0 × 10⁻⁴). It contains 32
(val) / 48 (test) samples.

**Role-parse coverage** on the val split: parser status `ok` 87.5 %, target
phrase matches GT region 0 in 90.5 %, anchor phrase matches a GT anchor region in
82.5 %, relation-applicable 50 %. The relation-aware condition E therefore
intervenes on **100 / 200 (val)** and **106 / 200 (test)** samples; D on
175 / 200 and 192 / 200.

---

## 6. Attention Diagnostic

Full detail in `reports/R01_attention_diagnostic_report.md`.

The essential facts (val, condition A, layer 5, head-averaged):

| role | mass in target box | mass in anchor box | mass outside any annotated box | entropy |
|---|---|---|---|---|
| Target | 0.174 | 0.058 | 0.765 | 6.20 |
| Anchor | 0.143 | 0.061 | 0.793 | 6.52 |
| Relation | 0.174 | 0.059 | 0.764 | 6.32 |
| **All tokens (control)** | **0.153** | **0.058** | **0.788** | 6.52 |

* Target-role tokens are only **1.14×** more target-focused than an arbitrary
  token at the intervention layer (they were 2.8× at layer 0).
* Anchor-role tokens are **1.05×** more anchor-focused than arbitrary tokens —
  the anchor role is effectively not encoded at layer 5.
* On failures, target-token mass inside the target box collapses from 0.231 to
  0.086 — but the All-token control collapses identically (0.205 → 0.075).
* Head H2 holds 0.400 of target-box mass versus 0.064 for H1 (6.2×).
* The top 1 % of visual tokens hold 60 % of the head-averaged mass; the mean
  effective token count is 1 404 out of 20 906.
* Relation consistency `R = 0.466` (chance = 0.5), and identical for successes
  (0.464) and failures (0.469): the instructed spatial relation is **not**
  represented in the cross-modal attention at all.

---

## 7. Quantitative Results

### 7.1 Held-out test split (n = 200, image-disjoint, pre-registered configuration)

| Condition | Top-1 | Top-5 | Mean IoU | Latency (ms) | applied |
|---|---:|---:|---:|---:|---:|
| **A Original** | **53.00 %** | **89.00 %** | **0.4723** | 183.0 | 0 |
| B Global sharpening | 51.50 % | 88.00 % | 0.4592 | 177.0 | 200 |
| C Visual sink suppression | 53.00 % | 89.00 % | 0.4723 | 183.3 | 200 |
| D Role-only | **54.00 %** | 87.50 % | **0.4814** | 180.4 | 192 |
| **E Role + Relation (R2AR)** | 52.00 % | 88.50 % | 0.4660 | 181.1 | 106 |
| F Random relation prior | 52.00 % | **89.50 %** | 0.4630 | 181.4 | 106 |

### 7.2 Validation split (n = 200, used for Phase-2 screening only)

| Condition | Top-1 | Top-5 | Mean IoU | Latency (ms) | applied |
|---|---:|---:|---:|---:|---:|
| **A Original** | **60.00 %** | **93.00 %** | **0.5388** | 178.0 | 0 |
| B Global sharpening | 61.50 % | 92.00 % | 0.5510 | 176.0 | 200 |
| C Visual sink suppression | 60.00 % | 93.00 % | 0.5387 | 181.2 | 200 |
| D Role-only | 58.50 % | 92.50 % | 0.5241 | 178.8 | 175 |
| **E Role + Relation (R2AR)** | 58.50 % | 91.50 % | 0.5250 | 179.6 | 100 |
| F Random relation prior | **62.00 %** | 92.50 % | **0.5533** | 179.6 | 100 |

Note the absolute levels differ from the previous round's full-test baseline
(Top-1 50.67 % / Top-5 87.95 %), because both splits are **stratified** toward
harder directional instructions and are image-disjoint; they are not comparable
to the full-split number and are not meant to be.

### 7.3 Attention-side statistics (val, layer 5, mean over heads and samples)

| condition | entropy before → after | KL(orig‖new) | sink mass (top 1 %) | target-role mass in target box |
|---|---:|---:|---:|---:|
| A | 6.52 → 6.52 | 0.0000 | 0.587 | 0.1744 |
| B | 6.52 → 5.53 | 0.1188 | 0.738 | — |
| C | 6.52 → 6.46 | 0.0003 | 0.599 | — |
| D | 6.52 → 5.76 | 0.3228 | 0.681 | **0.2177** |
| E | 6.52 → 5.93 | 0.2705 | 0.662 | 0.1984 |
| F | 6.52 → 6.02 | 0.4170 | 0.630 | **0.1464** |

The attention-level ordering (D > E > A > F for target-box mass) is exactly the
designed one, and F moves attention in the *wrong* direction. This is the one
place where the real prior clearly beats the random control — and it is not
enough to change localisation.

### 7.4 Latency and memory

| | A | E | delta |
|---|---:|---:|---:|
| latency, val | 178.0 ms | 179.6 ms | **+0.9 %** |
| latency, test | 183.0 ms | 181.1 ms | **−1.0 %** |
| peak GPU memory | 1 911 MB | 1 911 MB | ~0 |
| extra tensors allocated | — | 4×19×20 906 ≈ 6.4 MB per buffer, a few buffers | < 100 MB |

The 15 % latency budget and the ~1 GB memory budget were both satisfied with
room to spare.

---

## 8. Statistical Analysis

Paired bootstrap (4 000 resamples, 95 % percentile CI), two-sided exact sign test
and sign-flip permutation test (10 000 permutations) over the 200 paired
samples. Full tables: `results/r01_attention/paired_metrics.csv`.

| comparison | metric | Δ | 95 % CI | sign p | perm p |
|---|---|---:|---|---:|---:|
| E vs A (test) | Top-1 | −1.0 pp | [−3.5, +1.5] pp | 0.73 | 0.73 |
| E vs A (test) | mIoU | −0.0063 | [−0.0283, +0.0163] | 0.70 | 0.69 |
| **E vs A (val)** | Top-1 | −1.5 pp | [−3.5, +0.0] pp | 0.25 | 0.25 |
| **E vs A (val)** | mIoU | **−0.0138** | **[−0.0318, −0.0002]** | 0.72 | **0.027** |
| E vs F (val) | Top-1 | **−3.5 pp** | **[−6.5, −1.0] pp** | **0.016** | **0.016** |
| E vs F (val) | mIoU | **−0.0283** | **[−0.0511, −0.0097]** | **0.006** | **0.000** |
| E vs F (test) | Top-1 | 0.0 pp | [−3.0, +3.0] pp | 1.00 | 1.00 |
| E vs D (test) | Top-1 | **−2.0 pp** | **[−4.0, −0.5] pp** | 0.13 | 0.12 |
| E vs D (test) | mIoU | −0.0154 | [−0.0338, −0.0006] | 0.30 | 0.11 |
| E vs B (val) | Top-1 | −3.0 pp | [−5.5, −1.0] pp | **0.031** | **0.031** |
| E vs B (test) | Top-1 | +0.5 pp | [−2.0, +3.0] pp | 1.00 | 1.00 |
| F vs A (val) | mIoU | +0.0146 | [+0.0008, +0.0322] | 0.10 | **0.002** |

**Reading.** No comparison favours E. Where the CI excludes 0, it does so
*against* E (E < A on val mIoU; E < F on val; E < D on test). The random
control F is the only condition that is reliably better than the baseline on any
metric (val mIoU, permutation p = 0.002) — a strong indication that these
differences are driven by generic perturbation of the attention distribution
rather than by anything semantic.

### 8.1 Stratified analysis (test, Top-1 / mIoU)

| stratum | n | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|---:|
| single-anchor directional | 106 | .481/.425 | .443/.392 | .481/.425 | **.481/.425** | .462/.413 | .462/.407 |
| other relation | 56 | .589/.529 | .589/.528 | .589/.529 | **.607/.545** | .589/.529 | .589/.529 |
| multi-anchor | 30 | .567/.504 | **.600/.534** | .567/.504 | **.600/.534** | .567/.504 | .567/.504 |
| attribute-only | 8 | .625/.589 | .625/.587 | .625/.588 | .625/.589 | .625/.589 | .625/.589 |
| small-target | 48 | .479/.404 | .458/.386 | .479/.404 | **.500/.422** | .479/.407 | .479/.404 |
| baseline success | 106 | 1.000/.883 | .953/.842 | 1.000/.883 | .972/.857 | .953/.846 | .981/.866 |
| baseline failure | 94 | .000/.009 | .021/.028 | .000/.009 | **.053/.057** | .032/.037 | .000/.009 |

Val split equivalents are in `results/r01_attention/stratified_metrics.csv`. The
pattern is consistent on both splits:

* E **never** beats A in any stratum.
* The handful of "gains" are all recoveries of baseline failures (0 → 2–5 %)
  paid for by breaking previously correct samples (1.000 → 0.95–0.97). Net, the
  trade is negative.
* The role-only variant D is the best of the five interventions on the test
  split (+1.0 pp Top-1, +0.0091 mIoU over A overall; +2.1 pp on small targets),
  but even that is inside the noise (CI [−1.4, +3.6] pp).
* No catastrophic small-target degradation occurred for any condition (small
  targets: A .479, D .500, E .479).

---

## 9. Visualisation

All figures are in `results/r01_attention/visualizations/`.

| figure | file | content |
|---|---|---|
| Fig. 1 | `fig1_original_attention.png` | original image + GT target/anchor, and the Target / Anchor / Relation / All attention of layer 5 |
| Fig. 2 | `fig2_before_after.png` | target-token attention under A / D / E / F for two samples |
| Fig. 3 | `fig3_layer_mass.png` | layer-wise mass inside the target box, anchor box and outside annotated regions |
| Fig. 4 | `fig4_head_difference.png` | per-head mass and entropy (the H2 specialisation) |
| Fig. 5 | `fig5_performance_test.png` | A–F Top-1 / Top-5 / mIoU on the held-out test split |
| Fig. 6 | `fig6_strata_test.png` | A–F Top-1 per stratum |
| Fig. 7 | `fig7_cases.png` | 3 E-fixes-A, 5 A-fixes-E, 5 both-correct, 5 both-wrong cases |

![Fig.1 original attention](results/r01_attention/visualizations/fig1_original_attention.png)

Fig. 1 already shows the central diagnostic fact: target-token attention lands
on the GT target, but anchor-token attention lands on the *target* as well — the
anchor role is not encoded at the intervention layer.

![Fig.5 performance](results/r01_attention/visualizations/fig5_performance_test.png)

---

## 10. Failure Analysis

**Which samples improve.** Only 8 of 200 test samples change their Top-1
outcome under E: **3 go from wrong to right, 5 from right to wrong** (net −2,
i.e. 106 → 104 correct). The 3 recoveries are cases where the baseline ranked a
same-class neighbour first and the reallocation pushed the correct query up; all
three are single-anchor directional instructions. On validation E fixes 0 and
breaks 3 (120 → 117). For comparison D fixes 5 / breaks 3 on test, and F fixes
0 / breaks 2 — i.e. *every* intervention moves only a handful of samples, and
none of the movements is systematically in the right direction.

**Which samples regress.** The regressions are dominated by *baseline successes*
(1.000 → 0.953 on the success stratum) rather than by hard failures. Because the
intervention is applied to **all 4 heads**, and head H2 is the one carrying the
target grounding (0.400 vs 0.064–0.131 for the others), the three "weak" heads
are perturbed without contributing anything, while H2's already-good
distribution is pushed towards a prior computed from the *mean* of all heads —
which is dominated by those same weak heads.

**Why the mechanism does not transfer.** Three concrete reasons, in order of
importance:

1. **The relation is not in the attention to begin with.** R = 0.466 ≈ chance.
   The prior therefore has to *invent* a spatial structure. It does so (E moves
   2.4 pp more mass into the target box than A), but the downstream decoder
   never used spatial relations at this layer, so there is nothing to amplify —
   and the injected structure competes with the query-specific information the
   decoder does use.
2. **The decision is made by query ranking, not by attention mass.** AerialVG
   scores 900 queries and takes the arg-max. Moving 4 pp of attention mass into
   the target box changes the text embedding slightly, but the ranking of the
   correct query versus its same-class neighbour is decided by the decoder's
   object queries. In the failure cases inspected, the correct box is already in
   the Top-5 (mean best-of-5 IoU 0.78) — the model *sees* it, it just does not
   rank it first. Reallocating text attention does not change that ranking in the
   intended direction.
3. **Head dilution.** A per-head prior (H2 only) was not part of the frozen R0.1
   configuration, but the diagnostic says the symmetric treatment is wrong: the
   6.2× head asymmetry means three quarters of the intervention is applied to
   heads that carry almost no target signal.

**What the method cannot handle at all.** Multi-anchor instructions (30 samples,
E not applicable), attribute-only instructions (8), and any instruction whose
relation is top-left / front / behind (56) — for these the relation prior is
skipped by design and E is identical to A, which is why the intent-to-treat
comparison is diluted by ~47 %.

---

## 11. Limitations

1. **Sample size.** 200 val + 200 test, stratified. The Top-1 standard error is
   ≈ 3.5 pp, so only effects ≥ 7 pp would be reliably detectable; the observed
   effects are 1–3 pp. This round can *exclude a large positive effect* but
   cannot resolve small ones.
2. **Stratified, not natural, distribution.** The splits deliberately over-sample
   directional single-anchor instructions (50 % vs ~25 % of the corpus), so the
   absolute accuracies are not comparable to the paper or to the previous round.
3. **Only the last HCA layer was intervened on**, as mandated. The diagnostic
   shows the target role is *most* specific in layers 0–3 and decays to 1.14× by
   layer 5, so the mandated intervention point is arguably the worst possible
   one — but that was the pre-registered choice and it was not changed after
   seeing the data.
4. **MSDeformAttn fallback** (see §2): numerically equivalent, but latency is not
   the published latency, and one of 200 samples disagrees with the native-kernel
   baseline dump by > 10⁻³ (borderline query ranking).
5. **The relation-consistency metric is only defined for one anchor and the four
   cardinal directions**, and it is a crude two-point statistic: it says whether
   the target mass is on the correct side of the anchor mass, not whether the
   model represents the relation.
6. **No hyper-parameter search was performed** (γ, τ, margin, sharpening power
   were fixed a priori). A different γ or a per-head prior could plausibly move
   the numbers — but tuning on the test split would invalidate the result, and
   tuning on val was excluded by the protocol.
7. **Text-role parsing is rule-based**, 90.5 % / 82.5 % accurate on target /
   anchor phrases; 12.5 % of val samples have no usable parse and silently fall
   back to the original attention.
8. The GT used to define the anchor box for the *diagnostic* comes from a
   semantic matcher; when the annotation itself is inconsistent with the caption
   (e.g. caption says "on the right", annotation says "at the top right"), the
   anchor mass is measured against the wrong box for that sample.

---

## 12. Final Decision

### **NO-GO**

Pre-registered criteria (task book §14.3) and the observed evidence:

| # | NO-GO criterion | observed | met? |
|---|---|---|---|
| 1 | original attention already reasonable | failures show 2.7× lower target-box mass; sinks; weak anchor encoding — *not* reasonable | no |
| 2 | target/anchor attention unrelated to their roles | target 1.14×, anchor 1.05× at layer 5; but 2.8× at layer 0 | **partially** |
| 3 | E not better than D | test: D − E = +2.0 pp Top-1, +0.0154 mIoU | **yes** |
| 4 | E not better than F | val: F − E = +3.5 pp (p = 0.016); test: tie | **yes** |
| 5 | E's gain only from plain sharpening | val: B − E = +3.0 pp (p = 0.031) | **yes** |
| 6 | gains unstable | no gain at all on test, negative on val | **yes** |
| 7 | catastrophic degradation on small targets | none (A .479 vs E .479) | no |
| 8 | reallocation has no real effect on the output | KL 0.27, boxes move by up to 0.39 | no |

The decision is driven by criteria 3, 4, 5 and 6, with 2 partially met. The GO
criteria of §14.1 are not close: E is *negative* on the held-out test (−1.0 pp
Top-1, −0.0063 mIoU) and its CI does not exclude 0 in the positive direction;
there is no improvement over the random control; and there is no subgroup in
which E reliably wins.

**Which hypotheses survive:**

| hypothesis | verdict |
|---|---|
| **H1** — visual attention allocation is diagnosable | **partially supported.** A failure signature exists (target-box mass 0.086 vs 0.231) but it is not role-specific, and the anchor role is not encoded at the intervention layer. |
| **H2** — role-aware reallocation is better than uniform adjustment | **not supported.** D ≈ A within noise; role awareness adds nothing measurable over global sharpening. |
| **H3** — spatial-relation constraints further improve allocation | **not supported.** E < D on both splits, and the relation is absent from the original attention (R = 0.466). |
| **H4** — training-free reallocation improves localisation | **not supported.** No condition beats the untouched model reliably on the held-out split. |

**What is nevertheless established (and worth keeping):**

* a correct, verified, source-preserving instrument for AerialVG's cross-modal
  attention (capture is bit-exact; the pipeline reproduces the previous round's
  validated baseline to 1e-6);
* the first quantitative description of AerialVG's attention: heavy visual
  sinks, strong single-head specialisation (H2), decaying role specificity with
  depth, and **no representation of the instructed spatial relation**;
* a clean dissociation: the interventions *do* move attention in the intended
  direction (D/E up, F down) **without** improving the decision — which localises
  the bottleneck in the decoder's query ranking, not in the attention map.

---

## 13. Next Step (only if the direction is continued)

One direction is worth exactly one more experiment, and it is **not** "tune R2AR
harder".

> **R0.2 (proposed): move the intervention from mass reallocation to query
> re-ranking, on head H2 only.**
>
> The diagnostics say the correct box is usually already in the Top-5 (mean
> best-of-5 IoU = 0.78) while the Top-1 box is wrong — i.e. the failure is a
> *ranking* failure, not a *localisation* failure. Reallocating attention mass
> cannot fix a ranking that is computed from object queries. The minimal test is
> to keep the frozen model, read the layer-5 attention of head H2 (the only head
> that grounds the target), and use the **target-role attention mass inside each
> of the Top-5 predicted boxes** as a re-ranking signal — no model change, no
> training, one scalar per candidate box.
>
> This is a strictly cheaper and strictly better-motivated experiment than R0.1:
> it uses the one head whose signal we have measured to be real, it acts on the
> quantity that actually determines the metric, and it has a clean random control
> (re-rank by a random box score) and a clean sharpening control (re-rank by the
> existing logit).

If that also fails, the conclusion should be that AerialVG's remaining errors
are not attention-addressable at all, and the training-free line of work should
stop.

---

## Appendix A — Artefacts

| artefact | path |
|---|---|
| architecture audit | `reports/R01_attention_architecture_audit.md` |
| diagnostic report | `reports/R01_attention_diagnostic_report.md` |
| diagnostic rows (17 832) | `results/r01_attention/attention_diagnostics.csv` |
| intervention attention mass | `results/r01_attention/attention_diagnostics_mass.csv` |
| per-sample metrics (A–F, both splits) | `results/r01_attention/per_sample_metrics.csv` |
| paired statistics | `results/r01_attention/paired_metrics.csv` |
| stratified metrics | `results/r01_attention/stratified_metrics.csv` |
| main summary | `results/r01_attention/summary.json` |
| attention statistics per condition | `results/r01_attention/attention_condition_stats_{val,test}.csv` |
| coverage | `results/r01_attention/reallocation_coverage_{val,test}.csv` |
| instrumentation identity gate | `results/r01_attention/capture_identity.json` |
| baseline reproduction check | `results/r01_attention/baseline_reproduction_test.json` |
| environment | `results/r01_attention/environment.json` |
| split summary | `results/r01_attention/split_summary.json` |
| figures | `results/r01_attention/visualizations/` |

## Appendix B — Reproduction

```bash
bash scripts/r01/bootstrap_third_party.sh          # clone AerialVG at the pinned commit
python scripts/r01/check_environment.py
python scripts/r01/inspect_attention_architecture.py
python scripts/r01/make_r01_manifest.py
bash scripts/r01/run_all_r01.sh                    # identity gate + A–F + diagnostics
python scripts/r01/analyze_r01_results.py --split val
python scripts/r01/analyze_r01_results.py --split test
python scripts/r01/analyze_diagnostics.py
python scripts/r01/check_baseline_reproduction.py
python scripts/r01/make_attention_maps.py --split test
python scripts/r01/make_r01_visualizations.py --split test
python -m pytest tests/ -q
```
