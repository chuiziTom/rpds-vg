# R0.1 — Attention Diagnostic Report

**Round:** RPDS-VG R0.1 · role-aware, relation-preserving attention reallocation
**Split:** validation, 200 image-disjoint samples (seed 20261201)
**Model:** AerialVG (official checkpoint, frozen) · single RTX 5090 · batch 1
**Intervention point:** `transformer.encoder.fusion_layers[5].attn`, all 4 heads
**Captured object:** `attn_probs_l` — text token → visual token attention
**Date:** 2026-12-01

---

## 1. What was measured

For every sample, every HCA layer (0–5), every head (0–3) and every text role
(Target / Anchor / Relation / All) we reduce the attention map **online** into:

| symbol | definition |
|---|---|
| `mass_target` | Σ over visual tokens whose centre lies inside the GT target box |
| `mass_anchor` | Σ inside the GT anchor box (matched by `rpds.evaluation.anchor_matching.match_anchors`) |
| `mass_joint` | Σ inside target ∪ anchor |
| `mass_nonannotated` | 1 − Σ inside **any** annotated box |
| `entropy` | Shannon entropy of the role-averaged distribution |
| `effective_tokens` | `exp(entropy)` — how many visual tokens effectively receive attention |
| `relation_consistency` | `R = Σ_p Σ_q M_T(p) M_A(q) G(p,q)` with `G` the left/right/above/below kernel established in §6.3 of the task book (`margin=0.02`, `temperature=0.05`) |

Full attention tensors are never written to disk; only these reductions
(`results/r01_attention/attention_diagnostics.csv`, 17 832 rows).

**Text roles** come from the project's own rule parser
(`rpds.language.rule_parser.parse_instruction`) and are mapped to WordPiece
indices by `rpds.attention.token_roles.encode_with_roles`. On this split:

| check | value |
|---|---|
| tokenizer status `ok` | 200 / 200 |
| parsed target phrase matches GT region-0 phrase | 90.5 % |
| parsed anchor phrase matches some GT anchor region (semantic F1 ≥ 0.5) | 82.5 % |
| instruction parses to exactly one anchor with a left/right/above/below relation | 50.0 % (100 / 200) |
| mean role tokens (target / anchor / relation) | 2.99 / 3.08 / 2.91 |

## 2. Headline diagnostic facts

### 2.1 Attention is extremely concentrated

* The **top 1 % of visual tokens absorb 60 % of the head-averaged attention
  mass** (20 906 visual tokens → ~209 tokens hold 0.60).
* Mean effective token count is **1 404 / 20 906 = 6.7 %** of the visual field.
* This is a genuine "visual sink" phenomenon, but see §4 — damping it changes
  almost nothing.

### 2.2 Target-role attention does land on the target — but only weakly more than average

Layer-wise, head-averaged (`results/r01_attention/diagnostic_analysis_val.json`):

| layer | Target→target box | All tokens→target box | ratio | Anchor→anchor box | All→anchor box | ratio |
|---|---|---|---|---|---|---|
| 0 | 0.043 | 0.016 | 2.78× | 0.036 | 0.015 | 2.42× |
| 1 | 0.032 | 0.014 | 2.27× | 0.028 | 0.013 | 2.12× |
| 2 | 0.045 | 0.020 | 2.19× | 0.042 | 0.020 | 2.05× |
| 3 | 0.104 | 0.036 | 2.89× | 0.093 | 0.034 | 2.71× |
| 4 | 0.190 | 0.090 | 2.11× | 0.141 | 0.062 | 2.27× |
| 5 | 0.174 | 0.153 | **1.14×** | 0.061 | 0.058 | **1.05×** |

Two things stand out:

1. **By the last HCA layer the target tokens are barely more target-focused
   than an arbitrary text token** (17.4 % vs 15.3 %). The role-specific
   advantage of the target tokens is largest in the *early* layers and is
   almost gone at the intervention point.
2. **Anchor tokens are essentially not anchor-focused at layer 5**
   (6.1 % vs 5.8 % for arbitrary tokens). At layer 4 the anchor tokens *were*
   the most anchor-focused group (14.1 %), and that structure is destroyed in
   the last layer.

### 2.3 Attention inside the target box separates success from failure

Layer 5, Target-role tokens:

| outcome (Top-1 IoU>0.5) | n | mass_target | mass_anchor | mass_nonannotated | entropy |
|---|---|---|---|---|---|
| success | 120 | **0.231** | 0.078 | 0.690 | 5.97 |
| failure | 80 | **0.086** | 0.045 | 0.846 | 6.54 |

The same contrast exists for the **All-tokens control** (0.205 vs 0.075), i.e.
attention on failures is diffuse *in general*, not specifically for target
tokens. So the diagnostic shows a real, reproducible attention signature of
failure — but it is **not role-specific**, which weakens the H1 claim that the
*role-aware* view reveals something the plain view does not.

### 2.4 Head specialisation is strong

Layer 5, Target-role mass inside the target box, per head:

| head | mass_target |
|---|---|
| H0 | 0.103 |
| H1 | 0.064 |
| H2 | **0.400** |
| H3 | 0.131 |

A single head (H2) carries 6.2× the target-directed attention of the weakest
head. Any intervention that treats the four heads symmetrically is therefore
diluting itself by a factor of ~3 (see the discussion in the feasibility
report §10).

### 2.5 The spatial relation is not represented in attention

`R = 0.466` overall (chance level for this kernel is 0.5, since a uniform target
and a uniform anchor distribution give `E[G] = 0.5`).

| group | n | R |
|---|---|---|
| all relation-applicable rows | 428 | 0.466 |
| above | 108 | 0.472 |
| below | — | 0.467 |
| left | — | 0.468 |
| right | 96 | 0.464 |
| **success** | 284 | 0.464 |
| **failure** | 144 | 0.469 |

`R` is at — if anything slightly below — chance, and it does **not** differ
between successes and failures. AerialVG's cross-modal attention carries
essentially **no information about the instructed spatial relation**, at least
in the metric defined by the task book.

This is the strongest single argument in favour of the research direction, and
simultaneously the strongest warning: the relation is absent from the attention
map, so a prior that injects it has to change the model's *decision*, not just
its attention.

## 3. Do the interventions move attention the way they are supposed to?

Layer 5, Target-role tokens, measured *after* the intervention
(`attention_diagnostics_mass.csv`):

| condition | mass_target | mass_anchor | mass_nonannotated | KL(orig ‖ new) |
|---|---|---|---|---|
| A Original | 0.1744 | 0.0583 | 0.7650 | 0.0000 |
| B Global sharpening | — | — | — | 0.1188 |
| C Sink suppression | — | — | — | 0.0003 |
| D Role-only | **0.2177** | 0.0714 | 0.7079 | 0.3228 |
| E Role + relation | 0.1984 | 0.0617 | 0.7387 | 0.2705 |
| F Random relation | 0.1464 | 0.0514 | 0.8002 | 0.4170 |

* **D and E do what they are designed to do**: target-token attention inside the
  GT target box rises from 17.4 % to 21.8 % (D) / 19.8 % (E), and attention
  outside annotated regions falls from 76.5 % to 70.8 % / 73.9 %.
* **F (the random control) moves attention the wrong way** (17.4 % → 14.6 %).
  This is a clean, quantitative separation between the real prior and the random
  prior *at the attention level*.
* **C (sink suppression) is effectively inert**: KL = 3 × 10⁻⁴. Damping the
  top-1 % positions of the head-averaged distribution by 0.5 and renormalising
  leaves each *individual* text-token distribution almost unchanged, because
  the sink positions are not the same for every token.

So the failure documented in the main report is **not** "the intervention did
not happen". It happened, in the intended direction, and still did not improve
localisation. That is the interesting negative result of R0.1.

## 4. Integrity checks performed before trusting any of the above

| check | result |
|---|---|
| capture-only inference == baseline inference | `max|Δ logits| = 0`, `max|Δ boxes| = 0` on 20 samples |
| `N_visual == Σ_l H_l·W_l` | asserted per sample |
| every `attn_probs_l` row sums to 1 | asserted per sample |
| condition A reproduces the previous round's validated baseline | 200/200 matched, median `|Δ top-1 box| = 1.05e-6`, 99.5 % below 1e-3 |
| GT never enters inference | enforced by `tests/test_no_gt_in_inference.py` and by process separation |

## 5. Figures

* `results/r01_attention/visualizations/fig1_original_attention.png` — original
  target / anchor / relation attention with GT boxes.
* `fig3_layer_mass.png` — the layer-wise table of §2.2.
* `fig4_head_difference.png` — the head specialisation of §2.4.

## 6. One-paragraph summary for the main report

The original model does have a diagnosable attention problem — failures are
accompanied by target-token attention that falls largely outside the target box
(8.6 % inside vs 23.1 % for successes) and a single head (H2) dominates
target-directed attention — but the problem is **not role-specific** (the
All-token control shows the same contrast), the anchor role is **not encoded**
at the intervention layer, and the instructed spatial relation is **absent**
from attention (R ≈ chance). Interventions that mechanically fix the first
symptom (D, E) do move mass into the target box, but this does not translate
into better localisation.
