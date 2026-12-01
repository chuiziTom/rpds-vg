# R0.1 — AerialVG Attention Architecture Audit

**Round:** RPDS-VG R0.1 (Role-aware Relation-preserving Attention Reallocation)
**Status:** completed (Phase 0 gate)
**Date:** 2026-12-01
**Author:** experiment agent

---

## 0. TL;DR

AerialVG **does** expose a usable cross-modal attention entry point. The model
contains **six** `BiAttentionBlock` / `BiMultiHeadAttention` ("HCA") modules —
one per deformable-encoder layer — and **all six execute exactly once per
forward pass**.

The attention distribution the R0.1 task book calls `attn_probs_l` is real and
has logical shape `[B*H, N_text, N_visual]` with `H = 4` (not 8), and each of
its rows sums to 1.0 over the valid visual tokens. It is the distribution
**text token → visual tokens**, which is exactly the object R2AR needs to
reallocate.

The "`num_heads = 4`" literal inside `similarity_update()` is **dead code** and
has no effect on the computation; the real head count is `nheads // 2 = 4`, and
the two numbers coincidentally agree. This is proven both by code inspection
and numerically (§6).

The last HCA module is `transformer.encoder.fusion_layers.5.attn`; it is the
module R0.1 intervenes on.

---

## 1. Source provenance

| item | value |
|---|---|
| official repository | https://github.com/Ideal-ljl/AerialVG |
| pinned commit | `db33e1dc733911853c5e132394d2e00b024334db` |
| local checkout | `third_party/AerialVG` (**pristine, never modified**) |
| checkpoint | `Ideallll/AerialVG` → `aerialvg.pth` |
| checkpoint size | 725 198 638 bytes |
| checkpoint sha256 | `f563437fd0b6f3a2e8e1b037ce15ef6ad40c81aead385fb81dae01c7953cc812` |
| checkpoint load | `missing = 0`, `unexpected = 0` (strict key match) |
| text encoder | `google-bert/bert-base-uncased` (local HF cache snapshot) |
| config differences | only `text_encoder_type` (the published config points at a private cluster path) |

The upstream repository is used **as-is**: all instrumentation is installed at
runtime by rebinding `BiMultiHeadAttention.forward`
(`src/rpds/attention/capture.py`), and the original function is restored when
the context manager exits. Nothing in `third_party/AerialVG` is edited.

---

## 2. Where cross-modal attention actually happens

```
AerialVG.forward
├── Swin-T backbone (return_interm_indices = [1,2,3])  → 3 feature maps
├── input_proj + 1 extra stride-2 conv                  → 4 feature levels
├── Transformer.forward
│   └── TransformerEncoder.forward
│       for layer_id in 0..5:
│           fusion_layers[layer_id](v=output, l=memory_text, ...)   ← HCA  (6×)
│           text_layers[layer_id](memory_text)                     ← text-only SA
│           layers[layer_id](output)                               ← deformable SA
└── Deformable decoder (6 layers, MSDeformAttn + text cross-attention)
```

* `use_fusion_layer = True` ⇒ `feature_fusion_layer = BiAttentionBlock(...)` and
  `TransformerEncoder` clones it **6 times** (`_get_clones(..., num_layers=6)`).
* `use_text_enhancer = True` ⇒ a second stack of 6 text-only
  `TransformerEncoderLayer`s. These are **not** cross-modal and are left alone.
* `use_checkpoint = True` ⇒ the fusion blocks are called through
  `torch.utils.checkpoint`. This is still a plain forward pass under
  `no_grad` at inference, so the hook fires exactly once per block.

## 3. Real tensor geometry (measured, not assumed)

`BiAttentionBlock` is constructed as

```python
BiAttentionBlock(v_dim=256, l_dim=256,
                 embed_dim=dim_feedforward // 2,   # 1024
                 num_heads=nhead // 2,             # 4   <-- NOT args.nheads
                 dropout=fusion_dropout,           # 0.0
                 drop_path=fusion_droppath)        # 0.1
```

Measured on the real model (`scripts/r01/inspect_attention_architecture.py`):

| property | value |
|---|---|
| number of HCA modules | 6 (`transformer.encoder.fusion_layers.{0..5}`) |
| `num_heads` of every HCA | **4** |
| `embed_dim` | 1024 |
| `head_dim` | 256 |
| `v_dim` / `l_dim` | 256 / 256 |
| dropout | 0.0 |
| calls per forward | 1 per module (6 total) |

Attention shapes inside `forward` (batch = 1):

```
query_states : [B*H, N_vis, head_dim]      from v_proj(v)
key_states   : [B*H, N_txt, head_dim]      from l_proj(l)
attn_weights : [B*H, N_vis, N_txt]         (visual query → text key)
   ↓ similarity_update (multi-scale 4-level smoothing)
   ↓ softmax(dim=-1) over text
attn_probs_v : [B*H, N_vis, N_txt]         visual → text   (NOT modified by R0.1)
attn_weights_l = attn_weights.transpose(1,2)
   ↓ softmax(dim=-1) over visual tokens
attn_probs_l : [B*H, N_txt, N_vis]         text → visual   (R0.1 target)
```

Example measured shapes (input `750 × 1333`):

| layer | `attn_probs_l` shape | `spatial_shapes` | `sum(H_l·W_l)` |
|---|---|---|---|
| 0..5 | `[4, 19, 20906]` | `[[94,167],[47,84],[24,42],[12,21]]` | 20906 |
| 0..5 | `[4, 18, 17821]` | `[[100,134],[50,67],[25,34],[13,17]]` | 17821 |

`N_visual == Σ_l H_l·W_l` was asserted at runtime for every sample.

Row-sum check: `attn_probs_l[0, :5].sum(-1) == 1.0` for all six layers.

## 4. Meaning of `attn_probs_l` (and why not `attn_probs_v`)

* `attn_probs_l[h, t, :]` is a probability distribution over **visual tokens**
  for text token `t` and head `h`. It answers "where does this word look?".
* `attn_probs_v[h, p, :]` is the dual distribution over **text tokens** for
  visual token `p`. It answers "which word does this patch listen to?".
* R0.1 reallocates the former: the down-stream use is
  `attn_output_l = bmm(attn_probs_l, value_v_states)` followed by
  `out_l_proj`, then `memory_text = memory_text + gamma_l * delta_l`.
  So changing `attn_probs_l` changes **what visual evidence each text token
  absorbs**, and therefore the grounded text embedding consumed by the decoder's
  text cross-attention and by `ContrastiveEmbed`.

`attn_probs_v` is untouched, so the visual feature stream `output` is
bit-identical under every condition — this is asserted by
`tests/test_attention_capture.py::test_modification_propagates_to_text_branch_only`.

### Is the text-side path actually influential?

`BiAttentionBlock` applies a learned layer-scale `gamma_l`. Values measured in
the released checkpoint:

| layer | `max|gamma_l|` |
|---|---|
| 0 | 0.0812 |
| 1 | 0.1132 |
| 2 | 0.0954 |
| 3 | 0.0612 |
| 4 | 0.0878 |
| **5** | **0.1788** |

So the text-side residual is 6–18 % of the delta magnitude — not a vanishing
`1e-4` initialisation. This is a necessary (not sufficient) condition for
attention reallocation to matter; it is measured empirically in the
diagnostic report.

## 5. `similarity_update()` and the `num_heads = 4` mystery

```python
def similarity_update(matrices, spatial_shapes, alpha, beta, up_conv, down_conv):
    end = 0
    num_heads = 4                      # <-- hard-coded
    matrices = matrices.permute(0, 2, 1)          # [B*H, N_txt, N_vis]
    bs_num_heads, text_seq, image_seq = matrices.size()
    bs = bs_num_heads // num_heads                # <-- computed, NEVER USED
    for h, w in spatial_shapes: ...               # split into 4 levels
    for i in range(3, -1, -1):                    # hard-coded 4 levels
        ... bilinear top-down / conv bottom-up mixing ...
    return updated_similarity.permute(0, 2, 1)
```

Findings:

1. `num_heads = 4` is **dead code**: `bs` is assigned and never read again, and
   the reshape only ever uses `bs_num_heads` together with the text/visual
   dimensions. The function's output therefore does **not** depend on that
   literal. (Static test:
   `tests/test_attention_capture.py::test_similarity_update_head_constant_is_inert`;
   the constant is only a coincidence with the true `nhead // 2 = 4`.)
2. `up_conv` (`AerialVG.upsample_conv`) is passed in but **never used** inside
   `similarity_update`. Its parameters exist in the checkpoint and are simply
   inert. `down_conv` (`SharedKernelConv`) *is* used.
3. `for i in range(3, -1, -1)` hard-codes **exactly four** feature levels. It is
   consistent with `num_feature_levels = 4` but would silently mis-handle any
   other value.

**R0.1 policy:** these upstream quirks are left untouched. The intervention
only touches `attn_probs_l` *after* `similarity_update` has done its work, so
none of them can be affected.

## 6. Visual token ↔ spatial position mapping

AerialVG concatenates the four levels in `spatial_shapes` order
(`level_start_index` is the cumulative sum). Within a level `(H_l, W_l)` the
tokens are stored row-major. Hence token `j` of level `l` has normalised centre

```
x = (j_x + 0.5) / W_l ,   y = (j_y + 0.5) / H_l
```

and the levels are concatenated in their flatten order. This was verified at
runtime (`N_visual == Σ H_l·W_l`) and with a synthetic grid in
`tests/test_spatial_prior.py::test_multiscale_token_mapping_matches_flatten_order`.

Because R0.1 always runs **batch size 1**, no padding exists
(`valid_ratio = 1` in every level) and the normalised coordinates are directly
comparable with ground-truth boxes normalised by the original `W, H`. Padding
support is nevertheless implemented and unit-tested
(`test_padding_tokens_keep_zero_attention`).

## 7. The chosen intervention module

* **Tag:** `enc_fusion_5` = `model.transformer.encoder.fusion_layers[5].attn`
* **Why:** the task book fixes the intervention to *the last HCA module that
  actually runs*. All six run; `enc_fusion_5` is the last one. It also has the
  largest `gamma_l` (0.179), i.e. the text-side residual with the strongest
  leverage.
* **Scope:** all 4 heads of that module. Layers 0–4 and all other attention
  (deformable self-attention, text self-attention, decoder cross-attention,
  relation transformer) are untouched.
* **Verification that it runs:** `calls = {'enc_fusion_0': 1, ..., 'enc_fusion_5': 1}`
  for every audited sample (`logs/architecture_audit.json`).

## 8. Environment caveat: MSDeformAttn

`model/AerialVG/ops/build/lib.linux-x86_64-cpython-310/MultiScaleDeformableAttention...so`
was built against **CUDA 11** and cannot be imported here
(`ImportError: libcudart.so.11.0`). The machine has no CUDA toolkit
(`nvcc` absent), so the extension cannot be rebuilt.

Upstream already ships an exact reference implementation,
`multi_scale_deformable_attn_pytorch` (grid-sample bilinear interpolation with
the same weights), which `MultiScaleDeformableAttention.forward` uses on CPU.
`rpds.common.install_msdeformattn_python_fallback()` rebinds the autograd
Function to that reference so the CUDA path uses it too.

Consequences, stated plainly:

* the *mathematics* is identical (bilinear sampling of the same offsets with the
  same softmax weights), so predictions are faithful up to float rounding;
* absolute latency is **not** the published latency of the CUDA kernel. All
  latency numbers in this round are therefore comparable **between conditions**
  (relative overhead) and are not comparable to the paper.

## 9. Other runtime facts worth recording

* `pred_logits` (`[900, 256]`) is filled with `-inf` at every **padded text
  position** (≈237 of 256 columns). `sigmoid(-inf) = 0` so the official
  top-k selection is unaffected, but any raw-logit comparison must restrict
  itself to finite entries (done in `verify_capture_identity.py`).
* The released `eval.py` compares an **absolute-pixel xyxy** ground-truth box
  against a **normalised cxcywh** prediction (it never normalises GT, and
  `datasets/transforms.py::resize` only rescales the absolute box). That
  published script therefore cannot reproduce the paper numbers. R0.1 re-derives
  the identical metric (Top-1 / Top-5 `IoU > 0.5`, mean Top-1 IoU) from
  correctly normalised boxes — see `reports/R01_feasibility_assessment.md`
  §6 for the exact protocol.

## 10. Gates passed before any experiment

| gate | result |
|---|---|
| model builds from official config | ✅ |
| checkpoint loads with 0 missing / 0 unexpected | ✅ |
| 6 HCA modules found and all executed | ✅ |
| `attn_probs_l` shape `[4, N_txt, N_vis]`, rows sum to 1 | ✅ |
| `N_visual == Σ H_l·W_l` | ✅ |
| capture-only inference bit-identical to baseline | ✅ (`max|Δlogits| = 0`, `max|Δboxes| = 0`, 20 samples) |

Only after all of these passed did Phase 1 start.
