# Third-party code

AerialVG upstream is **not vendored** in this repository (the local working copy
uses a symlink to a separate checkout). Clone it at the recorded commit:

```bash
git clone https://github.com/Ideal-ljl/AerialVG.git third_party/AerialVG
git -C third_party/AerialVG checkout db33e1dc733911853c5e132394d2e00b024334db
```

The project expects:

```text
third_party/AerialVG/          # upstream source at the commit above
checkpoints/aerialvg.pth       # official checkpoint, 725,198,638 bytes
```

Checkpoint: <https://huggingface.co/Ideallll/AerialVG>
SHA256: `f563437fd0b6f3a2e8e1b037ce15ef6ad40c81aead385fb81dae01c7953cc812`

Dataset: `IPEC-COMMUNITY/AerialVG` is a gated, non-commercial dataset. Accept the
terms with your own Hugging Face account, then use `scripts/download_aerialvg.py`.
Do not commit the dataset or checkpoint.

License note: the upstream AerialVG repository does not ship a top-level LICENSE
file; several files carry Apache-2.0 headers from Grounding DINO / Deformable
DETR. Verify the upstream license before redistributing third-party code.
