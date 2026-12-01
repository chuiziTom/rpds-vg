# RPDS-VG

Relation-Preserving Instance-level Distractor Suppression for UAV Visual Grounding.

面向无人机视觉定位的关系保持型实例级干扰抑制。本仓库是第一阶段 **training-free 最小可行性实验（MVE）**，所有基础模型（AerialVG、Grounding DINO、SAM 2.1、Qwen）保持冻结。

## R0.2 第三轮（最终验证）：注意力引导的 Query 重排序（2026-12-01，NO-GO）

R0.1 证明"改注意力不改善定位"，但失败分析显示**正确的框往往已经在 Top-5 里**。R0.2 因此不再
改模型内部，而是把 AerialVG 自己的跨模态注意力当作**只读信号**，对模型已产出的 Top-5 候选框
重新排序：

- 一次前向同时取 Top-5 候选与 HCA layer 4 / layer 5 的 `attn_probs_l`；
- 只用 **Head H2 + Target Token** 的平均注意力 `a_p`；
- 面积校正富集度 `S(b) = log((M_b+ε)/(N_b/N+ε))`（用 Token 数占比，不用几何面积）；
- 排名融合 `Q = Q_o + λ·Q_a`，λ ∈ {0.25, 0.5, 1.0}，层 ∈ {4, 5}，**只在 Validation 上选一个**；
- 随机对照：**只打乱 5 个候选框与 5 个注意力分数的对应关系**（100 组），而不像 R0.1 那样打乱
  注意力分布本身。

数据：全新图像级不相交 val 200 + test 300，排除历史实验用过的 **570 张**图像，val∩test = 0。

| 指标 | Original | Reranked（冻结配置） | 变化 |
|---|---:|---:|---:|
| Top-1 Acc@0.5（test 300） | 0.5133 | **0.5367** | **+2.33 pp** |
| Mean Top-1 IoU | 0.4606 | **0.4776** | **+0.0171** |
| Top-5 Hit / Best-of-5 IoU | 0.8967 / 0.7952 | 完全不变 | 0（由构造保证） |

- Validation：0.520 → 0.570（+5.0 pp），远超随机 Null（均值 0.3837 / p95 0.4302，位于第 100 百分位），
  因此冻结 `fusion_L5_lam1.0` 后才允许跑 test。
- Test 配对统计：Top-1 **+2.33 pp，95% CI [−1.00, +5.67] pp，McNemar p = 0.21**；mIoU +0.0171（p = 0.226）。
- 子集：小目标 +3.3 pp；可恢复失败（115 条）修复 15 条（13%）；**Top-5 内无正确框的 31 条失败修复 0 条**。
- **判断：NO-GO。** Top-1 提升 2.33 pp < 预注册的 3 pp，CI 跨 0，McNemar 不显著 —— 尽管 mIoU 与
  随机对照两项达标。这是 R0.1 之后第一次出现方向一致的正向信号，但强度不足以支撑继续投入。
- 结论：**RPDS-VG 的 training-free attention 路线在 R0.2 结束。** 注意力里确有"目标在哪"的弱证据
  （layer 5 的目标偏向只有 1.14×），它能救回 13% 的可恢复失败，但不足以形成稳定显著的收益。
- 详见 [`reports/R02_reranking_report.md`](reports/R02_reranking_report.md)；结果在 `results/r02_reranking/`。

复现：

```bash
python scripts/r02/make_r02_manifest.py
python scripts/r02/verify_r02_phase0.py                    # 位精确闸门
python scripts/r02/run_r02_inference.py --split val
python scripts/r02/analyze_r02.py --split val --phase select
python scripts/r02/run_r02_inference.py --split test        # 仅当 validation 通过
python scripts/r02/analyze_r02.py --split test --phase final
python scripts/r02/analyze_r02_subgroups.py --split test
python -m pytest tests/ -q
```

## R0.1 第二轮：角色感知注意力重分配（2026-12-01，NO-GO）

第一轮（图像级 RPDS 软抑制）为 **NO-GO**。第二轮把研究位置从像素空间移到模型内部的
跨模态注意力空间：不训练、不改权重，只在推理时重分配 AerialVG 的 `attn_probs_l`
（文本 token → 视觉 token 的注意力），并区分 Target / Anchor / Relation / Context 角色。

- 干预点：`transformer.encoder.fusion_layers[5].attn`（最后一个实际执行的 HCA 模块），
  4 个 head 全部干预；其余层、`attn_probs_v`、Q/K/V、视觉特征流、Relation Transformer
  均**逐位不变**。
- 六组对照 A–F：Original / Global Sharpening / Visual Sink Suppression / Role-only /
  Role+Relation (R2AR) / Random Relation Prior。
- 数据：图像级不相交的 val 200 + test 200（seed 20261201），并排除上一轮 170 张图像。

Held-out test（200 条，Top-1 / Top-5 / Mean IoU）：

| 条件 | Top-1 | Top-5 | Mean IoU |
|---|---:|---:|---:|
| A Original | **53.0%** | 89.0% | **0.4723** |
| B Global Sharpening | 51.5% | 88.0% | 0.4592 |
| C Visual Sink Suppression | 53.0% | 89.0% | 0.4723 |
| D Role-only | **54.0%** | 87.5% | **0.4814** |
| E Role + Relation (R2AR) | 52.0% | 88.5% | 0.4660 |
| F Random Relation Prior | 52.0% | **89.5%** | 0.4630 |

- **判断：NO-GO。** E 相对 A 为 −1.0 pp Top-1（95% CI [−3.5, +1.5]）；E 不如随机对照 F
  （val 上 F−E = +3.5 pp，p = 0.016）；E 不如只做角色的 D；也不如普通锐化 B。
- 关键诊断：失败样本中目标 token 落在 GT 目标框内的注意力仅 8.6%（成功样本 23.1%）；
  但该现象并非角色特有（全 token 对照同样成立）；Layer 5 上 Anchor 角色几乎没有被编码
  （6.1% vs 任意 token 5.8%）；**指令中的空间关系在注意力中基本不存在**
  （relation consistency R = 0.466，随机水平 0.5）。
- 机制上是有效的：D/E 确实把目标框内注意力从 17.4% 提升到 21.8% / 19.8%，而随机对照 F
  反而降到 14.6% —— 注意力改对了，但**定位指标没有改善**，瓶颈在 decoder 的 query 排序。
- 详见 [`reports/R01_feasibility_assessment.md`](reports/R01_feasibility_assessment.md)、
  [`reports/R01_attention_architecture_audit.md`](reports/R01_attention_architecture_audit.md)、
  [`reports/R01_attention_diagnostic_report.md`](reports/R01_attention_diagnostic_report.md)；
  结果与图在 `results/r01_attention/`。

复现：

```bash
bash scripts/r01/bootstrap_third_party.sh          # 官方 AerialVG @ db33e1dc
python scripts/r01/make_r01_manifest.py
bash scripts/r01/run_all_r01.sh                    # 一致性闸门 + A–F + 诊断
python scripts/r01/analyze_r01_results.py --split val
python scripts/r01/analyze_r01_results.py --split test
python scripts/r01/analyze_diagnostics.py
python scripts/r01/make_attention_maps.py --split test
python scripts/r01/make_r01_visualizations.py --split test
python -m pytest tests/ -q
```

## 当前状态（2026-11-22（第一轮））

Phase 0–4 已完成；Phase 5（特征级抑制）按任务书为可选，未实施。

- ✅ **Phase 0**：环境检查完成（`reports/environment_report.md`）。
- ✅ **Phase 1**：官方 AerialVG 基线。完整 test 4723 条：**Top-1 50.67% / Top-5 87.95%**，与论文 50.01/87.00 基本一致，评测口径已验证。
- ✅ **Phase 2**：规则+Qwen 解析、Grounding DINO、SAM 2.1、角色分配。150 条评测：目标候选 Recall@0.5 **85.3%**，参考候选 Recall@0.5 **83.7%**，平均 22 个目标候选/25 个参考候选。
- ✅ **Phase 3/4**：五组实验（150 条，分层、图像级隔离）：

| 条件 | Top-1 | Top-5 | Mean IoU |
|---|---:|---:|---:|
| A Original | 38.67% | 80.00% | 0.3485 |
| B Random area-matched | 40.00% | 78.00% | 0.3611 |
| C Target-only Hard | 38.00% | 72.67% | 0.3449 |
| D Target+Anchor Hard | 40.00% | 76.00% | 0.3586 |
| E RPDS Soft | 36.67% | 83.33% | 0.3296 |

- 最终判断：**NO-GO（当前训练-free 图像级 RPDS）**；详见 `reports/feasibility_assessment.md`。
- 关键瓶颈：Grounding DINO 属性标签不可靠导致候选集过大（22/25），而不是检测召回或分割；图像级软抑制会引入不可预测扰动。

## 目录

```text
rpds-vg/
├── configs/              # experiment / detector / parser / suppression
├── third_party/AerialVG  # symlink -> 官方仓库（commit 已记录）
├── src/rpds/             # data / perception / language / relation / suppression / grounding / evaluation
│                       # + attention/ (R0.1) + reranking/ (R0.2)
├── scripts/              # 第一轮阶段脚本
├── scripts/r01/          # R0.1 注意力诊断与重分配脚本
├── scripts/r02/          # R0.2 注意力引导重排序脚本
├── configs/r01_attention.yaml  # R0.1 冷冻配置
├── configs/r02_reranking.yaml  # R0.2 冷冻配置
├── tests/                # bbox / parser / geometry / mask / GT isolation
├── data/                 # AerialVG 数据（不提交）
├── checkpoints/          # symlink -> aerialvg.pth（不提交）
├── cache/                # 检测/分割/解析缓存（不提交）
├── results/              # 第一轮实验输出（已提交的为历史记录）
├── results/r01_attention/  # R0.1 注意力诊断 / 结果 / 可视化
├── results/r02_reranking/  # R0.2 重排序结果 / 冻结配置 / Null 分布
└── reports/              # 环境、实现、实验与可行性报告
```

## 环境

| 用途 | 解释器 | 说明 |
|---|---|---|
| AerialVG baseline | `/home/20261024_1/Workspace/third_party/aerialvg_env/bin/python` | Python 3.10.22, torch 2.8.0+cu128, transformers 4.57.6 |
| 感知（Phase 2） | 待建 `.venvs/rpds_perception` | 基于 micromamba `vlm-test` 的隔离 venv |

本机：RTX PRO 6000 Blackwell 96GB，驱动 580.178.04，CUDA runtime 12.8（torch 自带），系统 nvcc 12.0 不用于编译 sm_120 算子。

网络：`HF_ENDPOINT=https://hf-mirror.com`（`huggingface.co` 与 `github.com` 当前不可达）。

## 快速开始

```bash
cd /home/20261024_1/Workspace/qyh/rpds-vg
BASE=/home/20261024_1/Workspace/third_party/aerialvg_env/bin/python
PERC=.venvs/rpds_perception/bin/python

# Phase 0
$BASE scripts/check_environment.py --network

# Phase 1
$BASE scripts/run_baseline.py --smoke --measure-memory
$BASE scripts/run_baseline.py --manifest results/eval_manifest.csv \
  --metadata results/sample_metadata.json --output results/baseline_predictions.json \
  --measure-memory --terminal-punctuation-workaround

# Phase 2
$PERC scripts/prepare_instances.py

# Phase 3
$BASE scripts/run_experiment.py

# Phase 4
$BASE scripts/analyze_results.py
$BASE scripts/make_visualizations.py

# Tests
$BASE -m unittest discover -s tests -p "test_*.py"
```

## 数据授权（阻塞项）

1. 用本人 HF 账号访问 <https://huggingface.co/datasets/IPEC-COMMUNITY/AerialVG> 并接受非商业条款；
2. 本机 `huggingface-cli login` 或设置 `HF_TOKEN`；
3. 保持 `HF_ENDPOINT=https://hf-mirror.com`，运行数据集下载脚本。

禁止绕过 gated 访问，禁止把数据、权重或 token 提交到 git。

## 评测口径

- GT 目标是 annotation 中 `grounding.regions` 的**第一个 region**（依据官方 `eval.py`）。
- 官方指标：`pred_logits.sigmoid().max(dim=2)[0]` 排序后，Top-1 = rank-0 框 IoU>0.5；Top-k = 前 k 框最大 IoU>0.5。
- 本项目额外报告 Mean IoU、候选 Recall、Suppression Ratio、Latency、Peak GPU Memory。
