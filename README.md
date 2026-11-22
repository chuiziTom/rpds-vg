# RPDS-VG

Relation-Preserving Instance-level Distractor Suppression for UAV Visual Grounding.

面向无人机视觉定位的关系保持型实例级干扰抑制。本仓库是第一阶段 **training-free 最小可行性实验（MVE）**，所有基础模型（AerialVG、Grounding DINO、SAM 2.1、Qwen）保持冻结。

## 当前状态（2026-11-22）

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
├── scripts/              # check_environment.py 等阶段脚本
├── tests/                # bbox / parser / geometry / mask / GT isolation
├── data/                 # AerialVG 数据（不提交）
├── checkpoints/          # symlink -> aerialvg.pth（不提交）
├── cache/                # 检测/分割/解析缓存（不提交）
├── results/              # 实验输出（不提交）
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
