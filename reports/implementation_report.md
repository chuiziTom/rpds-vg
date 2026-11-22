# RPDS-VG 实现报告

日期：2026-11-22
项目根目录：`/home/20261024_1/Workspace/qyh/rpds-vg`

## 1. 实现范围

已完成：

- Phase 0：环境检查、数据访问核查、官方 AerialVG 单图冒烟测试。
- Phase 1：官方 AerialVG baseline（单图、20 条 debug、150 条评测、完整 4723 条 test）。
- Phase 2：规则 + Qwen 指令解析、Grounding DINO 候选检测、SAM 2.1 实例分割、角色分配、实例/掩码缓存。
- Phase 3：五组图像级实验（Original / Random / Target-only / Target+Anchor / RPDS Soft）。
- Phase 4：统一评估、配对统计、四类案例可视化、实验与可行性报告。

未完成/未实施：

- Phase 5 特征级抑制（按任务书为可选，且当前证据不支持优先投入）。
- 官方 Deformable Attention CUDA Extension 编译（使用数值验证过的 PyTorch fallback）。
- 完整 test 上的五组实验（只跑了 150 条；完整 test 只验证 baseline）。
- SAM mask 的像素级 mIoU 定量评估（只检查空 mask/回退率）。
- 可训练 RPDS 模块（任务书明确本阶段 training-free）。

---

## 2. 环境与模型版本

| 组件 | 版本/路径 | 说明 |
|---|---|---|
| GPU | RTX PRO 6000 Blackwell Workstation Edition，96GB | 单机完成全部实验 |
| 驱动 | 580.178.04，CUDA 13.0 | 系统 nvcc 仅 12.0，未用于 sm_120 编译 |
| baseline 环境 | `/home/20261024_1/Workspace/third_party/aerialvg_env` | Python 3.10.22，torch 2.8.0+cu128，transformers 4.57.6 |
| 感知环境 | `rpds-vg/.venvs/rpds_perception` | Python 3.11.18，torch 2.10.0+cu128，transformers 5.20.2（继承 vlm-test，隔离 venv） |
| AerialVG 代码 | `third_party/AerialVG`，commit `db33e1dc733911853c5e132394d2e00b024334db` | 未修改上游源码 |
| AerialVG 权重 | `checkpoints/aerialvg.pth`，725,198,638 bytes | SHA256 `f563437fd0b6f3a2e8e1b037ce15ef6ad40c81aead385fb81dae01c7953cc812` |
| BERT | HF cache `bert-base-uncased` snapshot `86b5e09` | 替换作者本机绝对路径 |
| Grounding DINO | `IDEA-Research/grounding-dino-tiny`，revision `a2bb814` | 0.69GB safetensors |
| SAM 2.1 | `facebook/sam2.1-hiera-base-plus`，revision `b732075` | 0.32GB safetensors |
| Qwen | `Qwen/Qwen3-4B-Instruct-2507`，revision `cdbee75` | 7.6GB safetensors，仅解析兜底 |
| AerialVG 数据集 | `data/AerialVG` | 5001 张图、1.3GB；用户已接受 gated 非商业条款 |

---

## 3. 代码结构

```text
rpds-vg/
├── configs/
│   ├── experiment.yaml
│   ├── detector.yaml
│   ├── parser.yaml
│   └── suppression.yaml
├── scripts/
│   ├── check_environment.py
│   ├── check_dataset.py
│   ├── download_aerialvg.py
│   ├── download_perception_models.py
│   ├── make_manifest.py
│   ├── make_full_test_manifest.py
│   ├── run_baseline.py
│   ├── prepare_instances.py
│   ├── run_experiment.py
│   ├── analyze_results.py
│   ├── make_visualizations.py
│   └── ablate_soft_weights.py
├── src/rpds/
│   ├── data/sample_selector.py
│   ├── perception/grounding_dino.py
│   ├── perception/sam2.py
│   ├── perception/instance_cache.py
│   ├── language/schema.py
│   ├── language/rule_parser.py
│   ├── language/qwen_parser.py
│   ├── relation/geometry.py
│   ├── relation/role_assignment.py
│   ├── suppression/common.py
│   ├── suppression/hard_mask.py
│   ├── suppression/soft_mask.py
│   ├── suppression/random_mask.py
│   ├── grounding/aerialvg_adapter.py
│   └── evaluation/metrics.py
├── tests/ (65 项单元测试)
├── results/
├── reports/
└── cache/
```

---

## 4. 关键实现

### 4.1 GT 隔离

- `AerialVGAdapter.predict(image, instruction, ...)` 的签名不包含任何 GT/box/mask 参数；`tests/test_gt_isolation.py` 强制检查并禁止 `**kwargs`。
- `scripts/run_experiment.py` 采用**两阶段**：
  1. 对全部 150 条样本生成五组预测；
  2. 预测全部落盘后，才加载 `sample_metadata.json` 并计算 IoU。
- 推理 manifest 只有 `sample_id/image_path/instruction/split`；GT 在 `results/sample_metadata.json`，只用于评估与报告可视化。
- 样本选择只使用标注元数据（区域数、目标面积、split），不使用模型预测或 GT 来选择“好看”的样本。

### 4.2 官方 baseline 对齐

- 严格加载 986 项 state，0 missing / 0 unexpected。
- 官方预处理：短边 800、最长边 1333、ImageNet normalize。
- 官方后处理：`pred_logits.sigmoid().max(dim=2)`；GT 目标 = 第一个 region；Top-1/Top-5 IoU>0.5。
- 完整 test 4723 条：Top-1 **50.67%**、Top-5 **87.95%**、Mean IoU **0.4577**，与论文 50.01/87.00 基本一致。

### 4.3 指令解析

- 规则解析器优先，支持：
  - `Find the red car to the left of the black car`（target_relative_to_anchor=left，anchor.relation_to_target=right）；
  - `with a white SUV above it`、`a red truck at the bottom left`；
  - `Object:<target><relation>[<caption>]` 标注格式（11/4723 test 条）；
  - 类别同义词：sedan/taxi→car，commercial vehicle/vehicle→truck，tricycle→motorcycle，man/woman→person 等。
- 规则失败时用本地 Qwen3-4B（`apply_chat_template` + 贪心解码 + JSON 提取）；输出 schema 明确使用 `target_relative_to_anchor`，避免左右反转；属性经白名单清洗（剔除动词/关系短语）。
- 解析缓存：`cache/parser`，key 含指令、parser 名、模型 ID/revision。

### 4.4 候选检测与分割

- Grounding DINO：prompt = 目标/参考短语 + 固定 UAV 词表（car/bus/truck/person/bicycle/motorcycle/building/tree）；阈值 0.25/0.20；逐类 NMS 0.5；最多 100 个实例。
- 原始分数保留；检测缓存 key 含图像 hash、prompt、模型 revision、阈值、NMS、max_instances。
- SAM 2.1：一次图像编码，分块 box 解码；多 mask 输出按 IoU 选最佳；空 mask 回退矩形并记录 `mask_source=bbox_fallback`；单实例失败不影响批次。
- 掩码保存为 packed NPZ（`np.packbits` + compressed），150 条仅约 5MB。

### 4.5 角色分配

- 多标签：target_score / anchor_score / context_score / distractor_score / uncertainty。
- 语义分数：检测短语 token 子集匹配 → 类别兼容回退 → 属性冲突软惩罚（×0.85），不硬删除。
- 空间一致性：中心 dx/dy + 尺度自适应容差；`near/nearest` 用归一化中心距离；对角线同时保留分量关系。
- 保护优先级：target/anchor 权重 1.0，且重叠时先应用保护。
- 阈值（debug/val 选定）：target 0.20，anchor 0.15，distractor 0.50。

### 4.6 五组实验

| 条件 | 实现 |
|---|---|
| A Original | 原图 |
| B Random | 随机矩形区域，数量/位置均匀采样，固定 seed；用 local blur + 权重 0.2，使总权重损失与 E 匹配 |
| C Target-only | 保留目标候选，其余已检测实例填 0；保护优先 |
| D Target+Anchor | 保留目标+参考候选，其余填 0 |
| E RPDS Soft | `I' = W⊙I + (1−W)⊙I_neutral`，neutral=local blur；target/anchor=1.0，distractor=0.2，uncertain/context=0.7 |

- 五组共享同一组检测/分割/角色缓存；只有 B 的随机区域是额外生成。
- 每样本记录：IoU、Top-1、Top-5、延迟、峰值显存、抑制面积、权重损失、候选数、候选 Recall、解析状态。

### 4.7 评估与统计

- `topk_metrics` 完全对齐官方口径。
- 配对 Bootstrap 95% CI（2000 次）；符号检验 p 值（精确二项）。
- 子组：样本类型、目标面积、目标候选数、parser。
- 四类案例自动选择：RPDS 成功/Baseline 失败、Baseline 成功/RPDS 失败、都成功、都失败。
- 可视化：9 面板联系表 + 每条样本 9 张单图；GT 只在报告面板出现。

---

## 5. 工程问题与修复记录

| 问题 | 根因 | 修复 | 影响 |
|---|---|---|---|
| HF 下载全部失败 | 环境变量把请求送进失效的本地代理（`127.0.0.1:7890`），HF CDN TLS 被代理重置 | 进程内移除 proxy 环境变量；`HF_ENDPOINT=https://hf-mirror.com`；`HF_HUB_DISABLE_XET=1`；并发 GET 下载 | 数据集与模型可下载 |
| `snapshot_download` 极慢 | 每个文件 HEAD → 302 → CDN，8 线程 | 自定义 24 并发 GET + 跳过已完成文件 | 5001 文件下载从数小时降到约 20 分钟 |
| 数据集 gated 403 | 用户 token 为 fine-grained 且未开 gated 权限 | 用户重新授权并开启 `canReadGatedRepos` | 合法下载，无绕过 |
| PyTorch 2.6+ `weights_only` | checkpoint 含 `argparse.Namespace` | `torch.serialization.safe_globals([argparse.Namespace])` | 严格加载成功 |
| 官方 config 本机绝对路径 | `text_encoder_type` 指向作者机器 | 适配器覆盖为本地 BERT snapshot | 可移植 |
| Deformable Attention `.so` 不兼容 | 预编译为 py3.9/310，nvcc 12.0 不支持 sm_120 | 使用仓库自带 PyTorch 实现，数值误差 2.38e-7 | 正确性不受影响，速度非官方 |
| 指令无终止标点时上游崩溃 | `bertwarper.py` 的 special-token mask 列表为空 | 仅当缺少 `.`/`?` 时补一个句号；逐样本记录 `instruction_modified` | 6/150 评测样本、15/4723 test 样本 |
| `Object:...[...]` 前缀被误解析 | 规则把 body 第一个物体当目标 | 新增 prefix parser：prefix 是 target，body 第一个物体是 anchor | 4/150 评测样本 |
| Grounding DINO 属性标签噪声 | 黑车常被标成 gray sedan | 属性冲突改为软惩罚；类别兼容回退；召回优先 | 目标/参考候选 Recall 85%/84%，但候选数 22/25 |
| 相对 `--mask-dir` 导致 `relative_to` 异常 | `Path(args.mask_dir)` 未 resolve | 统一 `.resolve()` | debug 准备恢复正常 |
| 提前加载 GT 的风险 | 初版在预测前读取 metadata | 重构为两阶段：先全部预测，再加载 GT 评估 | 满足任务书 GT 隔离要求 |

---

## 6. 测试

`tests/` 共 **65 项**单元测试，全部通过：

- `test_bbox.py`：cxcywh/xyxy 转换、IoU、官方 Top-k 语义、GT 像素→归一化。
- `test_gt_isolation.py`：推理签名不含 GT 参数、禁止 `**kwargs`、评估函数要求独立 GT。
- `test_instruction_parser.py`：左右关系方向、above/below、context 关系不泄漏到 anchor、对角线、`Object:` 前缀。
- `test_geometry.py`：图像坐标、容差、对角线分量、near 距离、最近实例。
- `test_role_assignment.py`：多标签、空间反转、无 anchor 保留全部候选、属性冲突软惩罚、near 关系、context。
- `test_mask.py`：Hard/Soft 重叠保护优先、随机面积匹配与确定性。
- `test_sample_selector.py`：确定性、图像级隔离、分层覆盖。
- `test_perception_utils.py`：prompt 构造、类别映射、NMS。
- `test_cache.py`：key 敏感性、缓存往返、损坏缓存降级。

---

## 7. 复现命令

```bash
cd /home/20261024_1/Workspace/qyh/rpds-vg

# Phase 0
/home/20261024_1/Workspace/third_party/aerialvg_env/bin/python scripts/check_environment.py --network

# 数据（已下载；授权后可重跑）
HF_ENDPOINT=https://hf-mirror.com python scripts/download_aerialvg.py --engine http --workers 24

# 数据集核查 + 清单
python scripts/check_dataset.py
python scripts/make_manifest.py
python scripts/make_full_test_manifest.py

# baseline
aerialvg_env/bin/python scripts/run_baseline.py --smoke --measure-memory
aerialvg_env/bin/python scripts/run_baseline.py \
  --manifest results/eval_manifest.csv --metadata results/sample_metadata.json \
  --output results/baseline_predictions.json --measure-memory --terminal-punctuation-workaround
aerialvg_env/bin/python scripts/run_baseline.py \
  --manifest results/full_test_manifest.csv --metadata results/full_test_metadata.json \
  --output results/full_test_baseline.json --terminal-punctuation-workaround

# Phase 2
.venvs/rpds_perception/bin/python scripts/prepare_instances.py

# Phase 3
aerialvg_env/bin/python scripts/run_experiment.py

# Phase 4
aerialvg_env/bin/python scripts/analyze_results.py
aerialvg_env/bin/python scripts/make_visualizations.py

# 可选 debug 诊断
.venvs/rpds_perception/bin/python scripts/prepare_instances.py \
  --manifest results/debug_manifest.csv --output-dir results/instances_debug \
  --mask-dir cache/masks_debug --combined-detections /tmp/debug_det.json --combined-roles /tmp/debug_roles.json
aerialvg_env/bin/python scripts/ablate_soft_weights.py

# 单元测试
aerialvg_env/bin/python -m unittest discover -s tests -p "test_*.py"
```

---

## 8. 复现性与许可证

- 随机种子 42；样本选择、随机遮挡 seed 均记录。
- 模型 revision、checkpoint SHA256、数据集文件数、配置快照均写入结果 JSON。
- 不提交数据、权重、token；`.env`/token 在 `.gitignore` 中。
- AerialVG 数据集为 gated 非商业；Grounding DINO/SAM2/Qwen 许可证需在后续论文/发布前逐一核对（本 MVE 仅本地研究使用）。
