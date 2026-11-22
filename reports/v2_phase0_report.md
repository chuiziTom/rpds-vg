# RPDS-VG v2 Phase 0：代码审查与 Bug 修复报告

日期：2026-11-22
范围：只做代码审查、Bug 修复、单元测试和诊断性重算；未实现 SigLIP2，未实现 Feature Gate，未重跑 AerialVG。

## 0. 结论

Phase 0 的 A–F 六项问题全部修复；新增/更新后共 **94 项单元测试全部通过**。真实 test 的 693 条多 Anchor 指令审计显示：**0 条记录出现“关系数 > 关系短语数”**；第一轮只算 `regions[1]` 的 Anchor Recall 为 **83.70%**，按全部辅助 GT Region 匹配后修正为 **89.09%（147/165）**。

第一轮的五组实验结果、预测和可视化均未覆盖。Phase 0 的 Anchor Recall 诊断只使用缓存的 v1 Grounding DINO 检测结果，没有重新运行任何感知模型。

## 1. 修复项 A–F

### A. 多 Anchor 关系重复绑定

**问题**：v1 用相邻 mention 的 `pre_text` / `post_text` 分别查找关系短语。位于 anchor B 与 anchor C 之间的同一个短语会同时出现在 B 的 post-text 和 C 的 pre-text 中，导致同一关系被绑定到两个 anchor。

**修复**：

- 新增 `_relation_spans()`：一次性提取所有非重叠关系短语及其字符区间。
- 新增 `_assign_anchor_relations()`：每个关系短语只分配给一个 anchor，使用局部语法规则：
  - `target to the left of anchor` → 后面的 anchor，`attachment="pre"`；
  - `anchor above it` → 前面的 anchor，`attachment="post"`；
  - `anchor A and below anchor B` → B，`attachment="pre"`；
  - `A above it and B below it` → A / B 各自 post，不重复。
- `Anchor` 新增 `relation_attachment` 与 `relation_geometry_supported` 字段。
- 补齐上下文类别（`flower bed`、`terminal`、`parking space`、`wall`、`guardrail` 等），避免未识别上下文物体导致关系短语“跨越”到下一个 anchor。
- 前缀格式 `Object:<target><relation>[...]` 的 `_same_entity` 改为属性感知：白色轿车与银色轿车不再被误判为同一实例。

**验证**：

- 新增 `tests/test_multi_anchor_v2.py`（8 项）。
- 真实 test 审计：693 条多 Anchor 记录，`records_with_more_relations_than_spans = 0`。
- 真实例子：
  - “A white sedan … with a gray van at the bottom right it and a gray van at the top left it.” → 两个 gray van 分别为 `lower_right` / `upper_left`，不再被前置的 `next to the flower bed` 污染。
  - “A silver SUV … a white van at the top left and a black SUV at the bottom left.” → 两个 anchor 分别 `upper_left` / `lower_left`。
  - “A white sedan … with a white SUV on the right and a black sedan below it.” → `right` / `below`，无重复。

### B. `nearest` 关系

**问题**：v1 用固定阈值（0.15 / 0.30 倍图像对角线）代替最近邻排序；`nearest` 没有真正比较同语义候选。

**修复**：

- 新增 `_distance_rank_scores()`：
  - `nearest`：按距离对**同语义候选**排序，最近 1.0、第二 0.75、第三 0.5，其余 0；同距离并列。
  - `near`：相对最近距离，`<=1.5x` 为 1.0、`<=2.5x` 为 0.75，不使用固定像素阈值。
- 距离排名使用 `semantic_score(strict=True)`：属性冲突的实例不参与近邻排序（避免红车被当成黑车的 anchor 候选）。
- Anchor 评分改为“固定 target，对所有同语义 anchor 候选一起排名”，避免每个 anchor 只对单个 target 排名而全部得 1.0。
- 排名对整体尺度缩放不变。

**验证**：`tests/test_role_assignment_v2.py` 中 3 个黑车距离 10/100/200，anchor 分数为 0.9 / 0.765 / 0.63；整体缩放 100 倍后完全一致。

### C. `front/behind`

**问题**：图像坐标的上下关系不能代表真实前后；v1 没有明确处理，可能把 front/behind 当作可几何验证的关系。

**修复**：

- `Anchor.relation_geometry_supported=False` 用于 `front` / `behind`。
- 角色分配中：
  - 不以 unsupported relation 做空间门控；
  - `InstanceRole.relation_uncertain=True`；
  - `uncertainty >= 0.6`；
  - `distractor_score = 0.0`，不产生 `distractor` 标签。
- 解析器保留原始关系（便于报告），但不会把它当成 above/below。

**验证**：`test_front_relation_disables_strong_distractor` 通过；150 条评测中有 5 条 `relation_uncertain` 样本。

### D. `uncertain_margin`

**问题**：`RoleConfig.uncertain_margin` 在 v1 中定义但未使用。

**修复**：实现为**阈值附近的不确定带**：

- 目标/参考分数距阈值 `<= uncertain_margin` 时，标记 `uncertain`，提高 uncertainty，禁止 `distractor` 标签。
- `distractor` 只在 `role_conf < min(target_threshold, anchor_threshold) - uncertain_margin` 且无其他标签时产生。
- 配置值仍为 0.15，现在有实际作用。

**验证**：`test_uncertain_margin_marks_borderline_as_uncertain` 与 `test_zero_margin_does_not_create_borderline_uncertainty`。

### E. Anchor Recall 评价

**问题**：v1 只用 `regions[1]` 计算 Anchor Recall。多 Anchor 样本会漏算，且可能把错误的辅助区域当作 Anchor。

**修复**：

- 新增 `src/rpds/evaluation/anchor_matching.py`：
  - `phrase_similarity()`：类别兼容 + token Jaccard + 属性 Jaccard；属性冲突不匹配。
  - `match_anchors()`：对所有辅助 GT Region（index ≥ 1）与所有解析 anchor 做**一对一贪心匹配**。
  - `anchor_candidate_recall()`：按匹配到的 GT Anchor 逐个计算候选框 Recall。
- 只有语义对应的辅助 Region 才计入 Anchor；建筑、道路等不匹配的 Region 不计入。
- 更新 `run_experiment.py` 的后续评估路径：新增 `anchor_candidate_recall_v2`、`num_matched_anchors`、匹配详情；保留旧字段用于第一轮对照。
- 新增 `scripts/eval_anchor_recall_v2.py`，在缓存的 v1 检测结果上重算，不重跑模型。

**修正结果（150 条第一轮评测样本，仅诊断）**：

| 指标 | v1 口径（regions[1]） | v2 修正口径（全部辅助 Region） |
|---|---:|---:|
| Anchor Recall@0.5 | 83.70% | **89.09%** |
| Anchor 平均最佳 IoU | 0.7425 | — |
| 含 GT Anchor 的样本 | 135 | 135 |
| 至少匹配到 1 个 Anchor 的样本 | — | **135 / 135** |
| 匹配到的 GT Anchor 总数 | — | 165 |
| 命中数 | — | 147 |
| 未匹配 GT Region | — | **0** |
| 未匹配解析 Anchor | — | 21（解析过提取，不是漏 GT） |

候选数量仍然很高：平均 **22.53** 个 target candidates、**25.25** 个 anchor candidates。Phase 0 没有解决候选精度问题；这是 Phase 1 SigLIP2 的目标。

### F. 缓存失效

**修复**：

- `CACHE_FORMAT_VERSION` 升级为 `rpds-cache-v2`。
- 新增版本常量：`PARSER_VERSION=rule-v2`、`QWEN_PARSER_VERSION=qwen-v2`、`DETECTOR_VERSION=gdino-v1`、`SAM_VERSION=sam2.1-v1`、`SIGLIP2_VERSION=siglip2-v1`、`ROLE_ASSIGNMENT_VERSION=roles-v2`、`FEATURE_GATE_VERSION=feature-gate-v1`。
- `parser_key` 包含 parser version；`detector_key` 包含 algorithm version；`prediction_key` 包含 algorithm version。
- 新增 `role_assignment_key`：包含 image hash、instruction、parser version、detector/SigLIP2/SAM revision、完整 role config、角色算法版本。
- `prepare_instances.py` 新增 `pipeline_hash`（包含检测阈值、词表、SAM/Qwen revision、role config、所有算法版本）；旧 per-sample JSON 缺少 `pipeline_hash`，会被判定为缓存失效并重算。
- 修改角色分配代码或配置后，不会继续读取旧角色结果。

**验证**：`tests/test_cache_v2.py`（5 项）覆盖 parser version、detector version、role config、SigLIP2 revision、pipeline hash 的敏感性。

## 2. 额外修复

| 问题 | 修复 |
|---|---|
| 上下文类别缺失导致关系跨物体 | 增加 flower bed / terminal / parking space / wall / guardrail / curb / median / bridge / tunnel / roadside |
| `excavator` / `jeep` / `cyclist` 未识别 | 增加类别同义词（excavator→truck、jeep→suv、cyclist→bicycle） |
| `red and white tank truck` 属性丢失 | `_expand_phrase` 支持 `and` 连接的颜色/属性；增加 electric/loaded/tank/flatbed 等属性词 |
| 前缀格式属性冲突被误过滤 | `_same_entity` 要求属性有交集，白色轿车与银色轿车不再视为同一实例 |
| 解析结果无版本字段 | `ParsedInstruction.parser_version`（rule-v2 / rule-prefix-v2 / qwen-v2） |

## 3. 真实数据多 Anchor 审计

对象：`data/AerialVG/annotation/vg_test_odvg.jsonl`，4723 条记录，其中 693 条包含 ≥3 个 GT Region。

| 项 | 数值 |
|---|---:|
| 多 Anchor 记录 | 693 |
| 解析状态 ok | 689 |
| 解析状态 no_anchor | 4 |
| 解析出的 Anchor 总数 | 1354 |
| 带关系的 Anchor | 1283 |
| `post` 归属 | 1206 |
| `pre` 归属 | 77 |
| 无关系 | 71 |
| **关系数 > 关系短语数的记录** | **0** |
| 共享同一关系文本的记录 | 4（均为两个 anchor 合法地处于同一方向，如都在 top right） |

人工检查的 10 条示例全部符合“每个 anchor 一个关系、无重复绑定”的预期；详见 `results/v2_phase0_multi_anchor_audit.json`。

## 4. 测试

- 总测试数：**94**（v1 65 + v2 新增 29）。
- 新增：
  - `tests/test_multi_anchor_v2.py`（8）
  - `tests/test_role_assignment_v2.py`（5）
  - `tests/test_anchor_matching.py`（8）
  - `tests/test_cache_v2.py`（5）
  - `tests/test_gt_isolation_v2.py`（3）
- 运行命令：

```bash
/home/20261024_1/Workspace/third_party/aerialvg_env/bin/python -m unittest discover -s tests -p "test_*.py"
```

结果：`Ran 94 tests ... OK`。

## 5. GT 隔离

- `parse_instruction(text)` 只接受文本。
- `assign_roles(parsed, instances, config, image_width, image_height)` 不包含 GT/box/mask 参数。
- `AerialVGAdapter.predict` 签名保持 `image, instruction, sample_id, topk, measure_memory`。
- 静态检查：`language/`、`perception/`、`relation/`、`grounding/` 下的推理模块均不导入 `evaluation.anchor_matching`。
- `scripts/eval_anchor_recall_v2.py` 分两阶段：先对所有样本完成解析与角色分配，再加载 GT 计算匹配与 Recall。

## 6. Phase 0 验收

| 检查项 | 状态 |
|---|---|
| A 多 Anchor 关系修复 + 真实数据审计 | ✅ |
| B `nearest` 最近邻排序 | ✅ |
| C `front/behind` 标记 uncertain、不强抑制 | ✅ |
| D `uncertain_margin` 实现 | ✅ |
| E 全部辅助 GT Region 的 Anchor Recall | ✅（89.09% vs 83.70%） |
| F 缓存失效（模型/解析/角色/算法版本） | ✅ |
| 单元测试 | ✅ 94/94 |
| GT 隔离 | ✅ |
| 未覆盖第一轮结果 | ✅ |
| 未实现 SigLIP2 / Feature Gate | ✅ 按 Phase 0 范围 |

## 7. 风险与限制

1. 关系归属仍是启发式规则；复杂从句、anchor-anchor 关系、未识别物体仍可能出错。Phase 0 只保证“一个短语不被重复绑定”，不保证所有语法都正确。
2. 21 个解析 Anchor 未匹配到 GT Region，属于规则解析过提取；Phase 2 的角色分配需要继续依赖 SigLIP2 和置信度策略。
3. 候选数量仍为 22.53 / 25.25，Phase 0 没有解决候选精度；这必须由 Phase 1 属性匹配解决。
4. 150 条第一轮评测样本仅用于 Phase 0 诊断和词表缺口检查，**不用于 v2 Confirmatory Test 调参**；v2 的 Development/Confirmatory 划分必须在 Phase 1 重新构建，并排除第一轮 150 条图像。
5. `front/behind` 的 5 条 relation_uncertain 样本在后续 v2 中应保持“不抑制”的保守策略。
6. 未重新运行 Qwen；`no_anchor` 的 4 条多 Anchor 记录未强行补全，保留为解析失败。

## 8. 下一阶段

Phase 0 已完成并停止。Phase 1 应只做 SigLIP2 独立能力验证：

- 检查 `google/siglip2-so400m-patch14-384` 的许可证、下载、显存与 Transformers 兼容性；
- 建立 Development Set（Validation-only images）与 Confirmatory Test（Test-only images，排除第一轮 150 条）；
- 在 Development Set 上验证 Region Crop 策略、属性识别与候选排序；
- 如果 SigLIP2 无法可靠区分 UAV 小目标属性，停止并给出 NO-GO 或替代方案。

在 Phase 0 验收通过前，不进入 SigLIP2 或 Feature Gate。
