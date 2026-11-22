# AerialVG 数据集核查报告

- 标注目录：`/home/20261024_1/Workspace/qyh/rpds-vg/data/AerialVG/annotation`
- 图片目录：`/home/20261024_1/Workspace/qyh/rpds-vg/data/AerialVG/images`
- 磁盘图片数：5001
- 尺寸抽检：150 张，不匹配 0 张

## val

- 记录数：4723（唯一图片 2946，同一图片多条标注 1777）
- 缺失图片：0
- 区域数分布：{1: 56, 2: 3940, 3: 724, 4: 2, 5: 1}
- 分层分布：{'multi_anchor': 727, 'relation': 3532, 'small_target': 408, 'attribute_only': 56}
- 目标相对面积：p10=0.00055，median=0.00187
- bbox 顺序错误：0；越界：0
- 首区域带 relation：0；空 caption：2

## test

- 记录数：4723（唯一图片 2970，同一图片多条标注 1753）
- 缺失图片：0
- 区域数分布：{1: 50, 2: 3980, 3: 688, 4: 4, 5: 1}
- 分层分布：{'relation': 3563, 'small_target': 417, 'multi_anchor': 693, 'attribute_only': 50}
- 目标相对面积：p10=0.00055，median=0.00182
- bbox 顺序错误：0；越界：0
- 首区域带 relation：0；空 caption：0

## train

- 记录数：37788（唯一图片 4876，同一图片多条标注 32912）
- 缺失图片：0
- 区域数分布：{1: 399, 2: 31919, 3: 5439, 4: 23, 5: 8}
- 分层分布：{'multi_anchor': 5470, 'relation': 28668, 'small_target': 3251, 'attribute_only': 399}
- 目标相对面积：p10=0.00056，median=0.00185
- bbox 顺序错误：0；越界：0
- 首区域带 relation：0；空 caption：20

## 拆分图像重叠

- test&train: 2956
- test&val: 1896
- train&val: 2936

## 结论

PASS
