# RPDS-VG Phase 0 环境报告

生成时间：2026-11-22（Asia/Shanghai）
机器：单机 RTX PRO 6000 Blackwell（用户指定本轮只用该机器）
探针原始数据：`reports/environment_probe.json`
探针脚本：`scripts/check_environment.py`

## 0. 结论摘要

| 检查项 | 状态 | 事实依据 |
|---|---|---|
| GPU 与驱动 | ✅ 可用 | RTX PRO 6000 Blackwell Workstation Edition，97887 MiB，驱动 580.178.04，CUDA 13.0 |
| PyTorch / CUDA | ✅ 可用 | torch 2.8.0+cu128，CUDA build 12.8，`cuda.is_available()=True`，compute capability 12.0 |
| AerialVG 官方权重 | ✅ 已就绪 | `checkpoints/aerialvg.pth`，725,198,638 bytes，SHA256 `f563437f...cc812` |
| AerialVG 官方代码 | ✅ 已就绪 | `third_party/AerialVG`，commit `db33e1dc733911853c5e132394d2e00b024334db` |
| AerialVG 单图推理 | ✅ 通过 | 严格加载 986 项，0 missing / 0 unexpected；800×1066 前向 0.62s，峰值显存 1.82GB |
| AerialVG 数据集 | ✅ 已解决 | 用户已接受 gated 非商业条款并登录；经 hf-mirror 下载 5001 张图、1.3GB；核查 PASS |
| HF 网络 | ⚠️ 部分可用 | `huggingface.co` / `github.com` 不可达；`hf-mirror.com`、ModelScope、阿里云 PyPI 可达 |
| 磁盘 / 内存 | ✅ 充足 | 项目所在盘可用 768.3GB；内存 125GB |
| CUDA Extension | ⚠️ 未编译 | 系统 nvcc 12.0 不能编译 sm_120；当前使用已数值验证的 PyTorch fallback |

**一句话结论：硬件、官方模型与基线均已验证可用；AerialVG 数据集 gated 授权已解除并完成下载，Phase 1–4 实验已完成。**

## 1. 硬件

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| 显存 | 97,887 MiB（torch 报告 101.97 GB） |
| Compute Capability | 12.0（Blackwell, sm_120） |
| 驱动 | 580.178.04 |
| 驱动支持的最高 CUDA | 13.0 |
| 内存 | 125 GiB（可用约 119 GiB） |
| 磁盘 | `/` 1.8T，已用 1.0T，可用 768.3GB |
| OS | Ubuntu 24.04.5 LTS, x86_64, kernel 7.0.0-42-generic |

当前 GPU 上仅桌面进程占用约 300MB，实验可用显存接近全部 96GB。

## 2. 软件环境

### 2.1 已存在且可用的基线环境

| 项 | 值 |
|---|---|
| 路径 | `/home/20261024_1/Workspace/third_party/aerialvg_env` |
| 类型 | Python venv（`include-system-site-packages = true`，继承 miniconda `graphnav`） |
| Python | 3.10.22 |
| torch | 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| transformers | 4.57.6 |
| timm | 1.0.30 |
| huggingface_hub | 0.36.2 |
| numpy | 1.26.4 |

该环境是 2026-11-01 为 AerialVG 验证建立的历史环境；本轮未修改它。

### 2.2 其他可用环境

| 环境 | Python | torch | transformers | 备注 |
|---|---|---|---|---|
| micromamba `vlm-test` | 3.11.18 | 2.10.0+cu128 | 5.20.2 | 已具备 `Sam2Model`、`AutoModelForZeroShotObjectDetection`、accelerate；缺 scipy/skimage |
| micromamba `wevisone-vl` | 3.12.16 | 2.11.0+cu130 | 5.12.1 | 备选 |
| micromamba `xiaomi-lens` | 3.11.18 | 2.10.0+cu128 | 5.4.0 | 备选 |
| micromamba base | 3.15.2 | 无 | 无 | 不用于实验 |

`uv 0.13.5` 与 `git-lfs` 已安装，可用于创建隔离 venv。

### 2.3 CUDA Toolkit 与编译

- 系统 `nvcc`：CUDA 12.0（`/usr/bin/nvcc`），**不支持 sm_120**。
- `/usr/local/cuda*` 不存在。
- 仓库中存在历史预编译 `.so`（cpython-39/310），本轮未加载、未验证，不作为可用依赖。
- 当前 AerialVG 推理使用仓库自带 `multi_scale_deformable_attn_pytorch` 作为算子 fallback；历史记录中 CPU/CUDA 最大绝对误差 2.38e-7，梯度可回传（`third_party/aerialvg_validation/deformable_fallback_results.json`）。
- 若后续需要官方编译算子，需安装 CUDA 12.8+ toolkit 并以 sm_120 编译；不得复用旧二进制。

## 3. 资产与复现信息

| 资产 | 路径 | 版本/校验 |
|---|---|---|
| AerialVG 官方代码 | `third_party/AerialVG` → `/home/20261024_1/Workspace/third_party/AerialVG` | commit `db33e1dc733911853c5e132394d2e00b024334db` |
| AerialVG 权重 | `checkpoints/aerialvg.pth` → `/home/20261024_1/Workspace/third_party/aerialvg_assets/aerialvg.pth` | 725,198,638 bytes；SHA256 `f563437fd0b6f3a2e8e1b037ce15ef6ad40c81aead385fb81dae01c7953cc812` |
| BERT（官方 text encoder） | HF cache `models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594` | 已缓存 |
| 官方 demo 图 | `third_party/AerialVG/images/demo.JPG` | 4000×3000 |

官方 `config/config_cfg.py` 仍含作者本机绝对路径：
`text_encoder_type = '/home/liujunli/ceph/.../models--google-bert--bert-base-uncased'`。
本项目适配层会将其替换为本地 BERT snapshot（或 HF ID），不修改上游文件本身。

## 4. 网络与模型/数据访问

| 端点 | 状态 | 说明 |
|---|---|---|
| `huggingface.co` | ❌ 不可达 | TLS `SSL_ERROR_SYSCALL`（代理隧道可建立但握手失败） |
| `hf-mirror.com` | ✅ HTTP 200 | 环境已设置 `HF_ENDPOINT=https://hf-mirror.com` |
| `www.modelscope.cn` | ✅ HTTP 200 | 未发现 AerialVG 数据集 |
| `mirrors.aliyun.com/pypi` | ✅ HTTP 200 | 可用于 pip 安装 |
| `github.com` | ❌ 不可达 | 直连与代理均失败 |
| `conda.anaconda.org` | ❌ 不可达 | 新建 conda 环境需先解决 channel 访问 |
| 本地代理 | 127.0.0.1:7890（mihomo） | CONNECT 可建立；HTTPS 握手失败，HTTP 返回 502 |

### 4.1 公开模型可达性（hf-mirror API）

以下模型均为 public，未 gated，经镜像可下载（本轮尚未下载）：

| 模型 | gated | 计划用途 |
|---|---|---|
| `IDEA-Research/grounding-dino-tiny` | false | 候选实例检测 |
| `facebook/sam2.1-hiera-base-plus` | false | 实例分割 |
| `Qwen/Qwen3-4B-Instruct-2507` | false | 本地指令解析 |
| `Ideallll/AerialVG` | false | 已下载权重 |

### 4.2 AerialVG 数据集（已解除阻塞）

> 2026-11-22 更新：用户已用本人账号接受非商业条款并提供具备 `canReadGatedRepos` 的 token；数据集已完整下载（5001 张图，1.3GB），`scripts/check_dataset.py` 核查 PASS。以下保留最初的访问核查记录。

HF API 事实：

- `id = IPEC-COMMUNITY/AerialVG`
- `gated = "auto"`，`private = false`
- gated 条款要求：Organization / Country / Email，以及“仅非商业用途”勾选
- 规模：993 张图片，图片合计约 0.3GB；3 个 annotation jsonl 合计约 24MB
  - `annotation/vg_test_odvg.jsonl` 2,369,148 bytes
  - `annotation/vg_val_odvg.jsonl` 2,370,734 bytes
  - `annotation/vg_train_odvg.jsonl` 18,926,512 bytes
- 未授权下载实测：`HTTP 403`，返回
  `Access to dataset IPEC-COMMUNITY/AerialVG is restricted and you are not in the authorized list.`
- 本机无 HF token：`HF_TOKEN` 未设置，`~/.cache/huggingface/token` 不存在。
- ModelScope 无该数据集（API 返回“不存在的数据集”）。

**结论：在用户用本人 HF 账号接受条款并提供 token 之前，Phase 1 的 20 条/100–200 条批量实验无法开始。**

## 5. 官方代码核查（为 Phase 1 准备）

| 文件 | 实际行为/风险 |
|---|---|
| `demo.py` | 预处理 `RandomResize([800], max_size=1333)` + ImageNet normalize；`load_model` 使用 `strict=False`；token_spans 分支引用未定义变量 `text_prompt`，本项目不复用该分支 |
| `eval.py` | 官方评估：`pred_logits.sigmoid().max(dim=2)[0]` 取文本 token 最大分；`gt_box = t["boxes"][0]`，即 **annotation 第一个 region 是定位目标**；Top-1 = rank-0 框 IoU>0.5，Top-k = 前 k 框最大 IoU>0.5 |
| `datasets/odvg.py` | VG 模式读取 `grounding.regions[*].bbox/phrase` 与 `grounding.caption`；test transform 固定短边 800、最长边 1333 |
| `config/config_cfg.py` | `topk=15`、`relation_weight=0.4`、`hidden_dim=256`；`text_encoder_type` 为作者本机绝对路径 |
| `model/AerialVG/ms_deform_attn.py` | 尝试 `import MultiScaleDeformableAttention`，失败仅 warning，然后走 PyTorch 实现路径 |

官方评估口径的关键点：**GT 目标 = 第一个 region**；其余 region 是参考物体/其他短语，不能全部当作目标。该行为需在数据到手后用真实 annotation 再核对一次。

## 6. 基线冒烟测试（本机实测）

命令：`aerialvg_env/bin/python /tmp/rpds_smoke.py`（使用官方仓库代码 + 官方权重 + 官方 demo 预处理，未改上游源码）

| 指标 | 结果 |
|---|---|
| checkpoint 严格加载 | `strict=True` 通过，0 missing / 0 unexpected |
| 加载耗时 | 1.41s |
| 输入 | 3×800×1066（原图 4000×3000） |
| 单次前向 | 0.617s |
| 峰值显存 | 1.82GB |
| Top-1 query | 0，分数 0.7072 |
| Top-5 分数 | 0.7072 / 0.5344 / 0.4796 / 0.4770 / 0.4381 |
| 数值检查 | logits/boxes 全部 finite |

该结果与 2026-11-01 历史记录（`third_party/aerialvg_validation/inference.log`）逐位一致，说明本机可复现官方权重推理。

## 7. 建议的环境方案（Phase 1/2）

1. **基线环境**：沿用已验证的 `aerialvg_env`（torch 2.8.0+cu128 / transformers 4.57.6），不修改、不重装。
2. **感知环境**：以 micromamba `vlm-test` 为 base，用 `python -m venv --system-site-packages` 建立隔离 venv（例如 `.venvs/rpds_perception`），只向 venv 安装缺失依赖（scipy、scikit-image 等）。不污染 vlm-test 本体。
3. **不新建 conda 环境**：当前 conda channel 不可达；若后续必须，先解决 `conda-forge` 镜像访问。
4. **模型下载**：统一设置 `HF_ENDPOINT=https://hf-mirror.com`，模型缓存沿用 `~/.cache/huggingface/hub`。
5. **CUDA Extension**：MVE 阶段先用数值验证过的 PyTorch fallback；若编译，安装 CUDA 12.8+ toolkit 后从源码编译并记录耗时差异。

## 8. 许可与合规

- AerialVG 仓库未发现 LICENSE 文件；`ms_deform_attn.py` 头部标注 Apache-2.0（源自 Grounding DINO / Deformable DETR）。
- AerialVG 数据集 gated，条款明确 **非商业用途**。
- Grounding DINO tiny、SAM 2.1、Qwen3-4B 的许可证需在下载前逐一核对并记录到 `reports/implementation_report.md`。
- 不提交数据集、权重、token 到 git。

## 9. 当前阻塞与下一步

原阻塞（已解除）：AerialVG 数据集 gated 授权。用户已完成授权，token 具备 `canReadGatedRepos`，数据集下载与核查通过。

后续已完成的工作：

- 官方 baseline：单图、20 条 debug、150 条评测、完整 4723 条 test；
- Phase 2：Grounding DINO + SAM 2.1 + 规则/Qwen 解析 + 角色分配；
- Phase 3：五组图像级实验；
- Phase 4：评估、配对统计、四类案例可视化。

## 10. 2026-11-22 更新：模型下载、网络根因与完整基线

### 10.1 网络根因与解决

- 最初 `huggingface.co`、`github.com`、`conda.anaconda.org` 不可达；`127.0.0.1:7890` 代理隧道可建立但 TLS 握手被重置。
- 根因：环境变量 `http_proxy/https_proxy` 把所有请求送进失效代理；HF CDN（`us.aws.cdn.hf.co`）**直连是可用的**。
- 解决：下载/推理进程内移除 proxy 环境变量，设置 `NO_PROXY=*`；`HF_ENDPOINT=https://hf-mirror.com`；`HF_HUB_DISABLE_XET=1`；对 5001 个数据集文件使用 24 并发 GET。
- 结果：数据集 1.3GB 完整下载；Grounding DINO 0.69GB、SAM2 0.32GB、Qwen3-4B 7.6GB 下载成功。

### 10.2 模型 revision

| 模型 | revision |
|---|---|
| Grounding DINO tiny | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| SAM 2.1 hiera-base-plus | `b7320756a13354e7530a63935656d35b2f91a290` |
| Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` |

### 10.3 完整 test 基线

| 指标 | 实测 | 论文 |
|---|---:|---:|
| Top-1 Acc@0.5 | 50.67% | 50.01% |
| Top-5 Acc@0.5 | 87.95% | 87.00% |
| Mean IoU | 0.4577 | — |
| 样本数 | 4723/4723 成功 | — |

官方评测口径已验证，可作为后续实验的可信基线。

### 10.4 感知环境

- `rpds-vg/.venvs/rpds_perception`：基于 micromamba `vlm-test` 的隔离 venv（`--system-site-packages`），Python 3.11.18，torch 2.10.0+cu128，transformers 5.20.2。
- 未向 base/vlm-test 环境安装任何包。
- AerialVG baseline 仍使用已存在的 `aerialvg_env`（Python 3.10.22，torch 2.8.0+cu128），未修改。
