# LPR（车牌识别，中国新能源绿牌）交接说明

> 交接人：步骤 5 负责成员
> 日期：2026-08-27
> 交付方式：整个项目文件夹直发（**已去除 `datasets/CCPD2020.zip` 等大文件**，其余代码/权重/演示/派生数据均在包内）
> 状态：**步骤 5 已完成**（ROADMAP 步骤 5 已勾选）

---

## 1. 一句话总结

已按 ROADMAP 步骤 5 完成中国绿牌识别：**YOLOv8n 检测车牌 + LPRNet（CNN+BiLSTM+CTC）识别字符**，
CCPD2020 测试集端到端**字符准确率 94.6%、整牌准确率 81.5%**，检测 test mAP50 = 0.984。

## 2. 成果指标

| 模块 | 模型 | 训练 | 指标（CCPD2020 test，5006 张） |
|---|---|---|---|
| 车牌检测 | YOLOv8n（1 类 plate） | 30 epochs / MPS 约 1.7h | **mAP50 = 0.984**，mAP50-95 = 0.778，P 0.984 / R 0.954；框 IoU≥0.5 比例 97.6%（未检出 120 张） |
| 字符识别 | LPRNet（CNN+BiLSTM+CTC，66 类） | 80 epochs 早停 39 轮 / MPS 约 25min | **端到端：字符 94.6%、整牌 81.5%**；GT 裁剪：字符 93.4%、整牌 81.2% |

## 3. 包内文件清单（都已随文件夹发出）

```
config/datasets.yaml                      # 数据集路径唯一配置（含 lpr 段）
scripts/data_prep/prepare_lpr_ccpd.py     # CCPD → YOLO 标注 + 识别裁剪图/标签（支持 --split 重划分）
scripts/train/train_lpr_detection.py      # YOLOv8n 车牌检测训练
scripts/train/train_lpr_recognition.py    # LPRNet 字符识别训练
scripts/infer/visualize_lpr.py            # 端到端推理 / test 评估 / demo
src/lpr/
  ├─ ccpd.py          # CCPD 文件名解析 + 字符映射 + 裁剪
  ├─ model.py         # LPRNet 模型定义
  ├─ recognition.py   # LPRRecognizer 推理封装
  └─ README.md        # 模块使用说明
runs/lpr/detect/weights/best.pt           # ✅ 检测权重（YOLOv8n，6.2MB）
runs/lpr/recog/best.pt                    # ✅ 识别权重（LPRNet，23.9MB）
outputs/lpr_demo/                         # ✅ 12 张端到端演示标注图
datasets/lpr/                             # 派生数据（YOLO 标注 + 识别裁剪图 + labels.csv）
ROADMAP.md / HANDOFF.md                   # 已更新（步骤 5 勾选 + 小结 + 踩坑记录）
.gitignore                                # 忽略 datasets/ runs/ outputs/ *.pt
```

**未包含（需要自行准备）**：
- `datasets/ccpd2020/`（原始 CCPD2020，约 900MB，zip 未发）—— 见第 4 节恢复方式。

## 4. 数据准备（重要）

包内**没有原始数据集**，第一步先把 CCPD2020 放回原位：

1. 获取 CCPD2020（文件名格式 `xxx-xxx-bbox-顶点-8字符索引-亮度-模糊.jpg`，含 train/val/test 三个子目录）。
2. 放到 `datasets/ccpd2020/`（train 5,769 / val 1,001 / test 5,006，与 ROADMAP 记录一致）。
3. 运行数据准备（生成 YOLO 标注与识别裁剪，默认沿用官方划分，约 1 分钟）：

```bash
python scripts/data_prep/prepare_lpr_ccpd.py
# 如需重新随机划分：python scripts/data_prep/prepare_lpr_ccpd.py --split
```

> 若 `datasets/lpr/` 已在包内且路径正确，可跳过第 3 步直接推理/训练。

## 5. 如何使用（不用重训，直接推理）

```bash
# 激活环境（macOS：conda activate OpenCV）
conda activate OpenCV

# 单图/目录推理并可视化
python scripts/infer/visualize_lpr.py --source <图片或目录> \
    --detect runs/lpr/detect/weights/best.pt \
    --rec runs/lpr/recog/best.pt --out outputs/lpr_demo

# CCPD2020 test 集端到端评估
python scripts/infer/visualize_lpr.py --eval-test \
    --detect runs/lpr/detect/weights/best.pt --rec runs/lpr/recog/best.pt
```

代码内复用：`from src.lpr.recognition import LPRRecognizer`（传权重路径即用）。

## 6. 重新训练（可选，约 2 小时）

```bash
# 1) 数据准备
python scripts/data_prep/prepare_lpr_ccpd.py

# 2) 车牌检测（约 1.7h）
python scripts/train/train_lpr_detection.py --epochs 30 --batch 32 --imgsz 640

# 3) 字符识别（约 25min）
python scripts/train/train_lpr_recognition.py --epochs 80 --batch 64
```

## 7. 环境与踩坑记录（重要）

- 本机环境：macOS（Apple M2 Pro）、miniconda 环境 `OpenCV`（Python 3.12，torch 2.13，ultralytics 8.4.123，opencv 4.10），用 **MPS** 训练。
- ⚠️ 本机 `conda activate OpenCV` 后直接敲 `python` 可能仍是 Python 2.7（PATH 里 `/usr/local/bin` 在前）。
  建议用 `/Users/lijiahao/miniconda3/envs/OpenCV/bin/python`，或先修正 PATH。
- **MPS 需在普通终端运行**：受限/沙箱环境里 `torch.backends.mps.is_available()` 为 False。
- **CTC 损失在 MPS 上未实现**：脚本已在 import torch 之前设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`（不要删）。
- **macOS 多进程 DataLoader 中 cv2 解码会失败**（fork 后 codec 状态问题）：识别训练改为启动时预载入内存 + `num_workers=0`。
- **ultralytics 的 `project` 参数用绝对路径**：相对路径会被追加到默认 runs 目录（曾输出到 `runs/detect/runs/...`）。
- **MPS 上两个训练进程并行会出 NaN**（epoch 4-5 损失变 nan）：单独训练 + `deterministic=False` + `amp=False` 可避免。
- Windows/其他机器：先按 `requirements.txt` 装依赖；`config/datasets.yaml` 路径需按机器调整；PyTorch 按 CUDA 版本安装。

## 8. 已知限制与后续优化建议

- 识别错误以**形近字混淆**为主（B↔8、0↔8、2↔3），少量未检出（多为大角度/强模糊）。
- 提升方向：识别输入 48×160 → 更高分辨率；合并 train+val 增加训练数据；CTC 解码加语言模型/形近字纠错；检测可换 YOLOv8s/m 提召回。
- 如需接入后续步骤（违章识别等），可直接调 `LPRRecognizer` + YOLO 检测器组成流水线。

## 9. 数据集偏置与真实图片验证（重要）

### 9.1 数据偏置（为什么识别结果大多是"皖"）

CCPD2020 采集自合肥，样本高度集中在**安徽（皖）绿牌**：

- 抽样 train 前 2000 张省份分布：**皖 1928 张（96.4%）**、沪 41、苏 21、粤 4、浙 3、鲁 2、宁 1。
- 数据集**只有新能源绿牌（8 字符）**，没有蓝牌（7 字符）。

因此：
- **检测不受省份限制**：YOLO 学的是"车牌"目标本身，绿牌/蓝牌都能框出。
- **识别省份位置被严重带偏**：遇到沪/苏/粤等其他省份大概率也输出"皖"。
- **蓝牌不支持**：模型没见过 7 字符蓝牌，蓝牌识别结果不可用。

### 9.2 真实图片测试（2026-08-27，6 张网上小图）

| 图片 | 检测 | 识别结果 | 车牌类型 |
|---|---|---|---|
| OIP-C.8wEFaFy3iytwPSdhEBX9uQHaE8.jpeg | ✅ | 皖AD01113 | 绿牌 |
| OIP-C.jDu0iSwycsJ8bkk_smaNCAHaFg.jpeg | ✅ | 皖AF16666 | 绿牌 |
| OIP-C.Yg2Spfv4Dkh3GX__utNOdgHaFc.jpeg | ✅ | 皖AD068（错） | 蓝牌 |
| OIP-C.ak_NFEnflb4x00cjJS-8AwHaFQ.jpeg | ✅ | 皖AD088868（错） | 蓝牌 |
| OIP-C.ZaXN9utpnqVkaeEL7vkWYQHaE8.jpeg | ⚠️ 低置信度 0.25 | 皖KF64000（存疑） | 绿牌 |
| OIP-C.xZiZaJd1I6ILrWP7A3p0QwHaE7.jpeg | ❌ 未检出 | — | 图内无清晰车牌 |

标注图 `outputs/lpr_demo/*_lpr.jpg`，车牌放大图 `outputs/lpr_demo/*_crop.png`。

### 9.3 结论与建议

- 当前模型在 **CCPD2020 绿牌 test 集**上达标（字符 94.6% / 整牌 81.5%），但**真实多省份/蓝牌场景不可直接用**。
- 若需支持其他省份 + 蓝牌，建议：
  1. 绿牌检测+识别保留现模型；蓝牌另接通用 LPR 模型（如 HyperLPR 等公开权重）。
  2. 补数据重训：加入其他省份绿牌样本（CCPD 其他子集）与蓝牌样本（如 ccpd_base），重训识别模型。
  3. 训练脚本 `train_lpr_recognition.py` 已支持直接换数据重训。
