# 项目交接文档（HANDOFF）

## 1. 项目是什么

智慧交通系统（纯软件，不接硬件）：YOLO 车辆检测 → 跟踪（单摄 MOT + 跨摄像头 ReID）→ 车牌识别 → 违章识别 → 异常事件检测 → 短时流量预测。开发按 `ROADMAP.md` 的 10 个步骤顺序推进，每步有明确验收标准。

## 2. 当前进度（2026-08-25）

**步骤 1「车辆检测」已完成并勾选**：

| 项目 | 结果 |
|---|---|
| 数据转换 | `datasets/vehicle_detection/yolo/`：train 16,625 张 / 60,468 框，val 707 张 / 2,632 框，0 坏行（car 44,426 / truck 9,973 / bus 6,069） |
| 训练 | YOLOv8s（COCO 预训练），40 epochs，batch 8，imgsz 640，RTX 5060 Laptop 8GB 约 2.3 小时 |
| 指标 | **val mAP50 = 0.709 ✅（达标 ≥0.70）**；mAP50-95 = 0.53；car 0.708 / truck 0.576 / bus 0.841 |
| 权重 | `runs/detection/yolov8s_vehicle/weights/best.pt`（22.5MB） |
| 可视化 | `outputs/detection_demo/`（单图推理 5-46ms） |

**步骤 5「车牌识别（LPR，中国绿牌）」已完成（2026-08-27，macOS/MPS 环境）**：

| 项目 | 结果 |
|---|---|
| 数据 | CCPD2020 绿牌，沿用官方划分 train 5,769 / val 1,001 / test 5,006；派生数据 `datasets/lpr/`（YOLO 标注 + 识别裁剪） |
| 检测 | YOLOv8n，30 epochs，batch 32，imgsz 640，MPS 约 1.7h |
| 检测指标 | **test mAP50 = 0.984**；框 IoU≥0.5 比例 97.6%（5006 张未检出 120 张） |
| 识别 | LPRNet（CNN+BiLSTM+CTC，66 类字符），80 epochs 早停于 39 轮，MPS 约 25min |
| 识别指标 | **test 字符准确率 94.6%、整牌准确率 81.5%（端到端）**；GT 裁剪下字符 93.4%/整牌 81.2% |
| 权重 | `runs/lpr/detect/weights/best.pt`（YOLOv8n）、`runs/lpr/recog/best.pt`（LPRNet） |
| 可视化 | `outputs/lpr_demo/`（test 图端到端标注） |

其余步骤（2-4、6-10）为 `- [ ]` 未开始；本机（macOS）只做了步骤 5。

## 3. 环境搭建（Windows / PowerShell）

```powershell
# 1) Python 3.12（当前机器用 miniconda，已装好）
conda create -n sts python=3.12 -y
conda activate sts

# 2) 先按显卡 CUDA 版本从 pytorch.org 装 PyTorch（当前：torch 2.11.0+cu128）
# 3) 再装其余依赖
pip install -r requirements.txt
```

**每次开新终端跑训练/推理前，先设置环境变量（重要，否则 ultralytics 回退到 AppData 报权限错误）：**

```powershell
$env:YOLO_CONFIG_DIR = "D:\WORK\codex-dong\.ultralytics"
$env:MPLCONFIGDIR    = "D:\WORK\codex-dong\.mplconfig"
```

`requirements.txt` 里 `supervision`/`motmetrics` 被注释，到步骤 3（跟踪）时再启用。

## 4. 目录与约定

```
config/datasets.yaml   # 所有数据集路径的唯一配置来源，不要硬编码路径
scripts/data_prep/     # 数据下载（download_watchdog.ps1）与格式转换
scripts/train/         # 各任务训练入口（步骤 1：train_detection.py）
scripts/infer/         # 推理可视化
src/<module>/          # 各任务模块代码（detection/tracking/lpr/violation/anomaly/traffic_forecast）
runs/                  # 训练输出与权重（不入 git）
datasets/              # 原始数据（不入 git，clone 后需自行获取）
outputs/               # 演示/可视化产物（不入 git）
```

- **数据不入 git**：新成员 `git clone` 后 `datasets/` 是空的，需按 `ROADMAP.md` 的"跨对话交接要点"自行下载（大文件用 `scripts/data_prep/download_watchdog.ps1`）。
- **权重/运行输出不入 git**：`*.pt`、`runs/`、`outputs/` 均在 `.gitignore`。
- 类 ID 约定：车辆检测 0=car, 1=truck, 2=bus（见 `datasets/vehicle_detection/yolo/dataset.yaml`）。

## 5. 步骤 5（LPR）复现与说明

环境：macOS（Apple M2 Pro），`conda activate OpenCV`（Python 3.12，torch 2.13，MPS 可用）。
⚠️ 本机 PATH 里 `/usr/local/bin` 的 python2.7 排在前面，激活 conda 后直接敲 `python` 可能仍指向 2.7，
建议用 `/Users/lijiahao/miniconda3/envs/OpenCV/bin/python` 或先修正 PATH。

```bash
# 1) 数据准备（CCPD 文件名 -> YOLO 标注 + 识别裁剪图/标签；默认沿用官方划分）
python scripts/data_prep/prepare_lpr_ccpd.py            # 加 --split 可重新随机划分

# 2) 车牌检测（YOLOv8n）
python scripts/train/train_lpr_detection.py --epochs 30 --batch 32 --imgsz 640

# 3) 字符识别（LPRNet + CTC）
python scripts/train/train_lpr_recognition.py --epochs 80 --batch 64

# 4) 推理 / 端到端评估
python scripts/infer/visualize_lpr.py --source <图/目录> --detect runs/lpr/detect/weights/best.pt \
    --rec runs/lpr/recog/best.pt --out outputs/lpr_demo
python scripts/infer/visualize_lpr.py --eval-test --detect runs/lpr/detect/weights/best.pt \
    --rec runs/lpr/recog/best.pt
```

## 5b. 步骤 1 复现（三条命令）

```powershell
# 1) 转换：COCO 车辆类(car/truck/bus) + Kaggle → YOLO 格式
python scripts/data_prep/convert_coco_kaggle_yolo.py

# 2) 训练：40 epochs，输出 runs/detection/yolov8s_vehicle/
python scripts/train/train_detection.py

# 3) 推理可视化：source 可为单图/目录/视频
python scripts/infer/visualize_detection.py `
  --weights runs/detection/yolov8s_vehicle/weights/best.pt `
  --source datasets/vehicle_detection/coco/val2017 --out outputs/detection_demo
```

可调参数：训练脚本支持 `--epochs/--batch/--imgsz/--device/--name`；推理脚本支持 `--conf`。

## 6. 车辆检测问题报告

- **`$env:YOLO_CONFIG_DIR` 必须设**，否则 ultralytics 写 AppData 会权限报错。
- 权重完整路径是 `runs/detection/yolov8s_vehicle/weights/best.pt`，不是 `runs/detection/best.pt`。
- 下载大文件：**同一目标文件禁止两个下载进程并发写**（曾导致 COCO zip 损坏重下 18GB）；PowerShell 脚本 `param()` 必须在第一条语句；COCO 官方下载用 `http://`（https 有 SSL 异常）。
- Kaggle API token 在 `ROADMAP.md` 的"跨对话交接要点"里（注意别外泄）。
- 时区 Asia/Shanghai；owner 工作日通勤时段（约 08:00-09:00）可能断网，长任务用看门狗自动重试。
- truck 类 AP 偏低（0.576）是已知短板，后续若需要可：加 truck 数据增强、更多 truck 样本、换更大模型。

## 6b. LPR 踩坑记录（macOS）

- **MPS 需要沙箱外运行**：沙箱内 `torch.backends.mps.is_available()` 为 False，训练/推理命令需在普通终端跑。
- **CTC 损失在 MPS 上未实现**：`nn.CTCLoss` 报 `NotImplementedError`，必须在 `import torch` **之前**设置
  `PYTORCH_ENABLE_MPS_FALLBACK=1`（脚本内已处理；否则报错）。
- **macOS 多进程 DataLoader 中 cv2 解码会失败**（fork 后 codec 状态问题）：识别训练改为启动时把裁剪图
  预载入内存（~90MB）并用 `num_workers=0`，见 `train_lpr_recognition.py`。
- **ultralytics 的 `project` 参数要用绝对路径**：相对路径会被追加到默认 runs 目录下
  （曾输出到 `runs/detect/runs/lpr/...`）。
- **MPS 上 YOLO 训练偶发 NaN**：两个 MPS 训练进程并行时在 epoch 4-5 出现 NaN（资源竞争），
  单独训练 + `deterministic=False` + `amp=False` 可避免。
- 训练首个 epoch 后 val mAP50 已达 0.99（CCPD 单车牌目标简单），30 epochs 主要提升 mAP50-95。
- 识别常见错误是形近字混淆（B↔8、0↔8、2↔3），如需更高精度可加大输入分辨率/更多数据/语言模型纠错。

## 7. 下一步怎么做：步骤 2 信号灯检测

目标：检测红绿灯状态（类 rect_eye / sphere_eye / box_eye），验收 val mAP50 ≥ 0.70，产出 `runs/signal/best.pt`。

数据已就绪：`datasets/vehicle_detection/signal_detection/`（train 14,000 / val 2,000，COCO 格式，路径见 `config/datasets.yaml` 的 `signal` 段）。

建议做法（复用步骤 1 框架，避免重复造轮子）：

1. **转换**：写 `scripts/data_prep/convert_signal_yolo.py`（可参考 `convert_coco_kaggle_yolo.py` 的 COCO→YOLO 部分），输出 `datasets/vehicle_detection/signal_detection/yolo/` + `dataset.yaml`（3 个类）。转换后抽查可视化确认框位置正确。
2. **训练**：直接复用现有训练脚本，只换数据和实验名：
   ```powershell
   python scripts/train/train_detection.py --data datasets/vehicle_detection/signal_detection/yolo/dataset.yaml --name yolov8s_signal
   ```
   （若脚本里 `--name` 前缀不匹配 `runs/signal/`，可加 `--project runs/signal` 或在脚本内指定；验收产物统一放 `runs/signal/best.pt`）
3. **验证**：推理可视化 + val 集 mAP50 ≥ 0.70。
4. **收尾**：勾选 `ROADMAP.md` 步骤 2 的 5 行、加一行小结（日期/指标/权重路径）、更新本文件"当前进度"。

## 8. 团队协作规范

- 每完成一个步骤：**勾选 `ROADMAP.md` 对应行 + 在"小结"行记录日期/指标/产物路径 + 更新本文件进度表**。
- 代码改动保持小而聚焦：新脚本放 `scripts/` 对应子目录，路径一律读 `config/datasets.yaml`，入口用 `argparse`，风格参考现有脚本。
- 不提交：`datasets/`、`runs/`、`outputs/`、`*.pt`、`.ultralytics/`。
- 并行推进不同模块前，先在群里对齐任务分工，避免两人同时改同一脚本。
- 有任何"踩坑教训"，追加到第 6 节，方便后来人。

## 9. 常用命令备忘

```powershell
# 校验 GPU 可用
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 快速推理单张图
python scripts/infer/visualize_detection.py --weights runs/detection/yolov8s_vehicle/weights/best.pt --source <某张图片路径>
```
