# 项目交接文档（HANDOFF）

## 1. 项目是什么

智慧交通系统（纯软件，不接硬件）：YOLO 车辆检测 → 跟踪（单摄 MOT + 跨摄像头 ReID）→ 车牌识别 → 违章识别 → 异常事件检测 → 短时流量预测。开发按 `ROADMAP.md` 的 10 个步骤顺序推进，每步有明确验收标准。

## 2. 当前进度（2026-08-26）

**步骤 1「车辆检测」已完成并勾选**：

| 项目 | 结果 |
|---|---|
| 数据转换 | `datasets/vehicle_detection/yolo/`：train 16,625 张 / 60,468 框，val 707 张 / 2,632 框，0 坏行（car 44,426 / truck 9,973 / bus 6,069） |
| 训练 | YOLOv8s（COCO 预训练），40 epochs，batch 8，imgsz 640，RTX 5060 Laptop 8GB 约 2.3 小时 |
| 指标 | **val mAP50 = 0.709 ✅（达标 ≥0.70）**；mAP50-95 = 0.53；car 0.708 / truck 0.576 / bus 0.841 |
| 权重 | `runs/detection/yolov8s_vehicle/weights/best.pt`（22.5MB） |
| 可视化 | `outputs/detection_demo/`（单图推理 5-46ms） |

**步骤 3「单摄像头 MOT」已完成并勾选**：

- 方法：项目车辆检测权重 `runs/detection/yolov8s_vehicle/weights/best.pt` + ByteTrack。
- 输入：`test_video/1.mp4`（4935 帧，29.97fps，854×480）。
- 输出：`runs/tracking/1_tracked.mp4`（4935 帧）。
- 修复：ByteTrack 丢失轨迹按 `track_id` 去重，避免无匹配帧时 `lost` 列表指数增长导致卡死（回归测试见 `tests/smoke_tracking.py`）。
- 未做 MOTA/IDF1 定量评测，仅完成视频输出验收。

步骤 2、5-10 均未开始；步骤 3 已完成（2026-08-26）；步骤 4 已完成（2026-08-26，详见 `ROADMAP.md`）。项目整体下一步仍是**步骤 2：信号灯检测**。

**步骤 4「跨摄像头跟踪（MTMC + ReID）」已完成并勾选**：

- VeRi 官方测试：mAP=0.692，Rank-1=0.927，Rank-5=0.967，Rank-10=0.981。
- MTMC tracklet 关联：precision=0.880，recall=0.472，F1=0.614。
- 权重：`runs/tracking/reid/veri_reid_best.pth`；入口：`scripts/track/run_mtmc.py`。
- 步骤 3「单摄像头 MOT」已跑通视频验收（ByteTrack、`scripts/track/run_video.py`）。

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

`requirements.txt` 里 `supervision`/`motmetrics` 被注释；当前跟踪模块已自实现 ByteTrack/BoT-SORT，暂不需要启用。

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

## 5. 步骤 1 复现（三条命令）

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
- ByteTrack 丢失轨迹若每帧重复追加进 `lost` 列表，会在无匹配帧时指数增长导致进程卡死；已改为按 `track_id` 去重（`src/tracking/byte_track.py`）。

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
