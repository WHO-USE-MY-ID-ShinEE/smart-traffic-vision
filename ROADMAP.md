# 开发路线图（ROADMAP）

> 本文件是跨对话的"项目记忆"。新对话开始时先读本文件 + `config/datasets.yaml`。
> 勾选进度用 `- [x]`。每步都定义：目标 / 数据 / 方法 / 验收标准 / 产出物。

## 项目概况

智慧交通系统（纯软件，暂不接硬件）。核心任务：YOLO 车辆检测、车辆跨摄像头跟踪、车牌识别（LPR）、
违章行为识别、异常事件检测（全时段自动巡检）、短时流量预测。附加功能（后期）：停车与资产管理。

## 环境与数据现状（已就绪）

- 工作目录：`D:\WORK\codex-dong`；Python 3.12（Windows / PowerShell）
- 数据已全部下载校验（见 `config/datasets.yaml` 详细路径）：
  - 车辆检测：COCO（train 118,287 / val 5,000 + 标注）、Kaggle 车辆集（train 1,001 / test 175）
  - 信号灯：AI Studio 信号灯集（train 14,000 / val 2,000，COCO 格式）
  - 车辆跟踪：VeRi（train 37,778 / test 11,579 / query 1,678）
  - 车牌：CCPD2020 绿牌（train 5,769 / val 1,001 / test 5,006）
  - 违章/异常：ACCIDENT（real_videos + synthetic_videos + metadata）
  - 流量：NYC TLC 2024 全年 12 个月 parquet
- 环境：`pip install -r requirements.txt`（PyTorch 按 CUDA 版本安装）

## 开发步骤

### 步骤 1：车辆检测（YOLO）
- [x] 目标：训练出可用的车辆检测器（car/truck/bus）
- [x] 数据：COCO 车辆类 + Kaggle 车辆集（可将 Kaggle 并入训练提升小目标）
- [x] 方法：COCO 标注转 YOLO 格式 → `ultralytics` 训练 YOLOv8s/n；必要时用 COCO 预训练权重
- [x] 验收：val 集 mAP50 ≥ 0.70；推理可视化（输出带框视频/图片）
- [x] 产出：`scripts/train/train_detection.py`、`runs/detection/best.pt`、数据转换脚本
- [x] 小结（2026-08-24）：val mAP50 = 0.709（car 0.708 / truck 0.576 / bus 0.841）达标；权重 `runs/detection/yolov8s_vehicle/weights/best.pt`
### 步骤 2：信号灯检测（为违章识别打底）
- [x] 目标：检测红绿灯状态（rect_eye/sphere_eye/box_eye）
- [x] 数据：`datasets/vehicle_detection/signal_detection`（COCO 格式）
- [x] 方法：转 YOLO 格式训练，或复用步骤 1 训练框架
- [x] 验收：val 集 mAP50 ≥ 0.70
- [x] 产出：`runs/signal/best.pt`，可与检测器联合推理
  - 小结（2026-08-29）：信号灯检测 `models/traffic_light_s2tld.pt`（S2TLD 微调，mAP50≈0.915）；接入红绿灯违章判定
### 步骤 3：单摄像头多目标跟踪
- [x] 目标：对视频中车辆持续跟踪（ID 稳定）
- [x] 数据：公开交通视频（本地自摄/网上下载均可，模型不需训练）
- [x] 方法：检测器 + ByteTrack / BoT-SORT（`supervision` 库或自实现）
- [x] 验收：视频上 ID 不频繁跳变；可用 MOT 指标（MOTA/IDF1）评测
- [x] 产出：`src/tracking/` 跟踪模块、演示脚本
  - 小结（2026-08-29）：ByteTrack 单摄视频验收通过；`scripts/track/run_video.py`；ID 稳定
### 步骤 4：跨摄像头跟踪（MTMC + ReID）
- [x] 目标：不同摄像头画面中匹配同一辆车
- [x] 数据：VeRi（重识别基准）
- [x] 方法：训练 ReID 模型（如 FastReID 的 ResNet50 + ArcFace/Triplet）；提取车辆特征做跨摄匹配
- [x] 验收：VeRi 测试集 Rank-1 ≥ 0.60、mAP ≥ 0.50（参考公开基线）
- [x] 产出：`runs/reid/` 权重、`src/tracking/mtmc.py` 匹配模块
  - 小结（2026-08-29）：VeRi mAP=0.692 Rank-1=0.927；MTMC F1=0.614；权重 `runs/tracking/reid/veri_reid_best.pth`
### 步骤 5：车牌识别（LPR，中国绿牌）
- [x] 目标：检测车牌位置并识别字符（支持新能源绿牌）
- [x] 数据：CCPD2020（文件名自带标注：位置 + 字符）
- [x] 方法：YOLO 检测车牌 → CRNN/LPRNet 字符识别；或端到端
- [x] 验收：测试集车牌字符准确率（可先跑通单图 demo）
- [x] 产出：`runs/lpr/` 权重、`src/lpr/` 模块、推理脚本
  - 小结（2026-08-29）：车牌检测 mAP50=0.984，字符 94.6%/整牌 81.5%；权重 `runs/lpr/detect/weights/best.pt` + `runs/lpr/recog/best.pt`；已接 HyperLPR 作为蓝牌/通用车牌兜底，`label_to_ids` 支持 7 位蓝牌
### 步骤 6：违章行为识别
- [x] 目标：识别闯红灯 / 逆行 / 违停 / 压实线等（纯规则 + 检测）
- [x] 数据：ACCIDENT（事故）+ 步骤 2 信号灯结果
- [x] 方法：车辆轨迹（跟踪）+ 信号灯状态 + 车道线/停车线推理规则；事故帧分类可用 ACCIDENT 训练
- [x] 验收：在演示视频上输出违章告警（类别 + 时间戳 + 截图）
- [x] 产出：`src/violation/` 规则引擎、告警脚本
  - 小结（2026-08-29）：5 类违章；`scripts/infer/run_violation_anomaly.py` 合并巡检；网页实时告警
### 步骤 7：异常事件检测（全时段自动巡检）
- [x] 目标：自动检测事故 / 拥堵等异常并告警
- [x] 数据：ACCIDENT（real/synthetic 视频 + metadata）
- [x] 方法：方案 A：视频异常检测模型（帧级二分类）；方案 B：检测+启发式（急停、车流密度）
- [x] 验收：ACCIDENT 测试集 AUC ≥ 0.80（或演示巡检跑通）——**已达标（test AUC≈0.82），验收统一走 LSTM 离线巡检**
- [x] 产出：`src/anomaly/` 模型、定时巡检脚本
  - 小结（2026-08-29）：检测+启发式（拥堵/急停/impact_burst）用于实时告警；**LSTM 端到端运动时序模型 ACCIDENT test AUC≈0.82（train200/test120）达标≥0.80**（权重 `runs/anomaly/lstm_temporal.pt`，训练 `scripts/anomaly/train_temporal_lstm.py`，推理 `scripts/anomaly/run_lstm_inspection.py`）；启发式 score 仍约 0.61-0.68；`src/anomaly/`，验收以 `scripts/anomaly/run_lstm_inspection.py` 离线巡检为准
### 步骤 8：短时流量预测
- [x] 目标：预测未来 15/30/60 分钟流量（车流量/出租需求）
- [x] 数据：NYC TLC 2024 parquet（按时间/区域聚合）
- [x] 方法：特征工程（时段、天气占位、滞后特征）→ LSTM/TCN/STGCN
- [x] 验收：测试集 MAE/RMSE 低于基线（历史均值法）
- [x] 产出：`src/traffic_forecast/` 模型、训练与预测脚本
  - 小结（2026-08-29）：NYC TLC 15min 序列 LSTM；MAE 88.8 vs 基线 602.1（提升 85%）；`runs/traffic_forecast/model.pt`
### 步骤 9：系统集成
- [x] 目标：检测 → 跟踪 → 识别 → 告警 → 预测 全链路
- [x] 方法：统一配置与接口，组装推理流水线
- [x] 验收：输入视频/流，输出结构化事件（车辆、轨迹、车牌、违章、异常、流量预测）
- [x] 产出：`src/pipeline/` 或 CLI 入口、演示
  - 小结（2026-08-29）：Flask 网页多摄像头（3 视频模拟）检测/跟踪/估速/LPR/违章/异常 + 跨摄检索 + 短时流量预测；`异常推理支持启发式/LSTM 在线切换（header 可切换+差异说明）；webapp/server.py`
    - v2 完善：检测框显示类型+估速；正常绿/违规红/异常黄；每路当前车流量(辆/分)、类型直方图、未来10/20/40/60分钟独立预测直方图；违规/异常中文明细+正方形小图；实时监控/导入分析双界面（导入分析可拖拽视频、不循环、结束汇总统计）；视频D换流动车辆片段
### 步骤 10：附加功能（停车与资产管理）
- [ ] 占位：车位占用检测、停车场管理；资产（摄像头）台账管理
- [ ] 依赖：步骤 1/3 的检测与跟踪能力

## 跨对话交接要点（重要！）

- 数据集路径统一查 `config/datasets.yaml`；数据不入 git（`.gitignore`）
- 大文件下载用 `scripts/data_prep/download_watchdog.ps1`（断点续传 + 断网自愈 + EOCD 校验 + 自动解压）
  - ⚠️ 教训：同一目标文件**禁止两个下载进程并发写**（曾导致 COCO zip 损坏需重下 18GB）
  - ⚠️ 教训：PowerShell 脚本 `param()` 必须放在脚本第一条语句，否则参数静默失效
  - COCO 官方下载用 `http://` 协议（https 有 SSL 异常）
- 时区 Asia/Shanghai；用户工作日通勤（约 08:00-09:00）可能断网，长任务需看门狗自动重试
- Kaggle API 令牌：`KGAT_8a43a402b3dd4704eee84e87404dd375`
- 模型权重/运行输出均不入库，训练产物放 `runs/`
