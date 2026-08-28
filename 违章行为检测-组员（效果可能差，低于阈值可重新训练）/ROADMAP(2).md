# 开发路线图（ROADMAP）

> 本文件是跨对话的"项目记忆"。新对话开始时先读本文件 + `config/datasets.yaml`。
> 勾选进度用 `- [x]`。每步都定义：目标 / 数据 / 方法 / 验收标准 / 产出物。
> ⚠️ 本文件基于团队版 `ROADMAP(1).md` 更新（2026-08-28 完成 1/2/3/4/6/7，9 部分完成）：
> 实际项目位置 `C:\Users\翟昱焜\Documents\ChatGPT\ks`（旧版 `D:\WORK\codex-dong` 本机不存在）；数据统一 `D:\data`。

## 项目概况

智慧交通系统（纯软件，暂不接硬件）。核心任务：YOLO 车辆检测、车辆跨摄像头跟踪、车牌识别（LPR）、
违章行为识别、异常事件检测（全时段自动巡检）、短时流量预测。附加功能（后期）：停车与资产管理。

## 环境与数据现状（已就绪）

- 工作目录：`C:\Users\翟昱焜\Documents\ChatGPT\ks`；Python 3.12（conda `ks`，`C:\miniconda\envs\ks`）
- GPU：RTX 4060 Laptop 8GB；torch 2.13.0+cu132；ultralytics 8.4.128
- 数据统一在 `D:\data`（见 `config/datasets.yaml`）：
  - 信号灯：S2TLD → `D:\data\traffic_light\s2tld`（YOLO，train 1100 / val 122，5 类）
  - 事故帧分类：Kaggle cctv_accident → `D:\data\accident\cctv_accident`
  - ACCIDENT 基准：`D:\data\ac`（2027 real + 2211 synthetic + metadata-real.csv）
  - 合成集转 YOLO 车辆检测：`D:\data\accident\synthetic_yolo`（train 8096 / val 900，nc=8 兼容 COCO id）
  - 运动特征缓存：`D:\data\accident\motion_feats`

## 开发步骤

### 步骤 1：车辆检测（YOLO）
- [x] 目标/数据/方法/验收/产出：COCO+Kaggle 车辆类 → ultralytics YOLOv8s/n
- [x] 小结（2026-08-24）：val mAP50=0.709（car 0.708/truck 0.576/bus 0.841）；权重 `runs/detection/yolov8s_vehicle/weights/best.pt`
- [x] 补充（2026-08-26，本机）：默认推理 `yolov8n.pt`；另训练 `models/vehicle_synthetic.pt`（合成集 mAP50=0.797，覆盖率↑但时序 AUC 0.647<0.677，默认仍用 yolov8n）
### 步骤 2：信号灯检测（为违章识别打底）
- [x] 数据：S2TLD（5 类 red/green/yellow/off/wait_on）；方法：VOC→YOLO→微调
- [x] 验收：val mAP50 ≥ 0.70 ✅；产出 `models/traffic_light_s2tld.pt`
- [x] 小结（2026-08-26）：S2TLD 微调 **mAP50≈0.915**，已接入闯红灯规则；红灯检测加外形/位置过滤（面积≤2%、宽高比 0.3~4、中心在上 60%），减少红色广告牌误判
### 步骤 3：单摄像头多目标跟踪
- [x] 方法：检测器 + ByteTrack；产出 `src/tracking/`、`runs/tracking/1_tracked.mp4`
- [x] 小结（2026-08-26）：ByteTrack 跑通 `test_video/1.mp4`（4935 帧）；修复 lost 列表指数增长卡死 bug；暂未做 MOTA/IDF1 定量
### 步骤 4：跨摄像头跟踪（MTMC + ReID）
- [x] 数据：VeRi；方法：ReID（ResNet50）+ tracklet 关联；产出 `runs/tracking/reid/veri_reid_best.pth`
- [x] 小结（2026-08-26）：VeRi mAP=0.692 / Rank-1=0.927 / Rank-5=0.967 / Rank-10=0.981；MTMC 关联 P=0.880 R=0.472 F1=0.614
### 步骤 5：车牌识别（LPR，中国绿牌）
- [ ] 目标/数据（CCPD2020）/方法（YOLO+LPRNet）/验收/产出：未开始
### 步骤 6：违章行为识别
- [x] 目标：闯红灯 / 逆行 / 违停 / 压实线 / 事故（纯规则 + 检测）
- [x] 数据：S2TLD（信号灯）+ 视频；方法：车辆轨迹 + 信号灯状态 + 时空规则
- [x] 验收：演示视频输出违章告警（类别+时间戳+截图）✅
- [x] 产出：`src/violation/`（detector/tracker/rules/engine/event）、`config/violation.yaml`、`tests/test_rules.py` 全绿
- [x] 小结（2026-08-26~28）：
  - 5 类违章全覆盖；闯红灯 auto/manual 双模式（红灯方向逼近判定 + 红灯抑制急停）
  - 逆行 auto：车道方向推断**只用最近 150 帧流量**（flow_window），并加「同向占比 minority_ratio」过滤 → 消除跨场景/整片集体误判（40→9）
  - 压实线：**虚实线区分**（沿线连续亮线占比≥0.85 判实线）+ **手工实线标定** `lane_crossing.lines`（最可靠）
  - 事故：**框重叠碰撞默认关闭**（货车/大车路过误报多）；采用「异常急停 + 急转(≥100°、3帧平滑) + 撞击瞬间 impact_burst」；货车+货箱用「出生重叠且刚性同速」判同一辆车
### 步骤 7：异常事件检测（全时段自动巡检）
- [x] 目标：自动检测事故 / 拥堵等异常并告警
- [x] 数据：ACCIDENT（D:\data\ac）+ cctv_accident；方法：方案 A 帧级二分类（ResNet18/ultralytics 已试）；方案 B 检测+启发式 ✅
- [x] 验收：演示巡检跑通 ✅（`run_inspection.py` / `run_violation_anomaly.py` 定时循环）；AUC≈0.68（0.80 未达，原因见下）
- [x] 产出：`src/anomaly/`（heuristics/engine/motion/event）、`config/anomaly.yaml`、`scripts/anomaly/*`、`tests/test_anomaly.py` 全绿
- [x] 小结（2026-08-26~28）：
  - 启发式+平滑30 AUC≈0.68（100 test 视频）为当前最佳；ResNet18 外观分类 cctv val acc=0.888 但无助于同片段时序定位；合成检测器 AUC 0.647；帧级分类学不到（前/后视觉相似）
  - 新增 `impact_burst`（画面运动能量突增，检测无关，低画质/翻车也能抓撞击瞬间）+ 场景切换过滤
  - 拥堵/急停 + 红灯抑制（红灯时正常停车不报急停）
### 步骤 8：短时流量预测
- [ ] 数据：NYC TLC 2024 parquet；方法 LSTM/TCN/STGCN；未开始
### 步骤 9：系统集成
- [ ] 全链路（检测→跟踪→识别→告警→预测）未完成
- [ ] 进度：**步骤 2+6+7 合并巡检可用**：`scripts/infer/run_violation_anomaly.py`（一行命令，单遍共享车辆+信号灯检测/跟踪，输出 signal/violation/anomaly/impact_burst 四类事件，含 `--interval-seconds` 定时循环）
### 步骤 10：附加功能（停车与资产管理）
- [ ] 占位：车位占用检测、停车场管理；资产台账

## 清晰版长视频实测（16 个 Good/Excellent ACCIDENT 片段拼接，3212 帧，2026-08-28，v18）

| 事件 | 数量 | 说明 |
|---|---|---|
| 事故 | 48 | 异常急停 37 + 急转 11（框重叠碰撞已默认关闭）|
| 逆行 | 9 | 近窗流量 + 同向占比过滤后低位 |
| 压实线 | 27 | 虚实线区分（0.85 阈值）|
| 闯红灯 | 3 | 外形/位置过滤后 |
| impact_burst | 1 | 撞击瞬间（拼接视频切镜头已过滤）|

## 跨对话交接要点（重要！）

- 数据集路径统一查 `config/datasets.yaml`；数据不入 git（`.gitignore`）
- 项目路径含中文：OpenCV `imread/imwrite` 不支持中文路径 → 存图统一 `imencode + tofile`；数据放 `D:\data`
- 本机网络：GitHub/HuggingFace/常见镜像**不可达**（`download.pytorch.org` 可达，已下 `models/resnet18.pth`）
- 大文件下载用 `scripts/data_prep/download_watchdog.ps1`；同一目标文件禁止并发写；PowerShell `param()` 放首行；COCO 用 http
- Kaggle API 令牌：`KGAT_8a43a402b3dd4704eee84e87404dd375`
- 模型权重/运行输出不入库，训练产物放 `runs/`
- ultralytics 输出路径：分类任务套 `runs/classify/`，检测任务套 `runs/detect/`
- 规则调参集中在 `config/violation.yaml`（accident/wrong_way/lane_crossing/red_light）与 `config/anomaly.yaml`
