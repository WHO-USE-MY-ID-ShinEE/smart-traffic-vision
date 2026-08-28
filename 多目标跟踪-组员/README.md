# 智慧交通系统（Smart Traffic System）

纯软件实现的智慧交通解决方案（当前阶段不接入硬件）。基于计算机视觉与时间序列模型，
覆盖车辆检测、多目标/跨摄像头跟踪、车牌识别、违章行为识别、异常事件检测与短时流量预测。

## 功能模块

| 模块 | 任务 | 核心方法（规划） | 已就绪数据集 |
|---|---|---|---|
| `src/detection` | 车辆检测（YOLO 训练主用） | YOLOv8/v11（Ultralytics） | COCO、Kaggle 车辆集、信号灯集 |
| `src/tracking` | 多目标跟踪 / 跨摄像头（MTMC） | ByteTrack/BoT-SORT + ReID（VeRi 训练） | VeRi |
| `src/lpr` | 车牌识别（中国车牌） | 检测 + CRNN 识别（CCPD 训练） | CCPD2020 绿牌 |
| `src/violation` | 违章行为识别（事故/闯红灯/逆行等） | 检测 + 时空规则推理 | ACCIDENT、信号灯集 |
| `src/anomaly` | 异常事件检测（全时段自动巡检） | 视频异常检测 + 检测告警 | ACCIDENT |
| `src/traffic_forecast` | 短时流量预测 | LSTM/TCN/STGCN（NYC TLC 训练） | NYC TLC 2024 |
| （后续附加） | 停车与资产管理 | 占位，后期规划 | - |

> 说明：ACCIDENT 同时支撑违章识别与异常事件检测；AI Studio 数据集归类为信号灯检测。

## 项目结构

```
├── config/                # 全局配置（数据集路径、训练超参）
├── datasets/              # 各任务数据集（不入库，见 .gitignore）
├── src/
│   ├── common/            # 通用工具（日志、可视化、数据加载）
│   ├── detection/         # 车辆检测
│   ├── tracking/          # 跟踪与跨摄像头 ReID
│   ├── lpr/               # 车牌识别
│   ├── violation/         # 违章行为识别
│   ├── anomaly/           # 异常事件检测
│   └── traffic_forecast/  # 短时流量预测
├── scripts/
│   ├── data_prep/         # 数据准备脚本（下载/校验/转换）
│   └── train/             # 各模块训练入口
├── tests/                 # 单元测试
└── notebooks/             # EDA 与实验分析
```

## 环境准备

```bash
# 建议 Python 3.10+
python -m venv .venv
# Windows: .venv\Scripts\activate ; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> PyTorch 请按显卡 CUDA 版本从 https://pytorch.org 安装对应 wheel，再安装其余依赖。

## 数据就绪状态

数据集已下载并校验完毕（详见 `config/datasets.yaml` 的路径说明）：

| 任务 | 数据集 | 规模 | 状态 |
|---|---|---|---|
| 车辆检测 | COCO（train2017+val2017+标注） | 19.5GB / 123,293 文件 | ✅ |
| 车辆检测 | Kaggle 车辆检测集 | 1,179 张 | ✅ |
| 信号灯检测 | AI Studio 信号灯集 | 16,004 文件 | ✅ |
| 车辆跟踪 | VeRi | 51,051 文件 | ✅ |
| 车牌识别 | CCPD2020 绿牌 | 11,777 文件 | ✅ |
| 违章/异常 | ACCIDENT | 6,452 文件（18.8GB） | ✅ |
| 流量预测 | NYC TLC 2024（12 个月） | 0.6GB | ✅ |

## 开发路线（建议顺序）

1. 车辆检测：整理 COCO/Kaggle 为 YOLO 格式，训练 YOLO 车辆检测器
2. 车辆跟踪：训练 VeRi ReID 模型，接 ByteTrack 实现单摄跟踪与跨摄像头匹配
3. 车牌识别：CCPD 训练检测+识别模型
4. 违章识别：基于检测结果 + 车道/信号灯规则推理
5. 异常事件检测：ACCIDENT 训练事故检测，构建全时段巡检
6. 流量预测：NYC TLC 特征工程 + 时序模型
7. 附加功能：停车与资产管理

## 训练与推理

各模块训练脚本入口位于 `scripts/train/`，配置统一读取 `config/datasets.yaml`。
骨架阶段先以模块为单位独立推进，后续按需串联为完整流水线（检测 → 跟踪 → 识别 → 告警）。

当前进度：`src/tracking` 已实现 VeRi ReID 训练与 mAP/CMC 评估、ByteTrack/BoT-SORT、
跨摄像头 MTMC 关联和 YOLOv8 视频跟踪，推荐从 `notebooks/tracking_veRi.ipynb` 开始运行。
