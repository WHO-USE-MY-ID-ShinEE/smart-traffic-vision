# 训练脚本目录

各模块训练入口将逐步补充：

- `train_detection.py` — YOLO 车辆检测训练（COCO 车辆类 / Kaggle / 信号灯）
- `train_reid.py` — VeRi ReID 模型训练（跨摄像头跟踪）
- `train_lpr.py` — 车牌检测 + 识别训练（CCPD2020）
- `train_violation.py` — 违章/事故识别训练（ACCIDENT）
- `train_forecast.py` — 流量预测模型训练（NYC TLC）

配置统一从 `config/datasets.yaml` 读取数据集路径。
