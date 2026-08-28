"""异常事件检测模块（src/anomaly）。

采用 ROADMAP 步骤 7 的「方案 B：检测 + 启发式」，复用 src/violation 的车辆检测器
与 IoU 跟踪器，无需额外训练即可对视频/摄像头做全时段巡检，检测异常并告警：
- congestion   车流密度拥堵
- sudden_stop  车辆急停 / 异常减速
"""
