# 项目交接文档（HANDOFF）

> 面向接手者。**开始干活前先读**：本文件 → `ROADMAP.md` → `config/datasets.yaml` → `README.md`。
> 本文件记录"当前状态 + 怎么跑 + 接着做什么"；`ROADMAP.md` 记录进度与验收标准。
> 最后更新：2026-08-29（网页 v2 完善：估速/每路独立预测/方形截图/双界面，修复 /api/sources 500）

## 1. 项目是什么

智慧交通系统（纯软件，不接硬件）：YOLO 车辆检测 → 跟踪（单摄 MOT + 跨摄 ReID）→ 车牌识别 → 违章识别 → 异常事件检测 → 短时流量预测。开发按 `ROADMAP.md` 的 10 步推进。

## 2. 当前进度（2026-08-29）——步骤 1-9 已完成

| 步骤 | 状态 | 关键结果 / 产物 |
|---|---|---|
| 1 车辆检测 | ✅ | YOLOv8s 自研，val mAP50=0.709（`runs/detection/yolov8s_vehicle/weights/best.pt`） |
| 2 信号灯 | ✅ | `models/traffic_light_s2tld.pt`（S2TLD 微调，mAP50≈0.915） |
| 3 单摄 MOT | ✅ | ByteTrack 视频验收，`scripts/track/run_video.py` |
| 4 跨摄跟踪 | ✅ | VeRi mAP=0.692/Rank-1=0.927；MTMC F1=0.614；`runs/tracking/reid/veri_reid_best.pth` |
| 5 车牌识别 | ✅ | 检测 mAP50=0.984；字符 94.6%/整牌 81.5%；`runs/lpr/detect`+`runs/lpr/recog` |
| 6 违章识别 | ✅ | 5 类违章；`scripts/infer/run_violation_anomaly.py` |
| 7 异常检测 | ✅ | 拥堵/急停/impact_burst；ACCIDENT AUC≈0.68（演示验收） |
| 8 流量预测 | ✅ | NYC TLC 15min+LSTM；MAE 88.8 vs 基线 602.1（提升 85%）；`runs/traffic_forecast/model.pt` |
| 9 集成 | ✅ | **Flask 网页多摄像头**（4 视频模拟）+ 跨摄检索；`webapp/server.py` |
| 10 附加 | ◻ | 停车与资产管理（占位，未开始） |

## 3. 环境搭建（Windows / PowerShell）

```powershell
conda create -n sts python=3.12 -y
conda activate sts
# PyTorch 按 CUDA 装（当前 torch 2.11.0+cu128，RTX 5060 Laptop 8GB）
pip install -r requirements.txt
```

每次开新终端跑训练/推理前设置：
```powershell
$env:YOLO_CONFIG_DIR = "D:\WORK\codex-dong\.ultralytics"
$env:MPLCONFIGDIR    = "D:\WORK\codex-dong\.mplconfig"
```

## 4. 目录与约定

```
config/            # datasets.yaml / tracking.yaml / violation.yaml / anomaly.yaml
src/common/        # 统一配置(config.py)、几何、车道、日志
src/detection/ src/tracking/ src/lpr/ src/violation/ src/anomaly/ src/traffic_forecast/
scripts/           # data_prep|train|infer|track|anomaly
webapp/            # server.py + templates/index.html（网页界面）
runs/  models/  outputs/   # 权重/运行产物（不入 git）
datasets/          # 原始数据（不入 git，clone 后需自行获取）
```

- **组员成果已整合到主项目根**（不再是三个独立 `*-组员` 目录；那份副本仍保留供对照）。src/scripts/config/runs/models/tests 均已合并。
- 类 ID 约定：车辆检测 0=car, 1=truck, 2=bus；违章模块用 COCO 类别 2/3/5/7。
- 数据不入 git：`datasets/`、`runs/`、`models/`、`*.pt`、`webapp` 权重均被 `.gitignore` 排除。

## 5. 如何运行网页验收（核心）

```powershell
# 启动网页（默认 http://127.0.0.1:8000）
python webapp/server.py
# 浏览器打开 http://127.0.0.1:8000 ，页面自动启动 4 个"摄像头"（本地视频模拟）
```

网页提供：
- 4 个视频流（实时检测框 + 跟踪 ID + 车牌 + 事件标注）
- 每摄像头事件列表（违章 violation / 异常 anomaly / 车牌 lpr）
- 跨摄像头车辆检索（选一辆车 → 查其他摄像头最相似车辆，ReID 特征余弦）
- 短时流量预测（15/30/45/60 分钟）

验收视频源为 ACCIDENT 真实 CCTV 片段（`webapp/server.py` 的 `DEMO_VIDEOS`）。

**v2 新增（2026-08-29）**：
- 车辆估速：检测框上显示车辆类型 + 估算速度（km/h，像素速度×经验系数，属估速）
- 框颜色：正常=绿色，违规=红色，异常=黄色
- 每摄像头统计：**当前车辆数、当前车流量(辆/分)、累计车流量、车辆类型直方图**、未来车流量预测直方图（横轴=时间 15/30/45/60 分钟，纵轴=车流量）
- **每路视频独立短时流量预测**：用该路实时车流量(辆/分)外推 15/30/45/60 分钟（各摄像头互不相同；顶部另保留全局 LSTM 预测 `/api/forecast`）
- 中文违章/异常信息 + **略大的正方形**小图截图（`/crops/<name>`，96px 以上，含违规/异常车辆小区域）
- 主/副双界面切换按钮；副界面可拖拽上传视频（不循环），结束后展示总车辆数/总类型直方图/总车流量/未来车流量预测直方图 + 带截图的违章/异常明细
- 视频A-D 为 4 路本地视频模拟多摄像头（`DEMO_VIDEOS`）：视频D 换成 `test_video/1.mp4` 流动车辆片段（原 ACCIDENT CCTV 空景对验收帮助小）
- 所有 UI 标题不重复出现需求描述括号（如"副界面（单路视频，不循环）"→"副界面"）

## 6. 关键复现命令

```powershell
# 车辆检测训练
python scripts/train/train_detection.py
# 违章+异常+信号灯 合并巡检（单视频）
python scripts/infer/run_violation_anomaly.py --source <视频或0> --max-frames 300
# 单摄跟踪
python scripts/track/run_video.py <视频> --max-frames 300
# 流量预测训练
python scripts/train/train_traffic_forecast.py
# 单元测试（29 项）
python -m pytest tests -q
```

## 7. 踩坑记录（务必读）

- **`$env:YOLO_CONFIG_DIR` 必须设**，否则 ultralytics 写 AppData 权限报错。
- **ReID 模型加载后必须 `.eval()`**：`load_reid_model` 不自动 eval，BatchNorm 对 batch=1 会抛 "Expected more than 1 value per channel"，被异常吞掉导致跨摄特征为空（`webapp/server.py` 已修）。
- `python` 若装的是 py2 需用 miniconda 的 python；组员(S2TLD/违章)在 macOS/MPS 训练，本机 Windows/CUDA 路径需按机器改（config 用相对路径已兼容）。
- 下载大文件：同一目标禁止两进程并发写；`download_watchdog.ps1` 断点续传；COCO 用 `http://`。
- 中文路径：OpenCV `imread/imwrite` 不支持中文，存图用 `imencode+tofile`（`src/common/` 已封装）。
- 违章/异常推理默认 `yolov8n.pt`（COCO 权重，首次运行自动下载）；信号灯权重在 `models/`。
- `apply_patch` 在 PowerShell 传中文 patch 会失败，改用手写文件或 Python 写文件。
- **`/api/sources` 曾返回 500**：`make_worker` 传入 `Path(source)`，而 `CameraWorker.status()` 直接塞 `Path` 进 JSON，`jsonify` 无法序列化。修复：`status()` 中 `str(self.source)`。

## 8. 已知限制（如实告知验收方）

- **车牌识别偏置**：CCPD2020(绿牌/皖)训练，真实多省份/蓝牌识别不可用；网页视频为 CCTV 远景，LPR 触发较少（cam2 已触发 1 次）。如需普查可另接 HyperLPR 或补蓝牌重训（`train_lpr_recognition.py` 支持换数据）。
- **异常检测 AUC≈0.68**：未达 ROADMAP 的 0.80，但演示巡检（拥堵/急停/撞击瞬间）已跑通；提升需端到端视频时序模型或真实域自训练。
- **truck 类 AP 偏低(0.576)**：车辆检测已知短板。
- **跨摄检索为"相似度排序"演示**：对 ACCIDENT 非同一场景视频，匹配是特征相似度而非真实同一车；真实跨摄请用 VeRi 评测结果（mAP=0.692, F1=0.614）。

## 9. 下一步建议（可选）

1. 提高异常 AUC≥0.80：端到端视频时序模型，或合成检测器真实域自训练。
2. 车牌：接入蓝牌/通用 LPR（HyperLPR）或补 CCPD 其他子集重训。
3. 违章行为精细化：手工标定实线/停止线（`config/violation.yaml`）提升准确率。
4. 性能与部署：4 摄像头并行约 16-22 fps；可加帧率控制/模型量化，或用摄像头输入替代视频源。

## 10. 团队协作规范

- 每完成一步：勾选 `ROADMAP.md` + 加小结 + 更新本文件进度表。
- 代码小而聚焦：路径读 `config/*.yaml`；入口 `argparse`；风格参考现有脚本。
- 不提交 `datasets/`、`runs/`、`models/`、`*.pt`、`outputs/`、`.ultralytics/`。
- 踩坑追加到第 7 节。