# 项目交接文档（HANDOFF）

> 面向接手者。**开始干活前先读**：本文件 → `ROADMAP.md` → `config/datasets.yaml` → `README.md`。
> 本文件记录"当前状态 + 怎么跑 + 接着做什么"；`ROADMAP.md` 记录进度与验收标准。
> 最后更新：2026-08-29（网页异常推理支持启发式/LSTM 切换 + LSTM 离线巡检定为验收项）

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
| 7 异常检测 | ✅ | 启发式(拥堵/急停/撞击) 实时告警；**LSTM 端到端时序模型 ACCIDENT test AUC≈0.82 达标，验收统一走 `run_lstm_inspection.py` 离线巡检（见 §5）**（`runs/anomaly/lstm_temporal.pt`） |
| 8 流量预测 | ✅ | NYC TLC 15min+LSTM；MAE 88.8 vs 基线 602.1（提升 85%）；`runs/traffic_forecast/model.pt` |
| 9 集成 | ✅ | **Flask 网页多摄像头**（3 视频模拟）+ 跨摄检索；`webapp/server.py` |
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
# 浏览器打开 http://127.0.0.1:8000 ，页面自动启动 3 个"摄像头"（本地视频模拟）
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
- 实时监控(原主界面)/导入分析(原副界面) 双界面切换按钮；导入分析可拖拽上传视频（不循环），结束后展示总车辆数/总类型直方图/总车流量/未来车流量预测直方图 + 带截图的违章/异常明细
- 视频A/C/D 为 3 路本地视频模拟多摄像头（`DEMO_VIDEOS`，已去掉旧视频B）：A/C 保留（CCTV）、视频D=`rAqvr6D_CwU_00.mp4`（多车道高速持续车流）
- 异常推理模式切换：header 提供「规则引擎(启发式) / LSTM」按钮，默认启发式；切换后各摄像头实时异常检测用所选模式，并提供「差异说明」面板对比两种推理（启发式 AUC≈0.61-0.68 事件级可解释；LSTM 在线逐帧 AUC≈0.82 更准、需约30帧预热）
- 所有 UI 标题不重复出现需求描述括号（如"副界面（单路视频，不循环）"→"副界面"）

**异常检测验收项（LSTM 离线巡检）**：
- 网页实时告警为启发式（AUC≈0.61-0.68），**不作为异常检测验收**；验收统一以 **LSTM 端到端时序模型离线巡检**为准。
- 复现：`python scripts/anomaly/run_lstm_inspection.py --source <视频> --thr 0.5`，对 ACCIDENT/演示视频逐帧输出异常概率、耗时、事件 JSON，并生成 `outputs/lstm_inspection.mp4`（异常帧红框标注）。
- 判据（须全部满足）：
  1. 链路跑通：`extract_motion_features.py` → `train_temporal_lstm.py`（train200/test120）。
  2. **ACCIDENT test AUC ≈ 0.82 ≥ 0.80**。
  3. 巡检视频（如 `Z4kg2Ev3vhk_00.mp4`）能输出异常事件与红框可视化。
- 权重 `runs/anomaly/lstm_temporal.pt`；训练 `scripts/anomaly/train_temporal_lstm.py`；推理 `scripts/anomaly/run_lstm_inspection.py`。
- 网页实时巡检亦接入 LSTM 在线推理：header 可切换「规则引擎(启发式)/LSTM」，默认启发式；LSTM 为在线逐帧（约 30 帧预热），非离线全片归一化。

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
# 异常 LSTM 时序模型：先抽运动特征，再训练/推理
python scripts/anomaly/extract_motion_features.py --split train --max-videos 200 --out outputs/motion_feats
python scripts/anomaly/train_temporal_lstm.py --feats-root outputs/motion_feats --max-train-videos 200 --max-test-videos 120
python scripts/anomaly/run_lstm_inspection.py --source <视频> --thr 0.5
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
- **HyperLPR3 在 Windows 初始化报 `PermissionError`**：`down_model_zip` 解压后未关闭 `zipfile.ZipFile` 就 `os.remove`,导致 zip 被占用；已 patch 第三方 `hyperlpr3/.../config/configuration.py`（先 `f.close()` 再删除并容错）。
- **异常评估脚本跑不动**：曾用 `dcfg["datasets"]["accident_bench"]`，实际 `datasets.yaml` 是 `violations.accident`；且带 BOM 导致 SyntaxError。已统一改为 `violations.accident` 并去除 BOM。
- **ACCIDENT 跨视频评估**：`MotionBurstDetector` 需逐视频 `reset()`，否则分辨率切换时 `cv2.absdiff` 尺寸不匹配崩溃。
- **`/api/sources` 曾返回 500**：`make_worker` 传入 `Path(source)`，而 `CameraWorker.status()` 直接塞 `Path` 进 JSON，`jsonify` 无法序列化。修复：`status()` 中 `str(self.source)`。
- **前端 JS 双引号嵌套会导致整页 JS 失效**：`webapp/templates/index.html` 的 `renderModeInfo` 中 `tag` 一行写成 `"...class=\"x\"..."`（外层双引号内又用双引号包 HTML）导致 SyntaxError，浏览器不执行任何 JS，页面表现为只有副界面隐藏 img 请求 `/stream/100` 404、主界面空白。修复：外层改用单引号。改动前端 JS 后建议先 `node --check` 校验（先替换 Jinja `{{ main_cams }}` 占位符再提取 `<script>`）。

## 8. 已知限制（如实告知验收方）

- **蓝牌/通用车牌**：已接入 HyperLPR 作为 LPRNet(绿牌) 的**兜底**——LPRNet 结果不可信或为空时，自动用 HyperLPR 识别整辆车框，支持蓝牌/黄牌/绿牌；`label_to_ids` 已支持 7 位蓝牌标签。DEMO 为 CCTV 远景，LPR 触发仍较少；若需高精度蓝牌可补 CCPD base 重训（`train_lpr_recognition.py` 支持换数据）。
- **异常检测验收项：已达标**。**LSTM 端到端运动时序模型**在 ACCIDENT test（train200/test120）上 **test AUC≈0.82（≥0.80）**，训练 `scripts/anomaly/train_temporal_lstm.py`，推理 `scripts/anomaly/run_lstm_inspection.py`，权重 `runs/anomaly/lstm_temporal.pt`；**验收以该离线巡检为准**（详见 §5）。启发式 score 仍约 0.61-0.68（仅用于网页实时告警，未配合时序模型，不参与验收）。
- **truck 类 AP 偏低(0.576)**：车辆检测已知短板。
- **跨摄检索为"相似度排序"演示**：对 ACCIDENT 非同一场景视频，匹配是特征相似度而非真实同一车；真实跨摄请用 VeRi 评测结果（mAP=0.692, F1=0.614）。

## 9. 下一步建议（可选）

1. 异常检测：离线验收走 LSTM 巡检（test AUC≈0.82），网页实时巡检已接入 LSTM 在线推理（header 可切换启发式/LSTM）；如需更高可继续提升 AUC 或用更多 ACCIDENT 视频。
2. 车牌：蓝牌/通用已用 HyperLPR 兜底接入；如需去掉远景误检/提精度，可补 CCPD base(蓝牌) 重训（`train_lpr_recognition.py` 已支持 7 位）。
3. 违章行为精细化：手工标定实线/停止线（`config/violation.yaml`）提升准确率。
4. 性能与部署：3 路并行约 32-37 fps（优化：检测/信号灯半精度、信号灯每3帧、LPR每30帧、ReID每40帧、JPEG质量78）；如需更高可加帧率控制/模型量化或摄像头输入。

## 10. 团队协作规范

- 每完成一步：勾选 `ROADMAP.md` + 加小结 + 更新本文件进度表。
- 代码小而聚焦：路径读 `config/*.yaml`；入口 `argparse`；风格参考现有脚本。
- 不提交 `datasets/`、`runs/`、`models/`、`*.pt`、`outputs/`、`.ultralytics/`。
- 踩坑追加到第 7 节。