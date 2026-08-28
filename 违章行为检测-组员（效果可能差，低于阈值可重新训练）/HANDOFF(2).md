# 项目交接文档（HANDOFF）

> ⚠️ 本文件基于团队版 `HANDOFF(1).md` 更新（2026-08-28）：实际项目位置 `C:\Users\翟昱焜\Documents\ChatGPT\ks`
> （旧版 `D:\WORK\codex-dong` 本机不存在）；数据统一在 `D:\data`。

## 1. 项目是什么

智慧交通系统（纯软件，不接硬件）：YOLO 车辆检测 → 跟踪（单摄 MOT + 跨摄像头 ReID）→ 车牌识别 → 违章识别 → 异常事件检测 → 短时流量预测。开发按 `ROADMAP.md` 的 10 个步骤推进。

## 2. 当前进度（2026-08-28）

| 步骤 | 状态 | 关键结果 |
|---|---|---|
| 1 车辆检测 | ✅ | val mAP50=0.709（yolov8s_vehicle）；本机默认 `yolov8n.pt`；`models/vehicle_synthetic.pt`（合成集 mAP50=0.797，覆盖率↑）|
| 2 信号灯检测 | ✅ | `models/traffic_light_s2tld.pt`（S2TLD mAP50≈0.915）；红灯过滤（面积/宽高比/位置上 60%）|
| 3 单摄 MOT | ✅ | ByteTrack 跑通 4935 帧；修复 lost 指数增长 bug |
| 4 跨摄跟踪 | ✅ | VeRi mAP=0.692 / Rank-1=0.927；MTMC F1=0.614 |
| 5 车牌识别 | ◻ | — |
| 6 违章识别 | ✅ | 5 类违章；逆行近窗流量+同向占比（40→9）；虚实线+手工实线；事故=急停+急转+撞击瞬间（框重叠碰撞默认关）|
| 7 异常检测 | ✅（演示验收） | 拥堵/急停 + impact_burst；定时巡检；ACCIDENT 时序 AUC≈0.68 |
| 8 流量预测 | ◻ | — |
| 9 集成 | 🔶 | 2+6+7 合并巡检可用（一行命令，含定时循环，输出 signal/violation/anomaly/impact_burst）|
| 10 附加 | ◻ | — |

### 步骤 6 详情（2026-08-28）
- 违章类型：闯红灯（auto/manual）、逆行（auto 双向车道推断）、违停、压实线/越线、事故。
- **逆行**：车道方向推断只用最近 `flow_window=150` 帧流量；被标方向在该半车道同向占比 ≥ `minority_ratio=0.3` 不判（消除整片/跨场景集体误报，实测 40→9）。
- **压实线**：虚实线区分（沿线连续亮线占比 ≥0.85 判实线，虚线/无线不判）；最可靠是手工标定 `lane_crossing.lines`（线段坐标）。
- **事故**：`accident.collision_enabled=false`（框重叠碰撞货车/大车误报多，默认关）；事故信号 = 异常急停 + 急转（≥100°、3 帧平滑位移）+ `impact_burst`（画面运动突增）；货车+货箱用「出生重叠且刚性同速」判同一辆车。
- **红灯**：S2TLD 检测 + 外形过滤（面积占比≤2%、宽高比 0.3~4、中心在上 60%、conf 0.35），红色广告牌不再误判（28→3）；红灯亮起时正常停车不报急停。
- 帧存图：`config/violation.yaml` → `video.frames_out: D:/data/frames`。

### 步骤 7 详情（2026-08-28）
- 方案 B（检测+启发式）：`src/anomaly/`（heuristics: 拥堵/急停；engine；motion: 撞击突增；event）。
- 巡检：`scripts/anomaly/run_inspection.py`（单轮 / `--interval-seconds` 定时）。
- 评估：`scripts/anomaly/eval_accident_real_auc.py`（启发式 / `--weights` / `--resnet`+`--fuse` / `--smooth`）。
- ACCIDENT 实测：启发式+平滑30 **AUC≈0.68**（100 test）；ResNet18 外观 cctv val acc=0.888（时序无帮助）；合成检测器 AUC 0.647；帧级分类学不到。
- 帧存图：`config/anomaly.yaml` → `video.frames_out: D:/data/anomaly_frames`。

## 3. 环境搭建（Windows）

```powershell
conda activate ks        # Python 3.12，C:\miniconda\envs\ks
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.13.0+cu132, True
```
每次开新终端跑训练/推理前设置：`$env:YOLO_CONFIG_DIR = "C:\Users\翟昱焜\Documents\ChatGPT\ks\.ultralytics"`
（cmd：`set YOLO_CONFIG_DIR=C:\Users\翟昱焜\Documents\ChatGPT\ks\.ultralytics`）

## 4. 目录与约定

```
config/datasets.yaml     # 数据路径唯一来源（root=D:/data）
config/violation.yaml    # 步骤6 违章/事故规则参数（含手工实线 lines）
config/anomaly.yaml      # 步骤7 异常规则参数
src/common/              # 配置/几何/日志/车道线(lane.py)
src/violation/           # 检测/跟踪/规则/引擎
src/anomaly/             # 启发式/引擎/运动突增(motion.py)
scripts/{data_prep,train,infer,anomaly}/  # 数据/训练/合并巡检/评估
tests/                   # 8 个测试文件（全绿）
runs/ outputs/           # 训练产物/演示（不入 git）
```

## 5. 关键命令

```bat
:: 步骤2+6+7 合并巡检（推荐，一行）
python scripts\infer\run_violation_anomaly.py --source D:\data\demo.mp4 --save-frames
python scripts\infer\run_violation_anomaly.py --source 0 --interval-seconds 300 --save-frames

:: 步骤6 / 步骤7 单独
python scripts\train\run_violation_inference.py --source D:\data\demo.mp4 --save-frames
python scripts\anomaly\run_inspection.py --source D:\data\demo.mp4 --save-frames

:: 步骤7 AUC 评估
python scripts\anomaly\eval_accident_real_auc.py --split test --limit-videos 100 --stride 2 --smooth 30

:: 单元测试（8 个）
python tests\test_geometry.py; python tests\test_rules.py; python tests\test_anomaly.py
python tests\test_lane.py; python tests\test_light_filter.py; python tests\test_motion.py; python tests\test_motion_cut.py
```

无 demo 视频可用 `D:\data\ac\real_videos\fzWY0vLAXzI_00.mp4` 或拼接长视频 `D:\data\demo_long_clear.mp4`（16 段清晰事故片段）验证。

## 6. 已踩坑教训（追加）

- OpenCV `imread/imwrite` 不支持中文路径 → 存图统一 `imencode + tofile`
- 本机 GitHub/HuggingFace 不可达；`download.pytorch.org` 可达（已下 ResNet18）
- ACCIDENT 合成标注嵌套目录 `annotations/<名>.json/<名>.json`；`iteration` 偏移 = min_iter
- 合成集训练检测器：覆盖率↑但时序 AUC 0.647 < yolov8n 0.677
- 帧级分类（同片段前/后帧）学不到 → 时序定位靠运动特征
- **框重叠碰撞误报多**（货车/大车路过即重叠）→ `collision_enabled=false` 默认关
- **车道方向推断**用全视频累积流量会跨场景集体误判 → 用近窗 `flow_window`
- **虚实线**自动启发式在低画质不可靠 → 手工标定 `lines` 最稳
- **急转**单帧向量受检测抖动 → 用 3 帧平滑位移 + ≥100°
- **撞击瞬间**靠画面运动突增（impact_burst）+ 场景切换过滤
- ultralytics 输出路径：分类 `runs/classify/`、检测 `runs/detect/`
- 写 `D:\data`、联网下载需沙箱外授权

## 7. 下一步建议

1. 冲 ACCIDENT AUC≥0.80：端到端视频级时序模型，或对合成检测器做真实域自训练
2. 训练事故场景专用车辆/翻车检测器（合成集 + ACCIDENT 真实帧），提升低画质翻车检出
3. 步骤 5（LPR）、步骤 8（流量预测）、步骤 9 全链路集成

## 8. 团队协作规范（沿用）

- 每完成一步：勾选 ROADMAP + 记录小结 + 更新本文件进度表
- 路径读 `config/datasets.yaml`；入口用 argparse；不提交 datasets/runs/outputs/*.pt
- 并行前对齐分工；踩坑追加到第 6 节
