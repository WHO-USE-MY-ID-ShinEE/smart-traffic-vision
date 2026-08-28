# 车牌识别（LPR，中国新能源绿牌）

端到端流水线：**YOLO 检测车牌位置 → LPRNet 识别字符**（CNN + BiLSTM + CTC）。

## 模型

| 模型 | 输入 | 输出 | 权重 |
|---|---|---|---|
| `runs/lpr/detect/weights/best.pt` | 整车图 640x640 | 车牌框（1 类 plate） | YOLOv8n |
| `runs/lpr/recog/best.pt` | 车牌裁剪图 48x160 灰度 | 8 字符车牌串 | LPRNet（~6M 参数） |

字符类别 66 个（含 CTC blank）：31 省份 + 24 字母（无 I/O）+ 10 数字。

## 数据

CCPD2020 新能源绿牌（文件名自带标注：bbox + 8 个字符索引），本机沿用官方划分
train 5769 / val 1001 / test 5006。派生数据在 `datasets/lpr/`：
- `yolo/`：YOLO 检测标注（labels/ + dataset.yaml，图用符号链接）
- `recognition/crops/`：灰度 48x160 车牌裁剪图 + `labels.csv`

重新划分：`python scripts/data_prep/prepare_lpr_ccpd.py --split`（默认沿用原始划分）。

## 训练

```bash
# 1) 数据准备
python scripts/data_prep/prepare_lpr_ccpd.py

# 2) 车牌检测（YOLOv8n，MPS）
python scripts/train/train_lpr_detection.py --epochs 30 --batch 32 --imgsz 640

# 3) 字符识别（LPRNet，CTC）
python scripts/train/train_lpr_recognition.py --epochs 80 --batch 64
```

## 推理

```bash
# 单图/目录/视频
python scripts/infer/visualize_lpr.py --source <path> --detect runs/lpr/detect/weights/best.pt \
    --rec runs/lpr/recog/best.pt --out outputs/lpr_demo

# CCPD2020 test 集端到端评估（检测召回 + 整牌/字符准确率）
python scripts/infer/visualize_lpr.py --eval-test --detect runs/lpr/detect/weights/best.pt \
    --rec runs/lpr/recog/best.pt
```

代码内复用：`from src.lpr.recognition import LPRRecognizer`（加载权重即用），
`src/lpr/ccpd.py` 提供 CCPD 文件名解析 / 字符映射工具。
