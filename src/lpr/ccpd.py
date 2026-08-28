"""CCPD / CCPD2020 车牌数据集文件名解析工具。

CCPD 文件名（'-' 分隔 7 段）格式:
    <area>-<tilt>-<bbox>-<四顶点>-<字符索引>-<亮度>-<模糊度>.jpg

- bbox:       轴对齐外接框，'x1&y1_x2&y2'（左上、右下），即四顶点的 min/max
- 四顶点:     车牌四角（近矩形，顺序不固定，按坐标重排为 TL/TR/BR/BL）
- 字符索引:   8 个整数（新能源绿牌）:
      第 1 位: 省份索引 0-30（PROVINCES）
      第 2 位: 字母索引 0-23（LETTERS，去掉 I/O 的 24 个字母）
      第 3-8 位: 字母数字索引 0-33（LETTERS + DIGITS）
"""

import os

import cv2
import numpy as np

PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"          # 24 个字母（无 I/O）
DIGITS = "0123456789"
ALPHABET = LETTERS + DIGITS                    # 34 类（尾 6 位用）

BLANK = 0                                       # CTC blank
N_PROV = len(PROVINCES)                         # 31
N_LETTER = len(LETTERS)                         # 24
N_DIGIT = len(DIGITS)                           # 10
N_CLASSES = 1 + N_PROV + N_LETTER + N_DIGIT     # 66

# 识别输入尺寸（高 x 宽）
IMG_H = 48
IMG_W = 160


def parse_ccpd_name(name: str) -> dict:
    """解析 CCPD 文件名（不含扩展名），返回 bbox / 顶点 / 字符索引。"""
    parts = name.split("-")
    if len(parts) != 7:
        raise ValueError(f"不是合法的 CCPD 文件名: {name}")
    bbox = parts[2]
    x1, y1 = map(int, bbox.split("_")[0].split("&"))
    x2, y2 = map(int, bbox.split("_")[1].split("&"))
    vertices = [tuple(map(int, p.split("&"))) for p in parts[3].split("_")]
    char_indices = [int(c) for c in parts[4].split("_")]
    return {"bbox": (x1, y1, x2, y2), "vertices": vertices, "char_indices": char_indices}


def plate_string(char_indices) -> str:
    """把 8 个字符索引解码成车牌字符串（如 '皖AD15777'）。"""
    return (PROVINCES[char_indices[0]]
            + ALPHABET[char_indices[1]]
            + "".join(ALPHABET[c] for c in char_indices[2:]))


def class_index(pos: int, char_idx: int) -> int:
    """把 (位置, 字符索引) 映射为全局类别 id（0=blank，1..31 省份，32..55 字母，56..65 数字）。"""
    if pos == 0:
        return 1 + char_idx
    if char_idx < N_LETTER:
        return 1 + N_PROV + char_idx
    return 1 + N_PROV + N_LETTER + (char_idx - N_LETTER)


def label_for(char_indices) -> list:
    """8 个字符索引 -> CTC 标签序列（全局类别 id 列表）。"""
    return [class_index(pos, c) for pos, c in enumerate(char_indices)]


def decode_class(c: int) -> str:
    """全局类别 id -> 单个字符（blank 返回空串）。"""
    if c == 0:
        return ""
    if c <= N_PROV:
        return PROVINCES[c - 1]
    if c <= N_PROV + N_LETTER:
        return LETTERS[c - 1 - N_PROV]
    return str(c - 1 - N_PROV - N_LETTER)


def decode_sequence(seq) -> str:
    """CTC 贪心解码结果 -> 字符串。"""
    return "".join(decode_class(c) for c in seq)


def label_to_ids(label: str) -> list:
    """车牌字符串 -> CTC 标签序列（全局类别 id 列表）。

    支持蓝牌 7 位（省份+字母+5 位）与新能源绿牌 8 位（省份+字母+6 位）。
    """
    if len(label) not in (7, 8):
        raise ValueError(f"车牌应为 7(蓝牌) 或 8(绿牌) 字符: {label}")
    ids = []
    ids.append(1 + PROVINCES.index(label[0]))
    ids.append(1 + N_PROV + LETTERS.index(label[1]))
    for c in label[2:]:
        if c in LETTERS:
            ids.append(1 + N_PROV + LETTERS.index(c))
        else:
            ids.append(1 + N_PROV + N_LETTER + DIGITS.index(c))
    return ids


def crop_plate(img: np.ndarray, bbox, margin: float = 0.06,
               height: int = IMG_H, width: int = IMG_W) -> np.ndarray:
    """按轴对齐 bbox 裁剪车牌（加少量外扩），转灰度并缩放到 (height, width)。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    mx = int((x2 - x1) * margin)
    my = int((y2 - y1) * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
    return gray
