"""车牌字符识别训练（LPRNet: CNN + BiLSTM + CTC，1 类 66 字符）。

用法:
    python scripts/train/train_lpr_recognition.py [--epochs 80] [--batch 64] [--lr 3e-4]
产物: runs/lpr/recog/best.pt（按验证集整牌准确率保存）；训练后自动在 test 集评估。
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# 必须在 import torch 之前设置，否则 MPS 上 CTC 回退不生效
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, str(ROOT))

import yaml
from src.lpr.ccpd import IMG_H, IMG_W, N_CLASSES, decode_sequence, label_to_ids
from src.lpr.model import LPRNet, greedy_decode


def load_labels(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


class PlateCropDataset(Dataset):
    def __init__(self, rows, crops_root, split, augment=False):
        self.items = [(crops_root / r["image"], r["label"]) for r in rows if r["split"] == split]
        self.augment = augment
        # 预加载全部裁剪图到内存（约 90MB）：macOS 下多进程 fork 后 cv2 解码会失败，
        # 因此在主进程一次性读入，训练时不再触碰磁盘。
        self.images = []
        for path, _ in self.items:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.zeros((IMG_H, IMG_W), np.uint8)
            self.images.append(img)

    def __len__(self):
        return len(self.items)

    def _augment(self, img):
        h, w = img.shape
        ang = np.random.uniform(-3, 3)
        scale = np.random.uniform(0.92, 1.08)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
        M[0, 2] += np.random.uniform(-2, 2)
        M[1, 2] += np.random.uniform(-1, 1)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        alpha = np.random.uniform(0.8, 1.2)
        beta = np.random.uniform(-20, 20)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        if np.random.rand() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        return img

    def __getitem__(self, i):
        label = self.items[i][1]
        img = self.images[i]
        if self.augment:
            img = self._augment(img)
        x = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)  # (1,48,160)
        target = torch.tensor(label_to_ids(label), dtype=torch.long)
        return x, target


def collate(batch):
    imgs, targets = zip(*batch)
    imgs = torch.stack(imgs)
    target_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets = torch.cat(targets)
    return imgs, targets, target_lens


@torch.no_grad()
def evaluate(model, loader, device):
    """返回 (n_plate, n_plate_ok, n_char, n_char_ok)。"""
    model.eval()
    n_plate = n_plate_ok = n_char = n_char_ok = 0
    for imgs, targets, target_lens in loader:
        logits = model(imgs.to(device))
        seqs = greedy_decode(logits)
        idx = 0
        for seq, tl in zip(seqs, target_lens):
            gt = decode_sequence(targets[idx: idx + tl].tolist())
            idx += tl
            pred = decode_sequence(seq)
            n_plate += 1
            if gt == pred:
                n_plate_ok += 1
            n = max(len(gt), len(pred))
            n_char += n
            n_char_ok += sum(a == b for a, b in zip(gt, pred))
    return n_plate, n_plate_ok, n_char, n_char_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--project", default="runs/lpr")
    ap.add_argument("--name", default="recog")
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    with open(ROOT / "config" / "datasets.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["lpr"]
    crops_root = ROOT / cfg["recognition"]["crops"]
    rows = load_labels(ROOT / cfg["recognition"]["labels_csv"])
    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = sum(1 for r in rows if r["split"] == "val")
    n_test = sum(1 for r in rows if r["split"] == "test")
    print(f"[lpr-rec] train {n_train} / val {n_val} / test {n_test}")

    train_loader = DataLoader(PlateCropDataset(rows, crops_root, "train", augment=True),
                              batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(PlateCropDataset(rows, crops_root, "val", augment=False),
                            batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(PlateCropDataset(rows, crops_root, "test", augment=False),
                             batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)

    device = torch.device(args.device if torch.backends.mps.is_available() else "cpu")
    model = LPRNet(num_classes=N_CLASSES).to(device)
    print(f"[lpr-rec] device={device} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=6)

    out_dir = ROOT / args.project / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    bad_epochs = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batch = 0
        for imgs, targets, target_lens in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            target_lens = target_lens.to(device)
            logits = model(imgs)                                        # (B, T, C)
            logp = torch.log_softmax(logits.permute(1, 0, 2), dim=-1)   # (T, B, C)
            input_lens = torch.full((logits.size(0),), logits.size(1), dtype=torch.long, device=device)
            loss = ctc(logp, targets, input_lens, target_lens)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1

        n_plate, n_plate_ok, n_char, n_char_ok = evaluate(model, val_loader, device)
        plate_acc = n_plate_ok / max(n_plate, 1)
        char_acc = n_char_ok / max(n_char, 1)
        scheduler.step(plate_acc)

        if plate_acc > best_acc:
            best_acc = plate_acc
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "plate_acc": plate_acc},
                       out_dir / "best.pt")
        else:
            bad_epochs += 1

        print(f"[lpr-rec] epoch {epoch:3d}/{args.epochs} loss {total_loss / max(n_batch, 1):.4f} "
              f"val plate_acc {plate_acc:.4f} char_acc {char_acc:.4f} best {best_acc:.4f} "
              f"({time.time() - t0:.0f}s)")
        if bad_epochs >= args.patience:
            print(f"[lpr-rec] 早停: {args.patience} 轮无提升")
            break

    print(f"\n[lpr-rec] 加载 best.pt 在 test 集评估...")
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device)["state_dict"])
    n_plate, n_plate_ok, n_char, n_char_ok = evaluate(model, test_loader, device)
    print(f"[lpr-rec] test 整牌准确率 {n_plate_ok / n_plate:.4f} ({n_plate_ok}/{n_plate})")
    print(f"[lpr-rec] test 字符准确率 {n_char_ok / n_char:.4f} ({n_char_ok}/{n_char})")
    print(f"[lpr-rec] 权重: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
