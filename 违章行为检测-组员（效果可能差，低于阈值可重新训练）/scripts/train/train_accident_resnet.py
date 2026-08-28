"""方案 A（torchvision 版）：用 ResNet18(ImageNet 预训练) 微调帧级事故二分类。

相比 ultralytics 从零训练，ImageNet 预训练特征泛化好很多，适合 cctv_accident 这类
外观层面的事故/非事故分类；也可与 src/anomaly 的运动启发式融合做 ACCIDENT 时序定位。

用法（cmd，项目根目录）：
  conda activate ks
  python scripts/train/train_accident_resnet.py --data D:/data/accident/cctv_accident/data --epochs 12 --name resnet_accident
训练产物：runs/accident_cls/<name>/best.pt（state_dict）+ last.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(num_classes: int, pretrained: str | None) -> nn.Module:
    model = models.resnet18(weights=None)
    if pretrained and Path(pretrained).exists():
        state = torch.load(pretrained, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"加载预训练 {pretrained}（missing={len(missing)} unexpected={len(unexpected)}）")
    elif pretrained:
        print("本地预训练不存在，尝试从 torchvision 自动下载 ...")
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/data/accident/cctv_accident/data")
    ap.add_argument("--pretrained", default="models/resnet18.pth")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default="resnet_accident")
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    data = Path(args.data)
    for sub in ("train", "val"):
        if not (data / sub).exists():
            print(f"[错误] 缺少 {data / sub}")
            return
    classes = sorted(p.name for p in (data / "train").iterdir() if p.is_dir())
    print(f"数据: {data}  类别: {classes}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}")

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(args.imgsz, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.imgsz),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds_train = datasets.ImageFolder(str(data / "train"), transform=tf_train)
    ds_val = datasets.ImageFolder(str(data / "val"), transform=tf_val)
    dl_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model(len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    save_dir = Path("runs/accident_cls") / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, running = 0, 0, 0.0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            total += y.size(0)
            correct += (model(x).argmax(1) == y).sum().item()
        scheduler.step()

        model.eval()
        v_total, v_correct = 0, 0
        with torch.no_grad():
            for x, y in dl_val:
                x, y = x.to(device), y.to(device)
                v_correct += (model(x).argmax(1) == y).sum().item()
                v_total += y.size(0)
        acc = v_correct / max(1, v_total)
        print(f"epoch {epoch:02d}/{args.epochs}  loss={running/total:.4f}  train_acc={correct/total:.4f}  val_acc={acc:.4f}")

        torch.save(model.state_dict(), save_dir / "last.pt")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_dir / "best.pt")
            print(f"  -> 新 best，val_acc={acc:.4f}")

    print(f"\n训练完成：best val_acc={best_acc:.4f}")
    print(f"权重: {save_dir / 'best.pt'}")
    print("评估 ACCIDENT 时序定位（融合运动启发式）：")
    print(f"  python scripts/anomaly/eval_accident_real_auc.py --split test --resnet {save_dir / 'best.pt'} --fuse --limit-videos 100 --stride 2 --smooth 30")


if __name__ == "__main__":
    main()
