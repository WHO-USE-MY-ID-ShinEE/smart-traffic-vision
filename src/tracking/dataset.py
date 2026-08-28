from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T

from src.common.config import get_veri_config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class VeRiRecord:
    image_name: str
    image_path: Path
    vehicle_id: str
    camera_id: str
    color_id: int
    type_id: int


def read_name_list(path: Path) -> List[str]:
    names = Path(path).read_text(encoding="utf-8").splitlines()
    return [name.strip() for name in names if name.strip()]


def parse_label_xml(xml_path: Path, image_dir: Path) -> Dict[str, VeRiRecord]:
    """Parse VeRi label XML (gb2312) into a name -> record map."""
    text = Path(xml_path).read_text(encoding="gb18030")
    root = ET.fromstring(text)
    records: Dict[str, VeRiRecord] = {}
    for item in root.iter("Item"):
        name = item.attrib["imageName"]
        records[name] = VeRiRecord(
            image_name=name,
            image_path=image_dir / name,
            vehicle_id=item.attrib["vehicleID"],
            camera_id=item.attrib["cameraID"],
            color_id=int(item.attrib["colorID"]),
            type_id=int(item.attrib["typeID"]),
        )
    return records


def load_veri_metadata(veri_cfg: Optional[dict] = None) -> dict:
    cfg = veri_cfg or get_veri_config()
    return {
        "cfg": cfg,
        "train": parse_label_xml(cfg["train_label"], cfg["image_train"]),
        "test": parse_label_xml(cfg["test_label"], cfg["image_test"]),
    }


class RandomErasing:
    """Random rectangle erasing, commonly used for ReID augmentation."""

    def __init__(
        self,
        probability: float = 0.5,
        sl: float = 0.02,
        sh: float = 0.4,
        r1: float = 0.3,
        mean: Sequence[float] = (0.4914, 0.4822, 0.4465),
    ) -> None:
        self.probability = probability
        self.sl = sl
        self.sh = sh
        self.r1 = r1
        self.mean = mean

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.probability:
            return img

        _, height, width = img.shape
        area = height * width
        for _ in range(100):
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, 1.0 / self.r1)
            erase_h = int(round((target_area * aspect_ratio) ** 0.5))
            erase_w = int(round((target_area / aspect_ratio) ** 0.5))
            if erase_h < height and erase_w < width:
                y = random.randint(0, height - erase_h)
                x = random.randint(0, width - erase_w)
                mean = torch.tensor(self.mean, dtype=img.dtype).view(-1, 1, 1)
                img[:, y : y + erase_h, x : x + erase_w] = mean
                break
        return img


def build_train_transform(size: Tuple[int, int] = (256, 128)) -> T.Compose:
    return T.Compose(
        [
            T.Resize(size),
            T.RandomHorizontalFlip(0.5),
            T.Pad(10),
            T.RandomCrop(size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            RandomErasing(probability=0.5),
        ]
    )


def build_test_transform(size: Tuple[int, int] = (256, 128)) -> T.Compose:
    return T.Compose(
        [
            T.Resize(size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class VeRiReIDDataset(Dataset):
    def __init__(
        self,
        records: Sequence[VeRiRecord],
        transform: Optional[T.Compose] = None,
        label_map: Optional[Dict[str, int]] = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.label_map = label_map or self._build_label_map(self.records)

    @staticmethod
    def _build_label_map(records: Sequence[VeRiRecord]) -> Dict[str, int]:
        ids = sorted({record.vehicle_id for record in records})
        return {vehicle_id: idx for idx, vehicle_id in enumerate(ids)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        record = self.records[idx]
        image = Image.open(record.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.label_map[record.vehicle_id], record.camera_id


class RandomIdentitySampler(Sampler[int]):
    """Sample P identities with K instances each so a batch is P x K."""

    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int,
        num_instances: int,
        seed: int = 42,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        self.num_instances = num_instances
        self.num_pids = max(1, batch_size // num_instances)
        self.seed = seed
        self.epoch = 0
        self.pid_indices: Dict[int, List[int]] = {}
        for idx, pid in enumerate(self.labels):
            self.pid_indices.setdefault(int(pid), []).append(idx)
        self.pids = sorted(self.pid_indices)

    def __iter__(self):
        self.epoch += 1
        rng = random.Random(self.seed + self.epoch)
        pid_groups = []
        for pid in self.pids:
            indices = self.pid_indices[pid]
            if len(indices) < self.num_instances:
                repeats = self.num_instances // len(indices) + 1
                indices = indices * repeats
            rng.shuffle(indices)
            for start in range(0, len(indices) - self.num_instances + 1, self.num_instances):
                pid_groups.append(indices[start : start + self.num_instances])
        rng.shuffle(pid_groups)
        for group in pid_groups:
            yield from group

    def __len__(self) -> int:
        total = 0
        for pid in self.pids:
            indices = self.pid_indices[pid]
            if len(indices) < self.num_instances:
                repeats = self.num_instances // len(indices) + 1
                indices = indices * repeats
            total += len(indices) - (len(indices) % self.num_instances)
        return total


def create_reid_loaders(
    veri_cfg: dict,
    reid_cfg: dict,
    batch_size: Optional[int] = None,
    num_instances: Optional[int] = None,
    val_ratio: Optional[float] = None,
    seed: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, int, Dict[str, int]]:
    batch_size = batch_size or reid_cfg["batch_size"]
    num_instances = num_instances or reid_cfg["num_instances"]
    val_ratio = reid_cfg["val_ratio"] if val_ratio is None else val_ratio
    seed = reid_cfg["seed"] if seed is None else seed
    num_workers = reid_cfg.get("num_workers", 0) if num_workers is None else num_workers
    pin_memory = torch.cuda.is_available()

    metadata = load_veri_metadata(veri_cfg)
    records = sorted(metadata["train"].values(), key=lambda r: r.image_name)
    all_ids = sorted({r.vehicle_id for r in records})
    val_count = max(1, int(len(all_ids) * val_ratio))
    val_ids = set(random.Random(seed).sample(all_ids, val_count))

    train_records = [r for r in records if r.vehicle_id not in val_ids]
    val_records = [r for r in records if r.vehicle_id in val_ids]
    label_map = {vid: idx for idx, vid in enumerate(all_ids)}

    train_dataset = VeRiReIDDataset(
        train_records, transform=build_train_transform(), label_map=label_map
    )
    val_dataset = VeRiReIDDataset(
        val_records, transform=build_test_transform(), label_map=label_map
    )

    sampler = RandomIdentitySampler(
        [label_map[r.vehicle_id] for r in train_records],
        batch_size,
        num_instances,
        seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, len(label_map), label_map


def create_query_gallery_datasets(
    veri_cfg: dict,
    transform: Optional[T.Compose] = None,
) -> Tuple[VeRiReIDDataset, VeRiReIDDataset]:
    transform = transform or build_test_transform()
    metadata = load_veri_metadata(veri_cfg)
    test_records = metadata["test"]
    name_test = read_name_list(veri_cfg["name_test"])
    name_query = read_name_list(veri_cfg["name_query"])
    gallery_records = [test_records[name] for name in name_test if name in test_records]
    query_records = [test_records[name] for name in name_query if name in test_records]
    return (
        VeRiReIDDataset(query_records, transform=transform),
        VeRiReIDDataset(gallery_records, transform=transform),
    )
