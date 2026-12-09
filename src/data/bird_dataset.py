"""
Кастомный PyTorch Dataset и DataLoader для классификации птиц.
Аугментации: RandomResizedCrop, HorizontalFlip, ColorJitter, GridDropout (Cutout).
Запрещено: VerticalFlip, сильные Rotate (птицы не летают вверх ногами).

Совместимо с Albumentations 2.x и PyTorch 2.11.0+cu128.
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image


# ============================================================================
# 1. Трансформации (Albumentations 2.x)
# ============================================================================

def get_train_transforms() -> A.Compose:
    """Аугментации для обучающей выборки."""
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), ratio=(0.75, 1.33), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
        A.GridDropout(ratio=0.3, unit_size_range=(10, 30), fill=0, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms() -> A.Compose:
    """Трансформации для валидации и теста — только resize + normalize."""
    return A.Compose([
        A.Resize(256, 256),
        A.CenterCrop(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


# ============================================================================
# 2. Dataset
# ============================================================================

class BirdDataset(Dataset):
    """PyTorch Dataset для классификации птиц."""

    def __init__(self, parquet_path: str, transforms: A.Compose, has_labels: bool = True):
        self.parquet_path = Path(parquet_path)
        self.transforms = transforms
        self.has_labels = has_labels
        self.df = pd.read_parquet(self.parquet_path).reset_index(drop=True)
        print(f"📂 Загружен {self.parquet_path.name}: {len(self.df)} изображений")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image_path = row['image_path']

        try:
            image = Image.open(image_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            print(f"⚠️ Ошибка чтения {image_path}: {e}")
            image = np.zeros((224, 224, 3), dtype=np.uint8)

        image_tensor = self.transforms(image=image)['image']
        result = {'image': image_tensor, 'path': image_path}

        if self.has_labels and 'label' in row:
            result['label'] = int(row['label'])
        else:
            result['label'] = -1

        return result


# ============================================================================
# 3. Создание DataLoader'ов
# ============================================================================

def _worker_init_fn(worker_id: int):
    """Сиды для каждого воркера: без этого аугментации невоспроизводимы."""
    base_seed = torch.initial_seed() % 2**32
    np.random.seed((base_seed + worker_id) % 2**32)
    random.seed((base_seed + worker_id) % 2**32)


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 8,
    seed: int = 67,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Создаёт train/val/test DataLoader'ы."""
    data_path = Path(data_dir)

    train_dataset = BirdDataset(
        parquet_path=str(data_path / "labeled.parquet"),
        transforms=get_train_transforms(),
        has_labels=True,
    )

    val_dataset = BirdDataset(
        parquet_path=str(data_path / "val.parquet"),
        transforms=get_val_transforms(),
        has_labels=True,
    )

    test_dataset = BirdDataset(
        parquet_path=str(data_path / "test.parquet"),
        transforms=get_val_transforms(),
        has_labels=True,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    shared = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init_fn,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **shared,
    )

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **shared)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, **shared)

    print(f"\n⚙️ DataLoader параметры:")
    print(f"  batch_size={batch_size}, num_workers={num_workers}, seed={seed}")
    print(f"  pin_memory=True, persistent_workers={num_workers > 0}")

    return train_loader, val_loader, test_loader


# ============================================================================
# 4. Утилиты
# ============================================================================

def load_metadata(data_dir: str) -> dict:
    with open(Path(data_dir) / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


def get_num_classes(data_dir: str) -> int:
    return load_metadata(data_dir)['num_classes']