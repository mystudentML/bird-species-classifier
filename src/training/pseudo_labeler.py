"""
Модуль для полу-супервизорного обучения (Pseudo-labeling).
Использует модель после Fine-tuning для генерации псевдометок на неразмеченных данных,
фильтрует их по порогу уверенности и дообучает модель на расширенном наборе.
"""

import os
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from torch.amp import autocast

from src.data.bird_dataset import BirdDataset, get_val_transforms


class PseudoLabeler:
    def __init__(
        self,
        model: nn.Module,
        unlabeled_loader: DataLoader,
        num_classes: int,
        device: torch.device,
        confidence_threshold: float = 0.90,
        imbalance_threshold: float = 0.40,
        high_confidence_threshold: float = 0.95,
    ):
        self.model = model.to(device)
        self.unlabeled_loader = unlabeled_loader
        self.num_classes = num_classes
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.imbalance_threshold = imbalance_threshold
        self.high_confidence_threshold = high_confidence_threshold

        print(f"🎯 Pseudo-labeling параметры:")
        print(f"  Базовый порог уверенности: {confidence_threshold}")
        print(f"  Порог дисбаланса: {imbalance_threshold*100:.0f}%")
        print(f"  Повышенный порог для доминирующих классов: {high_confidence_threshold}")

    def generate_pseudo_labels(self) -> pd.DataFrame:
        self.model.eval()
        all_paths = []
        all_preds = []
        all_confidences = []

        print(f"\n🔍 Инференс на {len(self.unlabeled_loader.dataset)} неразмеченных изображениях...")
        start_time = time.time()

        with torch.no_grad():
            for batch in self.unlabeled_loader:
                images = batch['image'].to(self.device, non_blocking=True)
                paths = batch['path']

                with autocast('cuda'):
                    outputs = self.model(images)
                    probs = F.softmax(outputs, dim=1)

                confidences, preds = torch.max(probs, dim=1)
                all_paths.extend(paths)
                all_preds.extend(preds.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())

        elapsed = time.time() - start_time
        print(f"✅ Инференс завершён за {elapsed:.1f} секунд")

        df_pseudo = pd.DataFrame({
            'image_path': all_paths,
            'label': all_preds,
            'confidence': all_confidences,
        })

        print(f"📊 Всего предсказаний: {len(df_pseudo)}")
        print(f"📊 Распределение уверенности:")
        print(f"  Мин: {df_pseudo['confidence'].min():.4f}")
        print(f"  Макс: {df_pseudo['confidence'].max():.4f}")
        print(f"  Медиана: {df_pseudo['confidence'].median():.4f}")

        return df_pseudo

    def filter_pseudo_labels(self, df_pseudo: pd.DataFrame) -> pd.DataFrame:
        print(f"\n🔬 Фильтрация псевдометок...")

        df_filtered = df_pseudo[df_pseudo['confidence'] >= self.confidence_threshold].copy()
        print(f"  После базовой фильтрации (≥{self.confidence_threshold}): {len(df_filtered)} изображений")

        class_counts = df_filtered['label'].value_counts(normalize=True)
        dominant_classes = class_counts[class_counts > self.imbalance_threshold].index.tolist()

        if len(dominant_classes) > 0:
            print(f"  ⚠️ Обнаружены доминирующие классы (>40%): {len(dominant_classes)} классов")
            print(f"  📈 Повышаем порог до {self.high_confidence_threshold} для этих классов")

            mask_dominant = df_filtered['label'].isin(dominant_classes)
            mask_strict = df_filtered['confidence'] >= self.high_confidence_threshold
            df_filtered = df_filtered[~mask_dominant | mask_strict]

            print(f"  После контроля дисбаланса: {len(df_filtered)} изображений")
        else:
            print(f"  ✅ Доминирующих классов не обнаружено")

        print(f"\n📊 Статистика псевдометок:")
        print(f"  Уникальных классов: {df_filtered['label'].nunique()} из {self.num_classes}")
        print(f"  Среднее изображений на класс: {len(df_filtered) / df_filtered['label'].nunique():.1f}")

        top5 = df_filtered['label'].value_counts().head(5)
        print(f"\n  Топ-5 классов в псевдометках:")
        for label, count in top5.items():
            print(f"    Класс {label}: {count} изображений")

        return df_filtered

    def save_pseudo_labeled_data(self, df_filtered: pd.DataFrame, output_path: str):
        df_filtered[['image_path', 'label']].to_parquet(output_path)
        print(f"\n💾 Псевдометки сохранены: {output_path}")
        print(f"  Размер файла: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")


def create_unlabeled_dataloader(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 8,
) -> DataLoader:
    unlabeled_dataset = BirdDataset(
        parquet_path=str(Path(data_dir) / "unlabeled.parquet"),
        transforms=get_val_transforms(),
        has_labels=False,
    )

    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    return unlabeled_loader