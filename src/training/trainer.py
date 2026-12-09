"""
Основной тренировочный цикл для классификации птиц.
Поддерживает три этапа: Linear Probing, Fine-tuning, Pseudo-labeling.

Особенности:
- Mixed Precision (FP16) для ускорения
- CosineAnnealingLR для плавного снижения learning rate
- Early Stopping по Macro F1-Score
- Заморозка running-статистик BatchNorm во время обучения
- Сохранение лучшего чекпоинта как {stage}_best.pt и по эпохам
- Воспроизводимость через фиксированные сиды
"""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.metrics.topk_f1 import compute_all_metrics


def set_seed(seed: int = 67):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def freeze_bn_stats(model: nn.Module):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        device: torch.device,
        checkpoint_dir: str,
        stage: str = 'linear_probing',
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        num_epochs: int = 15,
        patience: int = 5,
        seed: int = 67,
        freeze_bn: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.device = device
        self.stage = stage
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.lr = lr
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.patience = patience
        self.seed = seed
        self.freeze_bn = freeze_bn

        set_seed(seed)

        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=lr * 0.01
        )

        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler('cuda')

        self.best_f1 = 0.0
        self.best_epoch = 0
        self.patience_counter = 0

        self.history = {
            'train_loss': [], 'val_loss': [],
            'top1': [], 'top3': [], 'top5': [], 'macro_f1': [],
        }

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        if self.freeze_bn:
            freeze_bn_stats(self.model)

        total_loss = 0.0
        all_outputs = []
        all_targets = []

        for batch in self.train_loader:
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['label'].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            with autocast('cuda'):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * images.size(0)
            all_outputs.append(outputs.detach().cpu())
            all_targets.append(labels.detach().cpu())

        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        metrics = compute_all_metrics(all_outputs, all_targets, self.num_classes)

        return {
            'loss': total_loss / len(self.train_loader.dataset),
            'top1': metrics['top1'], 'top3': metrics['top3'],
            'top5': metrics['top5'], 'macro_f1': metrics['macro_f1'],
        }

    def validate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_outputs = []
        all_targets = []

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device, non_blocking=True)
                labels = batch['label'].to(self.device, non_blocking=True)

                with autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                total_loss += loss.item() * images.size(0)
                all_outputs.append(outputs.cpu())
                all_targets.append(labels.cpu())

        all_outputs = torch.cat(all_outputs)
        all_targets = torch.cat(all_targets)
        metrics = compute_all_metrics(all_outputs, all_targets, self.num_classes)

        return {
            'loss': total_loss / len(self.val_loader.dataset),
            'top1': metrics['top1'], 'top3': metrics['top3'],
            'top5': metrics['top5'], 'macro_f1': metrics['macro_f1'],
        }

    def save_checkpoint(self, epoch: int, val_metrics: Dict[str, float]):
        payload = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_metrics': val_metrics,
            'stage': self.stage,
            'seed': self.seed,
        }
        epoch_path = self.checkpoint_dir / f"{self.stage}_epoch{epoch}.pt"
        best_path = self.checkpoint_dir / f"{self.stage}_best.pt"
        torch.save(payload, epoch_path)
        torch.save(payload, best_path)
        print(f"  💾 Сохранён чекпоинт: {epoch_path.name} (+ {best_path.name})")

    def fit(self) -> Dict[str, list]:
        print(f"\n{'=' * 60}")
        print(f"🚀 Начало обучения: {self.stage}")
        print(f"{'=' * 60}")
        print(f"📊 Параметры: lr={self.lr}, weight_decay={self.weight_decay}, epochs={self.num_epochs}")
        print(f"🔒 BatchNorm статистики: {'заморожены' if self.freeze_bn else 'обновляются'}")
        print(f"🎲 Seed: {self.seed}")
        print(f"⏱️  Early Stopping patience: {self.patience} эпох по Macro F1")

        start_time = time.time()

        for epoch in range(1, self.num_epochs + 1):
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            self.scheduler.step()

            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['top1'].append(val_metrics['top1'])
            self.history['top3'].append(val_metrics['top3'])
            self.history['top5'].append(val_metrics['top5'])
            self.history['macro_f1'].append(val_metrics['macro_f1'])

            print(f"\n📈 Эпоха {epoch}/{self.num_epochs} ({time.time() - start_time:.1f}s):")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val Top-1:  {val_metrics['top1']:.2f}% | Top-3: {val_metrics['top3']:.2f}% | Top-5: {val_metrics['top5']:.2f}%")
            print(f"  Val Macro F1: {val_metrics['macro_f1']:.4f}")
            print(f"  LR: {self.scheduler.get_last_lr()[0]:.2e}")

            if val_metrics['macro_f1'] > self.best_f1:
                self.best_f1 = val_metrics['macro_f1']
                self.best_epoch = epoch
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_metrics)
                print(f"  ✨ Новый лучший Macro F1: {self.best_f1:.4f}")
            else:
                self.patience_counter += 1
                print(f"  ⏳ Patience: {self.patience_counter}/{self.patience}")

                if self.patience_counter >= self.patience:
                    print(f"\n🛑 Early Stopping на эпохе {epoch}. Лучший Macro F1: {self.best_f1:.4f}")
                    break

        total_time = time.time() - start_time
        print(f"\n✅ Обучение завершено за {total_time:.1f} секунд")
        print(f"🏆 Лучший Macro F1: {self.best_f1:.4f} (эпоха {self.best_epoch})")
        print(f"📦 Лучший чекпоинт: {self.stage}_best.pt")

        return self.history

    def plot_history(self, save_path: Optional[str] = None):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].plot(self.history['train_loss'], label='Train', marker='o')
        axes[0, 0].plot(self.history['val_loss'], label='Val', marker='s')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        axes[0, 1].plot(self.history['top1'], label='Top-1', marker='o', color='green')
        axes[0, 1].set_title('Top-1 Accuracy (%)')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].grid(True)

        axes[1, 0].plot(self.history['top3'], label='Top-3', marker='o', color='blue')
        axes[1, 0].plot(self.history['top5'], label='Top-5', marker='s', color='orange')
        axes[1, 0].set_title('Top-3 и Top-5 Accuracy (%)')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        axes[1, 1].plot(self.history['macro_f1'], label='Macro F1', marker='o', color='red')
        axes[1, 1].axhline(y=self.best_f1, color='red', linestyle='--', alpha=0.5,
                           label=f'Best {self.best_f1:.4f}')
        axes[1, 1].set_title('Macro F1-Score')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.suptitle(f'История обучения: {self.stage}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 График сохранён: {save_path}")

        plt.show()

    def save_history(self, save_path: str):
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4)
        print(f"📝 История сохранена: {save_path}")