"""
Обёртка над ResNet-50 для классификации птиц.
Поддерживает три режима обучения:
1. Linear Probing (заморожен backbone, обучается только fc)
2. Fine-tuning (разморозка layer4 и fc)
3. Pseudo-labeling (архитектура идентична Fine-tuning)

Совместимо с PyTorch 2.11.0+cu128.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import ResNet50_Weights


def create_resnet50(num_classes: int, stage: str = 'linear_probing') -> nn.Module:
    print(f"🧠 Загрузка ResNet-50 с весами ImageNet (stage={stage})...")
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    if stage == 'linear_probing':
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True

    elif stage in ['finetuning', 'pseudo_labeling']:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True

    else:
        raise ValueError(f"Неизвестный stage: {stage}")

    return model


def count_trainable_params(model: nn.Module) -> dict:
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = total_params - trainable_params

    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': frozen_params,
        'trainable_percent': (trainable_params / total_params) * 100
    }