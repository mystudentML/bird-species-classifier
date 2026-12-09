"""
Модуль для расчёта метрик классификации.
Реализует Top-k Accuracy (k=1, 3, 5) и Macro F1-Score.
"""

import torch
import numpy as np
from sklearn.metrics import f1_score
from typing import Tuple, List


def accuracy_at_k(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1, 3, 5)
) -> List[torch.Tensor]:
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)

        _, pred = outputs.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))

    return res


def macro_f1_score(outputs: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    with torch.no_grad():
        _, preds = torch.max(outputs, 1)
        preds_np = preds.cpu().numpy()
        targets_np = targets.cpu().numpy()

        score = f1_score(
            targets_np, preds_np, average='macro',
            labels=range(num_classes), zero_division=0.0
        )

    return float(score)


def compute_all_metrics(outputs: torch.Tensor, targets: torch.Tensor, num_classes: int) -> dict:
    top1, top3, top5 = accuracy_at_k(outputs, targets, topk=(1, 3, 5))
    f1 = macro_f1_score(outputs, targets, num_classes)

    return {
        'top1': top1.item(),
        'top3': top3.item(),
        'top5': top5.item(),
        'macro_f1': f1
    }