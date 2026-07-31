from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def device_from_arg(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def parse_folds(text: str, n_folds: int):
    if text.strip().lower() == "all":
        return list(range(n_folds))
    folds = sorted({int(x) for x in text.split(",") if x.strip()})
    if any(x < 0 or x >= n_folds for x in folds):
        raise ValueError(f"folds must be in [0, {n_folds - 1}]")
    return folds


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def amp_context(device, enabled=True):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
        enabled=enabled and device.type in {"cuda", "cpu"},
    )
