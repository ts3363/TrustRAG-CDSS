"""Curriculum scheduling, EMA model tracking, and device/AMP utilities."""

import copy
import os
import random
import sys
from typing import Dict
import numpy as np
import torch
import torch.nn as nn


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # Guard against Windows WDDM cuDNN DLL teardown crash (0xC0000409) in cu126 wheels
    if device.type == "cuda" and sys.platform == "win32" and os.getenv("TRICMEDNET_ENABLE_CUDNN", "0") != "1":
        torch.backends.cudnn.enabled = False

    return device


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CorruptionCurriculum:
    """
    Ramps missingness budget beta across clean warmup -> mild -> adversarial stages.
    """

    def __init__(
        self,
        warmup_epochs: int = 3,
        mild_epochs: int = 5,
        total_epochs: int = 30,
        beta_start: float = 0.05,
        beta_max: float = 0.35,
    ):
        self.warmup_epochs = warmup_epochs
        self.mild_epochs = mild_epochs
        self.total_epochs = total_epochs
        self.beta_start = beta_start
        self.beta_max = beta_max

    def get_stage_and_beta(self, epoch: int) -> Dict[str, float | str]:
        if epoch < self.warmup_epochs:
            return {"phase": "clean", "beta": 0.0, "corruptor_active": 0.0}
        if epoch < self.warmup_epochs + self.mild_epochs:
            frac = float(epoch - self.warmup_epochs + 1) / max(1, self.mild_epochs)
            beta = self.beta_start + 0.4 * (self.beta_max - self.beta_start) * frac
            return {"phase": "mild", "beta": beta, "corruptor_active": 1.0}
        rem = max(1, self.total_epochs - (self.warmup_epochs + self.mild_epochs))
        frac = min(1.0, float(epoch - (self.warmup_epochs + self.mild_epochs) + 1) / rem)
        beta = self.beta_start + (self.beta_max - self.beta_start) * (0.4 + 0.6 * frac)
        return {"phase": "adversarial", "beta": beta, "corruptor_active": 1.0}


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def clone_frozen_ema(model: nn.Module) -> nn.Module:
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad = False
    return ema
