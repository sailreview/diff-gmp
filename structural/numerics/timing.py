"""Wall time with explicit CUDA synchronization."""

import time

import torch


def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()
