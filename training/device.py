import os
import random
import numpy as np
import psutil
import torch

def get_device(requested="auto"):
    if requested not in {"auto","mps","cpu"}:raise ValueError("Only auto, mps and cpu are supported")
    if requested!="cpu" and torch.backends.mps.is_available():return torch.device("mps")
    return torch.device("cpu")

def seed_everything(seed=42):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(min(4,os.cpu_count() or 1))

def memory():
    return {"rss_mb":psutil.Process().memory_info().rss/1024**2,"system_available_mb":psutil.virtual_memory().available/1024**2,"mps_allocated_mb":torch.mps.current_allocated_memory()/1024**2 if torch.backends.mps.is_available() else None}

