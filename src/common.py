import os
import random

import numpy as np
import torch
import yaml


def load_config(path="config.yaml", overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, val in (overrides or {}).items():  # "model.name=..." style
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(val)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_slug(name):
    return name.split("/")[-1]


def model_source(cfg):
    """Where to load weights/tokenizer from: a local directory if model.path is set (avoids
    re-downloading models that already exist on disk), else the HF id in model.name."""
    path = cfg["model"].get("path")
    return os.path.expanduser(path) if path else cfg["model"]["name"]
