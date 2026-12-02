"""YAML config loading with dotted command-line overrides.

Example override:  --override loss.adv_weight=0.0 train.epochs=10
"""

from pathlib import Path

import yaml


def load_config(path, overrides=None):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item}")
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value

    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
