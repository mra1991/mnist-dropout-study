"""Shared experiment constants, data loading, scoring, and file transactions."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from torchvision.datasets import MNIST


SEEDS = (11, 22, 33)
DEFAULT_RESULTS = Path("gpu-results-1024")
HORIZONS = (12, 40)
SPLIT_SEED = 473
SPLIT_HASH = "5e1f441eb6fba0fdc474af9870e5fad8e020cd9f4208b0cd43d4d5db26066fe2"
# Every entry is a three-seed group. Schedule shared rates ahead of the CNN and extra rates.
GROUPS = tuple((arch, rate) for rate in (0, 20, 50) for arch in ("original", "wide"))
GROUPS += (("cnn", 0), ("cnn", 20), ("wide", 10), ("wide", 35), ("wide", 65))


def run_name(architecture, rate, seed):
    """Identify one run with an integer dropout percentage to avoid float rounding."""
    return f"{architecture}_drop{rate:02d}_seed{seed}"


def read_json(path):
    """Read a UTF-8 project record."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Replace JSON after the temporary file has been written successfully."""
    path = Path(path)
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    """Atomically export the ordered columns of a sequence of row dictionaries."""
    path = Path(path)
    pending = path.with_name(path.name + ".tmp")
    with pending.open("w", encoding="utf-8", newline="") as output:
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    pending.replace(path)


def hash_file(path):
    """Fingerprint the complete contents of a data or checkpoint file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_pixels(images):
    """Convert byte images to [N, 1, 28, 28] float32 tensors in the range [0, 1]."""
    return torch.as_tensor(images).reshape(-1, 1, 28, 28).float().div_(255)


def training_data(folder, device):
    """Recreate and verify the historical split, then stage both partitions on the device."""
    dataset = MNIST(str(folder), train=True, download=True)
    targets = dataset.targets.numpy()
    # Stratification preserves digit frequencies. The fingerprint checks IDs and their order.
    train_ids, val_ids = train_test_split(
        np.arange(len(targets)), test_size=10000, random_state=SPLIT_SEED, stratify=targets
    )
    fingerprint = hashlib.sha256(train_ids.astype("<i8").tobytes()).hexdigest()
    if fingerprint != SPLIT_HASH:
        raise RuntimeError(f"Historical split fingerprint mismatch: {fingerprint}")
    data = tuple(
        (as_pixels(dataset.data[ids]).to(device), dataset.targets[ids].to(device))
        for ids in (train_ids, val_ids)
    )
    return data, train_ids, val_ids


@torch.inference_mode()
def score(model, pixels, labels):
    """Score a full partition in evaluation mode with sample-weighted loss and accuracy."""
    model.eval()
    # Sum loss and correct counts on-device to avoid synchronizing after every batch.
    total_loss = torch.zeros((), device=pixels.device, dtype=torch.float64)
    correct = torch.zeros((), device=pixels.device, dtype=torch.int64)
    for start in range(0, len(labels), 512):
        actual = labels[start:start + 512]
        logits = model(pixels[start:start + 512])
        total_loss += F.cross_entropy(logits, actual, reduction="sum")
        correct += (logits.argmax(dim=1) == actual).sum()
    return total_loss.item() / len(labels), correct.item() / len(labels)
