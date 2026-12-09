"""Predict a digit from a checkpoint without starting the browser or a web server."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from model import ARCHITECTURES, load_network
from study import as_pixels


def image_pixels(image):
    """Center an uploaded digit on an MNIST-like 28 by 28 grayscale canvas."""
    # Respect camera orientation and bound processing cost on large uploads.
    image = ImageOps.exif_transpose(image).convert("RGBA")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    rgba = np.asarray(image, dtype=np.float32)
    alpha = rgba[:, :, 3] / 255
    luminance = np.asarray(image.convert("L"), dtype=np.float32)
    visible = alpha > 0.5
    if not visible.any():
        raise ValueError("Choose an image with visible ink.")
    backing = 0 if np.median(luminance[visible]) > 127 else 255
    gray = alpha * luminance + (1 - alpha) * backing
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = np.median(border)
    # Positive ink supports both light-on-dark and dark-on-light input.
    ink = np.maximum(background - gray if background >= 128 else gray - background, 0)
    if ink.max() < 12:
        raise ValueError("Choose a contrasting digit with a clear margin.")
    ink *= 255 / ink.max()
    ys, xs = np.where(ink > 35)
    crop = Image.fromarray(ink.astype(np.uint8)).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    scale = 20 / max(crop.size)
    crop = crop.resize(tuple(max(1, round(side * scale)) for side in crop.size), Image.Resampling.LANCZOS)

    # Center the mass of the digit so an asymmetric shape stays close to MNIST positioning.
    patch = np.asarray(crop, dtype=np.float64)
    yy, xx = np.indices(patch.shape)
    cx = float((xx * patch).sum() / patch.sum())
    cy = float((yy * patch).sum() / patch.sum())
    left = max(0, min(28 - crop.width, round(13.5 - cx)))
    top = max(0, min(28 - crop.height, round(13.5 - cy)))
    output = Image.new("L", (28, 28), 0)
    output.paste(crop, (left, top))
    return output


def read_pixels(path, exact):
    """Read prepared 28×28 samples exactly or preprocess a user's uploaded image."""
    with Image.open(path) as source:
        image = source.convert("L") if exact else image_pixels(source)
    if image.size != (28, 28):
        raise ValueError("Exact inputs must be 28 by 28 pixels.")
    return np.array(image, dtype=np.uint8)


@torch.inference_mode()
def predict_probabilities(model, pixels):
    """Apply original scaling and return logits and normalized class probabilities."""
    model.eval()
    logits = model(as_pixels(pixels).to(next(model.parameters()).device))
    return logits.cpu(), logits.softmax(dim=1).cpu()


def main():
    """Print one prediction as JSON and optionally save its processed preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--dropout", type=int, required=True, help="Training drop rate in percent")
    parser.add_argument("--exact", action="store_true", help="Use the given 28x28 pixels unchanged")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    pixels = read_pixels(args.image, args.exact)
    model = load_network(args.checkpoint, args.architecture, args.dropout / 100)
    logits, probabilities = predict_probabilities(model, pixels)
    print(json.dumps({"digit": int(logits[0].argmax()), "probabilities": probabilities[0].tolist()}, indent=2))
    if args.preview:
        Image.fromarray(pixels).save(args.preview)


if __name__ == "__main__":
    main()
