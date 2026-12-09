"""PyTorch classifiers and the original inverted-dropout rule for MNIST."""

import torch
from torch import nn


ARCHITECTURES = {
    "original": "Original MLP",
    "wide": "Wider MLP",
    "cnn": "Small CNN",
}
MLP_HIDDEN_WIDTHS = {"original": (256, 128), "wide": (2048, 1024)}


class InvertedDropout(nn.Module):
    """Mask individual activations during training and preserve their expected value."""

    def __init__(self, drop_probability):
        """Store the probability of dropping an activation."""
        super().__init__()
        if not 0 <= drop_probability < 1:
            raise ValueError("drop_probability must be in [0, 1)")
        self.p = float(drop_probability)

    def forward(self, activations):
        """Use the original Bernoulli mask and scale retained activations by 1/(1-p)."""
        # Evaluation receives all activations at their original scale.
        if not self.training or self.p == 0:
            return activations

        # An independent 0/1 draw for every element gives each example its own mask.
        keep_probability = 1 - self.p
        mask = torch.empty_like(activations).bernoulli_(keep_probability)
        return activations * mask / keep_probability


class DigitNet(nn.Module):
    """Map 28 by 28 digit images to ten logits through two dense ReLU layers."""

    def __init__(self, drop_probability, widths=MLP_HIDDEN_WIDTHS["original"]):
        """Set both hidden dropout layers to the same rate for this run."""
        super().__init__()
        first, second = widths
        self.layers = nn.Sequential(
            nn.Flatten(),  # [N, 1, 28, 28] becomes [N, 784].
            nn.Linear(784, first), nn.ReLU(), InvertedDropout(drop_probability),
            nn.Linear(first, second), nn.ReLU(), InvertedDropout(drop_probability),
            nn.Linear(second, 10),  # Cross-entropy receives raw scores.
        )

    def forward(self, pixels):
        """Return ten unnormalized class scores for each image."""
        return self.layers(pixels)


class SmallCNN(nn.Module):
    """Extract local features with two padded convolution and max-pooling blocks."""

    def __init__(self, drop_probability):
        """Put custom dropout after the ReLU in the 128-unit classification head."""
        super().__init__()
        self.layers = nn.Sequential(
            # Padding preserves spatial size before pooling halves it.
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 x 14 x 14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 7 x 7
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            InvertedDropout(drop_probability), nn.Linear(128, 10),
        )

    def forward(self, pixels):
        """Read channels-first images [N, 1, 28, 28] and return [N, 10] logits."""
        return self.layers(pixels)


def build_network(architecture, drop_probability):
    """Build a named architecture with the requested hidden drop probability."""
    if architecture in MLP_HIDDEN_WIDTHS:
        return DigitNet(drop_probability, MLP_HIDDEN_WIDTHS[architecture])
    if architecture == "cnn":
        return SmallCNN(drop_probability)
    raise ValueError(f"Unknown architecture: {architecture}")


def load_network(path, architecture, drop_probability, device="cpu"):
    """Load a weights-only checkpoint and disable dropout for inference."""
    model = build_network(architecture, drop_probability).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()
