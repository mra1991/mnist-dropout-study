"""Verify dropout values, gradients, frequency, and an actual optimizer step."""

import argparse
import json

import torch
from torch import nn

from model import InvertedDropout, build_network


def check_dropout(device):
    """Check the custom layer and torch.nn.Dropout against the same mathematical rules."""
    summary = []
    for percentage in (0, 10, 20, 35, 50, 65):
        probability = percentage / 100
        observed = {}
        for name, layer in (("custom", InvertedDropout(probability)), ("torch", nn.Dropout(probability))):
            torch.manual_seed(473)
            # Constant input reveals the sampled mask while still testing autograd.
            values = torch.full((200000,), 2.0, device=device, requires_grad=True)
            output = layer.train()(values)
            mask = output.detach().ne(0)
            scale = mask.float() / (1 - probability)
            torch.testing.assert_close(output, values * scale)
            output.sum().backward()
            torch.testing.assert_close(values.grad, scale)
            # Implementations can consume different RNG streams while obeying the same distribution.
            frequency = 1 - mask.float().mean().item()
            mean = output.mean().item()
            assert abs(frequency - probability) < 0.007
            assert abs(mean - 2) < 0.035
            torch.testing.assert_close(layer.eval()(values), values)
            observed[name] = {"drop_frequency": frequency, "output_mean": mean}
        summary.append({"drop_percent": percentage, **observed})
    return summary


def optimizer_check(device):
    """Exercise a forward, backward, and real Adam update on the requested device."""
    torch.manual_seed(473)
    model = build_network("original", 0.2).to(device)
    parameter = next(model.parameters())
    before = parameter.detach().clone()
    pixels = torch.rand(32, 1, 28, 28, device=device)
    labels = torch.arange(32, device=device) % 10
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, fused=device == "cuda")
    loss = nn.functional.cross_entropy(model(pixels), labels)
    loss.backward()
    gradient_norm = parameter.grad.norm().item()
    optimizer.step()
    changed = int(parameter.detach().ne(before).sum().item())
    assert gradient_norm > 0 and changed > 0 and parameter.device.type == device
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    return {"device": name, "loss": loss.item(), "gradient_norm": gradient_norm,
            "changed_weights": changed, "torch": str(torch.__version__), "cuda": torch.version.cuda}


def main():
    """Run the checks from PowerShell without importing the training interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps({"optimizer_step": optimizer_check(args.device),
                      "dropout": check_dropout(args.device)}, indent=2))


if __name__ == "__main__":
    main()
