"""Export the frozen checkpoint and actual results into a single offline HTML file."""

import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from torch import nn

from model import InvertedDropout, load_network
from predict import predict_probabilities, read_pixels
from study import DEFAULT_RESULTS, hash_file, read_json, run_name, write_json


def encode(array):
    """Pack contiguous bytes into inline text so the demo works from a file URL."""
    return base64.b64encode(array.tobytes()).decode("ascii")


def float_weights(tensor):
    """Match the browser's explicit little-endian float32 decoder."""
    return encode(tensor.detach().cpu().numpy().astype("<f4"))


def export_layers(model):
    """Translate the trained sequential layer list into a small inference specification."""
    layers = []
    for layer in model.layers:
        # Dropout and flattening do no extra work on the browser's eval-mode flat arrays.
        if isinstance(layer, nn.Linear):
            layers.append({"type": "linear", "rows": layer.out_features, "cols": layer.in_features,
                           "w": float_weights(layer.weight), "b": float_weights(layer.bias)})
        elif isinstance(layer, nn.Conv2d):
            if layer.kernel_size != (3, 3) or layer.padding != (1, 1) or layer.stride != (1, 1):
                raise ValueError("The browser expects padded, stride-1, 3 by 3 convolutions.")
            layers.append({"type": "convolution", "inChannels": layer.in_channels,
                           "outChannels": layer.out_channels, "w": float_weights(layer.weight),
                           "b": float_weights(layer.bias)})
        elif isinstance(layer, nn.MaxPool2d):
            if layer.kernel_size != 2 or layer.stride != 2:
                raise ValueError("The browser expects stride-2 two-by-two pooling.")
            layers.append({"type": "pool"})
        elif isinstance(layer, nn.ReLU):
            layers.append({"type": "relu"})
        elif not isinstance(layer, (nn.Flatten, InvertedDropout)):
            raise ValueError(f"Unsupported browser layer {type(layer)}")
    return layers


def build_export(checkpoint, selected, samples_dir):
    """Include checkpoint identity and PyTorch reference probabilities for ten fixed samples."""
    if hash_file(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("The demo checkpoint does not match the frozen selection.")
    model = load_network(checkpoint, selected["architecture"], selected["drop_percent"] / 100)
    samples = [read_pixels(samples_dir / f"digit{digit}.png", exact=True) for digit in range(10)]
    logits, probabilities = predict_probabilities(model, np.stack(samples))
    reference = [{"digit": int(scores.argmax()), "logits": scores.tolist(), "probabilities": probs.tolist()}
                 for scores, probs in zip(logits, probabilities)]
    return {"selected": selected, "layers": export_layers(model),
            "samples": [encode(sample) for sample in samples], "reference": reference}


def json_script(record):
    """Escape the opening markup character before embedding JSON in a script element."""
    return json.dumps(record, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def write_demo(html, bundle, results, web):
    """Inline styles, inference code, and exported metrics for offline distribution."""
    template = (web / "demo_template.html").read_text(encoding="utf-8")
    replacements = {"__MODEL_JSON__": json_script(bundle), "__RESULTS_JSON__": json_script(results)}
    for marker, name in (("__STYLES__", "demo.css"), ("__INFERENCE_JS__", "inference.js"), ("__DEMO_JS__", "demo.js")):
        replacements[marker] = (web / name).read_text(encoding="utf-8")
    for marker, content in replacements.items():
        template = template.replace(marker, content)
    html.parent.mkdir(parents=True, exist_ok=True)
    pending = html.with_suffix(".tmp")
    pending.write_text(template, encoding="utf-8")
    pending.replace(html)


def verify_node(bundle, web, node):
    """Run the same released inference module under Node before writing the HTML."""
    with tempfile.TemporaryDirectory() as directory:
        fixture = Path(directory) / "reference.json"
        write_json(fixture, bundle)
        result = subprocess.run([node, str(web / "check_inference.cjs"), str(fixture)],
                                check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main():
    """Use the 40-epoch-window validation winner and test its browser export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--html", type=Path, default=Path("output/MNIST_Demo.html"))
    parser.add_argument("--checkpoint", type=Path, help="Alternative location of the same frozen model")
    parser.add_argument("--node", default="node", help="Node.js command for JavaScript parity")
    args = parser.parse_args()
    web = Path(__file__).resolve().parent / "web"
    results = read_json(args.evidence / "results.json")
    selected = results["selection"]["demo"]
    name = run_name(selected["architecture"], selected["drop_percent"], selected["seed"])
    checkpoint = args.checkpoint or args.out / name / "best40.pt"
    bundle = build_export(checkpoint, selected, args.evidence / "demo_samples")
    verification = verify_node(bundle, web, args.node)
    write_demo(args.html, bundle, results, web)
    write_json(args.evidence / "demo_verification.json", verification)
    print(verification)


if __name__ == "__main__":
    main()
