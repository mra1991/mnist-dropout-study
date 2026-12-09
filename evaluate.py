"""Freeze validation choices, evaluate both horizons, and export shared study evidence."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.datasets import MNIST

from model import ARCHITECTURES, load_network
from study import DEFAULT_RESULTS, GROUPS, HORIZONS, SEEDS, as_pixels, hash_file, read_json, run_name, write_csv, write_json
from train import configure_device, experiment_lock, progress


def collect_runs(folder):
    """Read completed checkpoints and verify selection, seed pairing, and integrity."""
    runs = {}
    matched = {}
    for arch, rate in GROUPS:
        for seed in SEEDS:
            key = run_name(arch, rate, seed)
            path = folder / key
            if not (path / "complete.json").exists():
                continue
            record = read_json(path / "complete.json")
            journal = read_json(path / "state.json")
            history = journal["history"]
            if len(history) != 40 or [row["epoch"] for row in history] != list(range(1, 41)):
                raise RuntimeError(f"Incomplete epoch history for {key}")
            if (record["architecture"], record["drop_percent"], record["seed"]) != (arch, rate, seed):
                raise RuntimeError(f"Run metadata does not match {key}")
            for horizon in HORIZONS:
                best = min(history[:horizon], key=lambda row: row["validation_loss"])
                selected = record["best"][str(horizon)]
                if any(best[field] != value for field, value in selected.items()):
                    raise RuntimeError(f"Checkpoint selection mismatch for {key} through {horizon}")
                if hash_file(path / f"best{horizon}.pt") != record["weights_sha256"][str(horizon)]:
                    raise RuntimeError(f"Checkpoint fingerprint mismatch for {key} through {horizon}")
            # Order and initialization must match at every rate for this architecture and seed.
            pairing = (record["initial_sha256"], [row["order_sha256"] for row in history])
            if matched.setdefault((arch, seed), pairing) != pairing:
                raise RuntimeError(f"Initialization or minibatch pairing mismatch for {key}")
            runs[key] = {**record, "history": history}
    return runs


def freeze_choices(folder, runs):
    """Select by validation accuracy using only complete three-seed groups."""
    candidates = []
    for arch, rate in GROUPS:
        keys = [run_name(arch, rate, seed) for seed in SEEDS]
        if all(key in runs for key in keys):
            for horizon in HORIZONS:
                scores = [runs[key]["best"][str(horizon)]["validation_accuracy"] for key in keys]
                candidates.append({"architecture": arch, "drop_percent": rate, "horizon": horizon,
                                   "validation_mean": mean(scores)})
    if not candidates:
        raise RuntimeError("No complete three-seed group is available to freeze.")

    def rank(row):
        """Prefer higher mean accuracy, then smaller rates, then study architecture order."""
        return (-row["validation_mean"], row["drop_percent"],
                list(ARCHITECTURES).index(row["architecture"]))

    choices = []
    for arch in ARCHITECTURES:
        for horizon in HORIZONS:
            matches = [row for row in candidates if row["architecture"] == arch and row["horizon"] == horizon]
            if matches:
                choices.append(min(matches, key=rank))
    winner = min((row for row in choices if row["horizon"] == 40), key=rank)
    seed = SEEDS[0]
    demo = {**winner, "seed": seed}
    key = run_name(demo["architecture"], demo["drop_percent"], seed)
    demo["selected_epoch"] = runs[key]["best"]["40"]["epoch"]
    demo["checkpoint_sha256"] = runs[key]["weights_sha256"]["40"]
    # The frozen lineup includes every completed run, including rates that did not win selection.
    record = {"rule": "Earliest minimum validation loss per horizon; highest mean validation accuracy "
              "across the three seeds per architecture and horizon; lower dropout breaks ties. "
              "Demo uses the global 40-epoch validation winner, study architecture order for residual ties, and seed 11.",
              "choices": choices, "candidates": candidates, "demo": demo,
              "checkpoints": {key: run["weights_sha256"] for key, run in runs.items()}}
    path = folder / "selection.json"
    if path.exists():
        frozen = read_json(path)
        if {key: value for key, value in frozen.items() if key != "frozen_utc"} != record:
            raise RuntimeError("The validated checkpoints differ from the frozen test lineup.")
        return frozen
    record["frozen_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(path, record)
    return record


@torch.inference_mode()
def test_predictions(model, pixels, labels):
    """Return test loss and class predictions in official test order."""
    parts = [model(batch) for batch in pixels.split(512)]
    logits = torch.cat(parts)
    return F.cross_entropy(logits, labels).item(), logits.argmax(1).cpu().numpy()


def evaluate_runs(folder, runs, images, labels, device):
    """Evaluate the frozen lineup and verify exact predictions after loading again."""
    pixels = as_pixels(images).to(device)
    actual = labels.numpy()
    targets = labels.to(device)
    rows, predictions, matrices, checks = [], {}, {}, []
    for key, run in runs.items():
        for horizon in HORIZONS:
            path = folder / key / f"best{horizon}.pt"
            args = (path, run["architecture"], run["drop_percent"] / 100, device)
            first = load_network(*args)
            second = load_network(*args)
            with torch.inference_mode():
                expected = first(pixels[:64])
                replay = second(pixels[:64])
                torch.testing.assert_close(expected, replay, rtol=0, atol=0)
            loss, predicted = test_predictions(first, pixels, targets)
            count = int(np.count_nonzero(predicted != actual))
            result_id = f"{key}_h{horizon}"
            confusion = np.bincount(10 * actual + predicted, minlength=100).reshape(10, 10)
            predictions[result_id] = predicted
            matrices[result_id] = confusion.tolist()
            checks.append({"checkpoint": result_id, "reloaded_inputs": 64, "max_logit_difference": 0.0})
            selected = run["best"][str(horizon)]
            rows.append({"architecture": run["architecture"], "drop_percent": run["drop_percent"],
                         "seed": run["seed"], "horizon": horizon, "selected_epoch": selected["epoch"],
                         "validation_loss": selected["validation_loss"],
                         "validation_accuracy": selected["validation_accuracy"], "test_loss": loss,
                         "test_accuracy": (len(actual) - count) / len(actual), "test_error_rate": count / len(actual),
                         "mistakes": count, "test_images": len(actual),
                         "seconds_to_horizon": sum(row["seconds"] for row in run["history"][:horizon])})
            print(f"Official test {result_id}: {rows[-1]['test_accuracy']:.2%}", flush=True)
    return rows, predictions, matrices, checks


def summarize(rows):
    """Compute seed means, sample SD, horizon timing, and selected epochs per condition."""
    output = []
    for arch, rate in GROUPS:
        for horizon in HORIZONS:
            group = [row for row in rows if (row["architecture"], row["drop_percent"], row["horizon"])
                     == (arch, rate, horizon)]
            if not group:
                continue
            summary = {"architecture": arch, "drop_percent": rate, "horizon": horizon, "n_seeds": len(group),
                       "seeds": [row["seed"] for row in group],
                       "epochs": [row["selected_epoch"] for row in group]}
            for field in ("validation_accuracy", "test_accuracy", "test_error_rate", "seconds_to_horizon"):
                values = [row[field] for row in group]
                summary[f"{field}_mean"] = mean(values)
                summary[f"{field}_sd"] = stdev(values) if len(values) > 1 else None
            output.append(summary)
    return output


def paired_comparisons(rows):
    """Export matched seed differences against no dropout and between training horizons."""
    index = {(r["architecture"], r["drop_percent"], r["horizon"], r["seed"]): r for r in rows}
    differences = []
    for key, row in index.items():
        arch, rate, horizon, seed = key
        comparisons = []
        if rate:
            comparisons.append(("dropout_vs_zero", (arch, 0, horizon, seed)))
        if horizon == 40:
            comparisons.append(("epoch40_vs_epoch12", (arch, rate, 12, seed)))
        for comparison, reference in comparisons:
            if reference in index:
                baseline = index[reference]
                differences.append({"comparison": comparison, "architecture": arch, "drop_percent": rate,
                                    "horizon": horizon, "seed": seed,
                                    "validation_difference_pp": 100 * (row["validation_accuracy"] -
                                                                       baseline["validation_accuracy"]),
                                    "test_difference_pp": 100 * (row["test_accuracy"] - baseline["test_accuracy"])})
    return differences


def export_examples(destination, images, labels, predictions, selection):
    """Save fixed test sample indices and a systematic set of errors for qualitative analysis."""
    sample_dir = destination / "demo_samples"
    sample_dir.mkdir(exist_ok=True)
    actual = labels.numpy()
    indices = {str(digit): int(np.flatnonzero(actual == digit)[0]) for digit in range(10)}
    for digit, index in indices.items():
        Image.fromarray(images[index].numpy()).save(sample_dir / f"digit{digit}.png")
    write_json(sample_dir / "indices.json", indices)

    demo = selection["demo"]
    chosen_key = run_name(demo["architecture"], demo["drop_percent"], demo["seed"]) + "_h40"
    baseline_key = run_name(demo["architecture"], 0, demo["seed"]) + "_h40"
    if chosen_key == baseline_key or baseline_key not in predictions:
        # A zero-dropout winner still gets a useful comparison with the original zero-dropout MLP.
        baseline_key = run_name("original", 0, demo["seed"]) + "_h40"
    chosen = predictions[chosen_key]
    baseline = predictions.get(baseline_key, chosen)
    corrected = (baseline != actual) & (chosen == actual)
    introduced = (baseline == actual) & (chosen != actual)
    both_wrong = (baseline != actual) & (chosen != actual)
    cases = {"corrected": corrected, "introduced": introduced, "both_wrong": both_wrong}
    folder = destination / "examples"
    folder.mkdir(exist_ok=True)
    examples = []
    for category, mask in cases.items():
        for i in np.flatnonzero(mask)[:4]:
            image = f"{category}_{i:05d}.png"
            Image.fromarray(images[i].numpy()).save(folder / image)
            examples.append({"category": category, "test_index": int(i), "true": int(actual[i]),
                             "reference": int(baseline[i]), "demo": int(chosen[i]), "image": image})
    return {"reference": baseline_key if baseline_key in predictions else chosen_key, "demo": chosen_key,
            "counts": {name: int(mask.sum()) for name, mask in cases.items()}, "images": examples}


def export_results(source, destination, runs, selection, rows, predictions, matrices, checks, dataset):
    """Write the metrics used by the dashboard, paper, slides and portable evidence files."""
    examples = export_examples(destination, dataset.data, dataset.targets, predictions, selection)
    summary = summarize(rows)
    paired = paired_comparisons(rows)
    histories = [{
        "architecture": run["architecture"], "drop_percent": run["drop_percent"], "seed": run["seed"],
        "seconds": run["seconds"], "best": run["best"],
        "epochs": [{key: value for key, value in epoch.items() if key != "order_sha256"}
                   for epoch in run["history"]],
    } for run in runs.values()]
    status = progress(source)
    status["unfinished_runs"] = [run_name(arch, rate, seed) for arch, rate in GROUPS for seed in SEEDS
                                 if run_name(arch, rate, seed) not in runs]
    exported = {"config": read_json(source / "config.json"), "environment": read_json(source / "environment.json"),
                "progress": status, "selection": selection, "summary": summary,
                "runs": rows, "paired": paired, "histories": histories, "errors": examples}
    write_json(destination / "results.json", exported)
    write_json(destination / "confusion.json", matrices)
    write_json(destination / "verification.json", {"training": read_json(source / "verification.json"),
                                                     "reload": checks})
    write_csv(destination / "runs.csv", rows)
    write_csv(destination / "summary.csv", [{**row, "seeds": " ".join(map(str, row["seeds"])),
                                             "epochs": " ".join(map(str, row["epochs"]))} for row in summary])
    write_csv(destination / "paired.csv", paired)


def main():
    """Freeze using validation evidence, then first load the official test images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--export", type=Path, default=Path("evidence"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--allow-unfinished", action="store_true",
                        help="Explicitly freeze an interrupted study after the scheduler's budget stops.")
    args = parser.parse_args()
    with experiment_lock(args.out):
        status = read_json(args.out / "progress.json")
        if not status.get("scheduler_finished"):
            raise RuntimeError("Wait for the training scheduler to finish before freezing test choices.")
        if status["completed_runs"] != status["planned_runs"] and not args.allow_unfinished:
            raise RuntimeError("Some runs are unfinished. Use --allow-unfinished to freeze this study.")
        runs = collect_runs(args.out)
        selection = freeze_choices(args.out, runs)
        print(f"Validation choices frozen {selection['frozen_utc']}", flush=True)

        configure_device(args.device)
        dataset = MNIST(str(args.data), train=False, download=True)
        rows, predictions, matrices, checks = evaluate_runs(
            args.out, runs, dataset.data, dataset.targets, args.device
        )
        args.export.mkdir(parents=True, exist_ok=True)
        export_results(args.out, args.export, runs, selection, rows, predictions, matrices, checks, dataset)


if __name__ == "__main__":
    main()
