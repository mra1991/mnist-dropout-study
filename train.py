"""Train the 33 prespecified MNIST runs, with atomic epoch-boundary resumption."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

# cuBLAS reads this at initialization. It makes CUDA matrix operations reproducible.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import sklearn
import torch
import torchvision
from torch.nn import functional as F

from check_dropout import check_dropout, optimizer_check
from model import ARCHITECTURES, MLP_HIDDEN_WIDTHS, build_network
from study import (DEFAULT_RESULTS, GROUPS, HORIZONS, SEEDS, SPLIT_HASH, SPLIT_SEED, hash_file, read_json,
                   run_name, score, training_data, write_csv, write_json)


@contextmanager
def experiment_lock(folder):
    """Give only one process write access and let the OS unlock on process exit."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            # Windows byte locks require a shared position among all readers and writers.
            handle.write(b"\0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def utc_now():
    """Record timestamps without a machine-specific time zone."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def configure_device(device):
    """Keep FP32 math and use deterministic kernels before the first CUDA operation."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. The GPU experiment has no CPU fallback.")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def describe_experiment(device):
    """Collect settings, package versions and device details for the reproducible run."""
    here = Path(__file__).resolve().parent
    parameter_counts = {
        arch: sum(value.numel() for value in build_network(arch, 0).parameters() if value.requires_grad)
        for arch in ARCHITECTURES
    }
    config = {
        "epochs": max(HORIZONS), "horizons": list(HORIZONS), "batch_size": 256,
        "learning_rate": 0.001, "optimizer": "Adam", "adam_fused": device == "cuda",
        "seeds": list(SEEDS), "groups": [list(pair) for pair in GROUPS],
        "split_seed": SPLIT_SEED, "n_train": 50000, "n_validation": 10000,
        "train_ids_sha256": SPLIT_HASH, "parameters": parameter_counts,
        "mlp_widths": {arch: [784, *hidden, 10] for arch, hidden in MLP_HIDDEN_WIDTHS.items()},
        "pixel_scaling": "uint8 / 255", "device": device, "precision": "float32",
        "automatic_mixed_precision": False, "tf32": False, "deterministic_algorithms": True,
        "cudnn_benchmark": False, "cublas_workspace_config": ":4096:8", "cpu_threads": 3,
        "source_sha256": {name: hash_file(here / name) for name in ("train.py", "study.py", "model.py")},
    }
    environment = {
        "os": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "cuda_runtime": torch.version.cuda,
    }
    if device == "cuda":
        device_properties = torch.cuda.get_device_properties(0)
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()[0].strip()
        environment.update(gpu=device_properties.name, vram_bytes=device_properties.total_memory,
                           cuda_capability=list(torch.cuda.get_device_capability(0)),
                           cudnn=torch.backends.cudnn.version(), nvidia_driver=driver)
    return config, environment


def checkpoint(path, payload):
    """Close a torch checkpoint before replacing the published file."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def cpu_weights(model):
    """Copy weights to independent CPU storage so later steps cannot mutate a best model."""
    return {name: parameter.detach().to("cpu", copy=True)
            for name, parameter in model.state_dict().items()}


def weight_hash(weights):
    """Fingerprint initialization so matching can be verified across rates."""
    digest = hashlib.sha256()
    for parameter in weights.values():
        digest.update(parameter.numpy().tobytes())
    return digest.hexdigest()


def train_epoch(model, optimizer, pixels, labels, shuffle, batch_size):
    """Run one Adam update per shuffled minibatch and return its order fingerprint."""
    model.train()
    # The CPU shuffler has its own generator. Changing dropout cannot alter data order.
    order = torch.randperm(len(labels), generator=shuffle)
    fingerprint = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    for batch in order.to(pixels.device).split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        logits = model(pixels[batch])
        loss = F.cross_entropy(logits, labels[batch])
        loss.backward()
        optimizer.step()
    return fingerprint


def restore_state(folder, model, optimizer, shuffle, device):
    """Resume the last committed epoch, or obtain a clean initial state."""
    journal = folder / "state.json"
    if not journal.exists():
        return [], {}, {}, weight_hash(cpu_weights(model))
    record = read_json(journal)
    payload = torch.load(folder / f"resume{record['slot']}.pt", map_location="cpu", weights_only=True)
    if payload["epoch"] != len(record["history"]):
        raise RuntimeError("Resume state is out of sync with the epoch journal.")
    # Loading an optimizer moves its tensor buffers to the correct parameter device.
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    shuffle.set_state(payload["shuffle"])
    torch.set_rng_state(payload["cpu_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"])
    return record["history"], record["best"], payload["best_weights"], record["initial_sha256"]


def save_epoch(folder, model, optimizer, shuffle, history, best, weights, initial, start, device):
    """Commit weights and RNG first, then publish history, best epochs and elapsed time."""
    row = history[-1]
    epoch = row["epoch"]
    slot = epoch % 2
    # The alternate slot preserves the last committed epoch if a write is interrupted.
    checkpoint(folder / f"resume{slot}.pt", {
        "epoch": epoch, "model": cpu_weights(model), "optimizer": optimizer.state_dict(),
        "shuffle": shuffle.get_state(), "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
        "best_weights": weights,
    })
    # On the last epoch, measure writing the two final model files as part of training.
    if epoch == max(HORIZONS):
        for horizon, state in weights.items():
            checkpoint(folder / f"best{horizon}.pt", state)
    row["seconds"] = perf_counter() - start
    write_json(folder / "state.json", {"slot": slot, "history": history, "best": best,
                                     "initial_sha256": initial})
    write_csv(folder / "history.csv", history)


def fit(architecture, rate, seed, data, config, folder, remaining_seconds):
    """Train or resume one matched run, retaining both prescribed checkpoint horizons."""
    folder.mkdir(exist_ok=True)
    device = config["device"]
    (pixels, labels), validation = data
    # Each rate starts from the identical CPU-initialized weights for this architecture and seed.
    torch.manual_seed(seed)
    model = build_network(architecture, rate / 100).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 fused=config["adam_fused"])
    shuffle = torch.Generator(device="cpu").manual_seed(seed + 10000)
    history, best, weights, initial = restore_state(folder, model, optimizer, shuffle, device)
    session_seconds = 0.0
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if session_seconds >= remaining_seconds:
            return False
        start = perf_counter()
        order_hash = train_epoch(model, optimizer, pixels, labels, shuffle, config["batch_size"])
        train_loss, train_acc = score(model, pixels, labels)
        val_loss, val_acc = score(model, *validation)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "validation_loss": val_loss, "validation_accuracy": val_acc, "order_sha256": order_hash}
        history.append(row)
        for horizon in HORIZONS:
            key = str(horizon)
            # A strict improvement keeps the earliest epoch in the event of a loss tie.
            if epoch <= horizon and (key not in best or val_loss < best[key]["validation_loss"]):
                best[key] = {field: row[field] for field in ("epoch", "validation_loss", "validation_accuracy")}
                weights[key] = cpu_weights(model)
        save_epoch(folder, model, optimizer, shuffle, history, best, weights, initial, start, device)
        session_seconds += row["seconds"]
        print(f"{folder.name}  epoch {epoch:02d}/40  val {val_loss:.4f} / {val_acc:.2%}"
              f"  full epoch {row['seconds']:.2f}s", flush=True)

    # Creating the completion record last also allows a restart after a final-epoch interruption.
    checksums = {str(horizon): hash_file(folder / f"best{horizon}.pt") for horizon in HORIZONS}
    write_csv(folder / "history.csv", history)
    write_json(folder / "complete.json", {"architecture": architecture, "drop_percent": rate,
               "seed": seed, "best": best, "initial_sha256": initial, "weights_sha256": checksums,
               "seconds": sum(row["seconds"] for row in history), "completed_utc": utc_now()})
    return True


def progress(folder):
    """Summarize committed epochs, completed runs, and pace measured on each architecture."""
    timings = defaultdict(list)
    missing = defaultdict(int)
    completed = 0
    epochs = 0
    seconds = 0.0
    for architecture, rate in GROUPS:
        for seed in SEEDS:
            run = folder / run_name(architecture, rate, seed)
            journal = run / "state.json"
            history = read_json(journal)["history"] if journal.exists() else []
            elapsed = [row["seconds"] for row in history]
            if (run / "complete.json").exists():
                completed += 1
            epochs += len(history)
            seconds += sum(elapsed)
            # Exclude a run's first epoch from projections once warmed timings are available.
            timings[architecture].extend(elapsed[1:] or elapsed)
            missing[architecture] += 40 - len(history)
    pace = {arch: median(values) for arch, values in timings.items() if values}
    return {"completed_runs": completed, "planned_runs": len(GROUPS) * len(SEEDS),
            "committed_epochs": epochs, "training_seconds": seconds,
            "median_epoch_seconds": pace, "remaining_epochs": dict(missing),
            "remaining_estimated_seconds_by_architecture":
                {arch: count * pace[arch] for arch, count in missing.items() if arch in pace},
            "status_utc": utc_now()}


def update_progress(folder):
    """Publish pacing evidence after each run and at the end of the scheduler."""
    status = progress(folder)
    write_json(folder / "progress.json", status)
    minutes = sum(status["remaining_estimated_seconds_by_architecture"].values()) / 60
    print(f"Progress: {status['completed_runs']}/33 complete, {status['training_seconds']/60:.2f} min"
          f" measured, {minutes:.1f} min projected for timed architectures.", flush=True)
    return status


def run_experiment(args):
    """Verify this environment, prepare data, and run the ordered seed groups."""
    output = args.out
    if (output / "selection.json").exists():
        raise RuntimeError("Model selection is frozen for this output. Use a new output directory.")
    configure_device(args.device)
    config, environment = describe_experiment(args.device)
    config_path = output / "config.json"
    environment_path = output / "environment.json"
    for path, record in ((config_path, config), (environment_path, environment)):
        if path.exists() and read_json(path) != record:
            raise RuntimeError(f"{path.name} differs from the previous session. Use a new output directory.")
        write_json(path, record)
    verification = {"optimizer_step": optimizer_check(args.device), "dropout": check_dropout(args.device)}
    write_json(output / "verification.json", verification)
    print(f"Verified real optimizer update: {verification['optimizer_step']}", flush=True)

    data, train_ids, val_ids = training_data(args.data, args.device)
    np.savez_compressed(output / "split.npz", train_ids=train_ids, validation_ids=val_ids)
    print(f"Historical train split fingerprint verified: {SPLIT_HASH}", flush=True)
    budget = args.budget_hours * 3600
    status = update_progress(output)
    for architecture, rate in GROUPS:
        pending = [seed for seed in SEEDS
                   if not (output / run_name(architecture, rate, seed) / "complete.json").exists()]
        # Skip new lower-priority groups that would likely run out of time before all seeds finish.
        pace = status["median_epoch_seconds"].get(architecture, 0)
        outstanding_epochs = 0
        for seed in pending:
            journal = output / run_name(architecture, rate, seed) / "state.json"
            outstanding_epochs += 40 - (len(read_json(journal)["history"]) if journal.exists() else 0)
        if pending and pace * outstanding_epochs > budget - status["training_seconds"]:
            print(f"Budget guard: {architecture} {rate}% is the next unfinished seed group.", flush=True)
            break
        for seed in pending:
            finished = fit(architecture, rate, seed, data, config,
                           output / run_name(architecture, rate, seed), budget - status["training_seconds"])
            status = update_progress(output)
            if not finished:
                break
        else:
            continue
        break
    status = update_progress(output)
    status["scheduler_finished"] = True
    status["budget_hours"] = args.budget_hours
    write_json(output / "progress.json", status)


def main():
    """Run the training CLI with GPU required by default and a four-hour budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--budget-hours", type=float, default=4.0)
    args = parser.parse_args()
    if not np.isfinite(args.budget_hours) or args.budget_hours <= 0:
        parser.error("--budget-hours must be positive and finite")
    with experiment_lock(args.out):
        run_experiment(args)


if __name__ == "__main__":
    main()
