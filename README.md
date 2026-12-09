# Dropout Rate and Training Duration in MNIST Digit Classification

**[Try the live demo](https://mra1991.github.io/mnist-dropout-study/)** · **[Read the paper](https://mra1991.github.io/mnist-dropout-study/paper.pdf)**

[![Handwritten digit recognizer showing an MNIST seven, its processed input, and prediction probabilities](evidence/screenshots/recognizer.png)](https://mra1991.github.io/mnist-dropout-study/)

Can the same dropout rate work across architectures, and does the preferred rate change with more training? This project matches three seeds across dropout settings within an architecture and compares validation-selected checkpoints from the first 12 and 40 epochs of each training trajectory.

| Architecture | Selected through 12 | Selected through 40 | Test accuracy through 40 |
| --- | ---: | ---: | ---: |
| Original MLP | 20% | 50% | 98.12% ± 0.08 pp |
| Wider MLP, 2,048 and 1,024 hidden units | 50% | 65% | 98.34% ± 0.20 pp |
| Small CNN | 20% | 20% | 99.11% ± 0.06 pp |

The two MLPs selected higher dropout at the longer horizon. The CNN selected 20% in both windows, within its tested grid of 0% and 20%. Accuracy is the official test mean over seeds 11, 22, and 33, and spread is the sample standard deviation in percentage points. The corrected study ran 33 trajectories over 1,320 epochs in 12.37 minutes on an NVIDIA GeForce RTX 3070 Laptop GPU, including scoring and checkpoint writes.

[Editable manuscript](paper/manuscript.md) · [All configuration summaries](evidence/summary.csv) · [Paired differences](evidence/paired.csv)

## Use the demo offline

Download or clone the repository and open [docs/index.html](docs/index.html) directly in a browser. The page embeds its model, ten example digits, and all dashboard metrics. Drawing and image upload run locally. The recognizer uses the seed-11 CNN at 20% dropout selected at epoch 11. Under **Experiment results**, select an architecture and rate to inspect validation and training curves, seed-level results, and runtimes.

## Reproduce the study

Use Python 3.10, Node.js 18 or newer, PowerShell, and a CUDA 12.4-compatible NVIDIA driver. The setup installs the pinned PyTorch and Torchvision wheels. On first run, Torchvision downloads MNIST into the local data directory.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-gpu.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\train-gpu.ps1 -OutputFolder reproduction
.\.venv\Scripts\python.exe evaluate.py --out reproduction --export reproduction-evidence
.\.venv\Scripts\python.exe make_figures.py --evidence reproduction-evidence
.\.venv\Scripts\python.exe export_demo.py --out reproduction --evidence reproduction-evidence --html reproduction-evidence\index.html
```

Training uses the fixed stratified 50,000/10,000 split with seed 473, Adam at 0.001, and minibatches of 256. The scheduler resumes interrupted runs at an epoch boundary. Evaluation freezes selection using validation data before opening the official test partition. Restarting after evaluation needs a fresh output directory. GPU, driver, and library differences can affect numeric results and runtime.

To regenerate the published demo from the included checkpoint or rebuild the PDF, use these commands after setup:

```powershell
.\.venv\Scripts\python.exe export_demo.py --checkpoint models\demo_weights.pt --html docs\index.html
.\.venv\Scripts\python.exe -m pip install reportlab==5.1.0
.\.venv\Scripts\python.exe scripts\build_paper.py
```

The demo exporter checks the checkpoint SHA-256 and compares its browser inference with PyTorch on the included samples. The editable Markdown manuscript uses the published run’s results and points to the generated figures.

## Repository map

| Path | Contents |
| --- | --- |
| model.py, study.py, train.py, evaluate.py | Architectures, matched training, checkpoints, and held-out evaluation |
| predict.py, export_demo.py, web/ | PyTorch inference, browser export, and interface source |
| evidence/ | Metrics, histories, verification records, representative MNIST examples, and figures |
| models/demo_weights.pt | Frozen checkpoint used by the demo |
| paper/manuscript.md, scripts/build_paper.py | Editable project paper and PDF builder |
| docs/ | Standalone demo and paper served by GitHub Pages |

## Credits

Mohammadreza Abolhassani. The study builds on [Srivastava et al.’s dropout paper](https://jmlr.org/papers/v15/srivastava14a.html) and uses [Adam](https://arxiv.org/abs/1412.6980). MNIST is credited to Yann LeCun, Corinna Cortes, and Christopher J. C. Burges, with the data and digit examples loaded through [Torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html). Training and analysis use [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [scikit-learn](https://scikit-learn.org/), [Pillow](https://python-pillow.org/), and [Matplotlib](https://matplotlib.org/). [ReportLab](https://www.reportlab.com/) typesets the paper.
