# Dropout Rate and Training Duration in MNIST Digit Classification

**Mohammadreza Abolhassani**

Project paper

## Abstract

We ask whether the preferred dropout rate changes with architecture and whether a 40-epoch training window changes conclusions based on 12 epochs. We trained three classifiers on MNIST using matched seeds and a fixed data split. Each run contributed two checkpoints from the same trajectory. Minimum validation loss determined the checkpoint within each window, and mean validation accuracy across seeds determined the preferred rate before official test evaluation. Extending the window changed the preferred rate from 20% to 50% for the original multilayer perceptron (MLP) and from 50% to 65% for the wider MLP. The convolutional neural network (CNN) selected 20% at both horizons. Test accuracy at the longer window was 98.12%, 98.34%, and 99.11% respectively. The selected rates describe the tested configurations, and the CNN was evaluated on a narrower rate grid.

## 1. Introduction

Dropout regularizes a neural network by randomly omitting activations during training. Srivastava et al. [1] introduced this method and evaluated it across several tasks, including handwritten digit classification. Their experiments motivate the study here. This project examines how dropout interacts with architecture and training duration under a fixed local protocol.

The first question is whether the validation-selected dropout rate differs across a compact fully connected network, a wider fully connected network, and a small CNN. The second is whether the rate selected within the first 12 epochs remains preferred when the same trajectories are given up to 40 epochs. The paired design makes it possible to compare rates within a model while holding its starting weights and data order fixed.

<!-- pagebreak -->

## 2. Methods

### Data and models

MNIST consists of grayscale digit images with ten labels. We used the official training and test partitions [2, 3]. A stratified split with seed 473 allocated 50,000 training images and 10,000 validation images. The 10,000 official test images stayed held out through selection. Pixels were divided by 255. The experiment used no data augmentation or weight decay.

| Model | Dimensions | Parameters | Tested drop rates |
| --- | --- | --- | --- |
| Original MLP | 784 → 256 → 128 → 10 | 235,146 | 0%, 20%, 50% |
| Wider MLP | 784 → 2,048 → 1,024 → 10 | 3,716,106 | 0%, 10%, 20%, 35%, 50%, 65% |
| Small CNN | 16 / 32 channels, 128-unit classifier | 206,922 | 0%, 20% |

Both MLPs use ReLU and apply the same dropout rate after each hidden layer. The CNN uses two padded 3 × 3 convolutions, each followed by ReLU and 2 × 2 max pooling. Dropout follows the classifier’s 128-unit ReLU. The parameter counts include trainable biases. All three networks produce ten logits.

### Dropout and checkpoint selection

In training, inverted dropout multiplies each activation by an independent Bernoulli mask with keep probability q = 1 − p, then divides by q. The expected activation is unchanged. During evaluation the dropout layer acts as the identity. The original paper [1] uses a different scaling convention, applying the retention factor to weights at inference.

Adam [4] used learning rate 0.001 and minibatches of 256. Each configuration ran 40 epochs for seeds 11, 22, 33. Within an architecture and seed, all tested rates shared initialization and minibatch order. Initialization and epoch-order hashes were verified. We scored the training and validation partitions with dropout disabled after every epoch.

For each seed and rate, the earliest minimum validation loss chosen through epoch 12 and through epoch 40 came from the same run. The highest mean validation accuracy across seeds chose one rate per architecture and window, with lower rates breaking ties. Test scoring began after those choices were frozen.

The 33 runs and 1,320 epochs took 12.37 minutes on an NVIDIA GeForce RTX 3070 Laptop GPU (8 GiB), including scoring and checkpoint writes. Training used deterministic FP32 operations with TF32 disabled. The recorded stack used PyTorch 2.5.1+cu124 and CUDA 12.4.

<!-- pagebreak -->

## 3. Results

All configurations used three matched seeds. Each reported accuracy is the mean with the sample standard deviation in percentage points. The last two columns report mean paired test differences against zero dropout within the same architecture and checkpoint window.

| Architecture | Dropout | 12 mean ± SD | 40 mean ± SD | Δ vs 0%, 12 | Δ vs 0%, 40 |
| --- | --- | --- | --- | --- | --- |
| Original MLP | 0% | 97.58% ± 0.07 | 97.58% ± 0.07 | Ref. | Ref. |
| Original MLP | 20% | 98.01% ± 0.05 | 98.03% ± 0.07 | +0.43 | +0.45 |
| Original MLP | 50% | 97.67% ± 0.12 | 98.12% ± 0.08 | +0.09 | +0.53 |
| Wider MLP | 0% | 97.99% ± 0.23 | 97.99% ± 0.23 | Ref. | Ref. |
| Wider MLP | 10% | 98.03% ± 0.43 | 98.03% ± 0.43 | +0.04 | +0.04 |
| Wider MLP | 20% | 98.15% ± 0.16 | 98.15% ± 0.16 | +0.16 | +0.16 |
| Wider MLP | 35% | 98.18% ± 0.11 | 98.18% ± 0.11 | +0.20 | +0.20 |
| Wider MLP | 50% | 98.28% ± 0.10 | 98.28% ± 0.10 | +0.29 | +0.29 |
| Wider MLP | 65% | 98.11% ± 0.05 | 98.34% ± 0.20 | +0.12 | +0.36 |
| Small CNN | 0% | 98.83% ± 0.05 | 98.94% ± 0.10 | Ref. | Ref. |
| Small CNN | 20% | 99.00% ± 0.08 | 99.11% ± 0.06 | +0.17 | +0.16 |

![Official test accuracy means at both horizons, with sample standard deviation error bars.](../evidence/figures/test_accuracy.png)

**Figure 1.** Test accuracy for the eleven configurations. Circles mark the 12-epoch window and diamonds mark the 40-epoch window. Error bars show variation across training seeds.

<!-- pagebreak -->

## 4. What changed with more training

The table lists the validation-selected rate at each horizon, followed by its held-out mean test accuracy. The preferred setting depended on both architecture and budget for the two MLPs.

| Architecture | Through epoch 12 | Through epoch 40 |
| --- | --- | --- |
| Original MLP | 20% / 98.01% | 50% / 98.12% |
| Wider MLP | 50% / 98.28% | 65% / 98.34% |
| Small CNN | 20% / 99.00% | 20% / 99.11% |

For the original MLP, the 50% setting improved from 97.67% to 98.12% (+0.44 percentage points). The earliest loss minima at that rate moved from epochs 12, 12, 10 to 31, 30, 39 in seed order. By comparison, all zero-dropout minima occurred within the 12-epoch window. Continued fitting lowered the training loss of the unregularized model while its validation loss rose after its minimum.

![Mean original-MLP training and validation loss at 0% and 50% dropout.](../evidence/figures/original_curves.png)

**Figure 2.** Original MLP learning curves. Solid lines show mean validation loss and the shaded area shows one sample standard deviation. Dashed lines show mean training loss measured with dropout disabled. The vertical dotted line marks epoch 12.

The wider MLP selected 50% in the shorter window and 65% in the longer one. Its 65% setting gained +0.23 points when allowed a longer selection window. The CNN selected 20% at both horizons. Across architectures, a longer window sometimes retained the same checkpoint, so unchanged test accuracy is expected in those rows.

<!-- pagebreak -->

## 5. Error analysis

For seed 11, we compared the frozen CNN at 20% dropout (epoch 11) to the zero-dropout CNN (epoch 14) on the same 10,000 test images. The dropout checkpoint corrected 45 baseline errors and introduced 38. Both models missed 58 images. In this paired example the total error count changed from 103 to 96.

![Confusion matrices for the paired CNNs with 0% and 20% dropout.](../evidence/figures/confusion.png)

**Figure 3.** Seed 11, official test images. Cells on the diagonal show correct counts. The shared off-diagonal color scale shows the number of confusions for each true and predicted digit.

The sample at test index 340 was labeled 5. The baseline predicted 3, and the model with dropout predicted 5. Examples illustrate the changes seen in the confusion matrix. They describe a single seed and cannot establish which visual features the model used.

![Examples of corrected errors, new errors, and shared errors.](../evidence/figures/mistakes.png)

**Figure 4.** The first two available test indices in each disagreement category. Arrows point from the baseline prediction to the dropout-model prediction.

<!-- pagebreak -->

## 6. Discussion and limitations

The validation-preferred rate differed by architecture and horizon within this experiment. The two MLPs selected higher rates when given more epochs. For the CNN the preferred rate held steady, and it reached the highest test accuracy among the three selected configurations. Rates above 20% were outside the CNN grid. The observed preferences are conditional on the tested rates, architecture, optimizer, split, and checkpoint rule. Architecture comparisons also change the placement of dropout, so they cannot isolate the effect of network structure alone.

Three matched seeds reveal variation under the chosen protocol. Their sample standard deviation describes training-run variability on the same validation and test examples. The results do not estimate variability across data splits or datasets. Small percentage-point differences deserve particular caution given the seed count, and performance on MNIST does not establish accuracy on arbitrary photos or handwritten input captured in a browser.

## Reproducibility

The repository includes training and evaluation code, recorded split fingerprints, per-epoch histories, paired run statistics, official-test confusion counts, and the selected demo checkpoint. The demo uses the seed-11 CNN with 20% dropout selected at epoch 11. It executes the exported layers in JavaScript. The predicted labels agreed with PyTorch on all 10 fixed MNIST samples.

## References

[1] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov. [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html). Journal of Machine Learning Research 15, 1929–1958 (2014).

[2] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791). Proceedings of the IEEE 86(11), 2278–2324 (1998).

[3] Y. LeCun, C. Cortes, and C. J. C. Burges. MNIST handwritten digits. Accessed through [Torchvision’s MNIST loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).

[4] D. P. Kingma and J. Ba. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). International Conference on Learning Representations (2015).

The experiment uses Python, PyTorch, Torchvision, NumPy, scikit-learn, Pillow, and Matplotlib. The PDF is generated with ReportLab.
