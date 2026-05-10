# Deep Learning Systems Analysis Report

**Project:** Image Classification on Fashion-MNIST with a Convolutional Neural Network
**Notebook:** `deep_learning.ipynb`
**Framework:** PyTorch 2.11 (CPU)

---

## 1. Report Overview

This project investigates a supervised image-classification problem on the Fashion-MNIST dataset using a Convolutional Neural Network (CNN) implemented in PyTorch, with a baseline compared against an otherwise-identical model that adds Dropout regularization (p = 0.3). Image classification underlies real-world systems from e-commerce product tagging to medical-imaging triage, and decisions like adding a regularizer can change *per-class* behavior even when aggregate accuracy is unchanged — which is what this experiment was designed to surface. The goal is correct implementation and honest interpretation, not maximum accuracy.

## 2. Dataset and Task Description

The Fashion-MNIST dataset is a public benchmark released by Zalando Research as a drop-in replacement for the original MNIST dataset of handwritten digits [1]. It contains 70,000 grayscale 28 × 28 images of clothing items partitioned into 60,000 training and 10,000 test examples across 10 balanced classes (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). The dataset is real (curated from Zalando product photographs), is not synthetic or AI-generated, has not been reused from any prior capstone project, and is appropriate for academic use.

For the experiment the training set was split deterministically (seed = 42) into 54,000 training and 6,000 validation examples. Inputs were converted to tensors and normalized using the dataset's standard mean (0.2860) and standard deviation (0.3530). The 10,000-image test set was held out and used only at the end of training. The dataset's relatively small image resolution and clean, centered samples make it a strong fit for a compact CNN, and the per-class balance (6,000 training images per class) means raw accuracy is a meaningful evaluation metric. **Reproducibility note.** The dataset is auto-downloaded by `torchvision.datasets.FashionMNIST(..., download=True)` on first run; no manual download is required. The full environment is captured in `requirements.txt` (generated via `pip freeze`); on Windows, long-path support should be enabled before reinstalling, since some transitive Jupyter assets exceed the default 260-character path limit.

![Sample training images](report_figures/samples.png)

*Figure 1. Representative training samples, one per class.*

## 3. Model Architecture and Design Decisions

The baseline architecture is a two-stage CNN: each stage is a pair of 3 × 3 convolutions with ReLU activations followed by 2 × 2 max-pooling, mapping the input from 1 × 28 × 28 to 32 × 14 × 14 to 64 × 7 × 7. A 128-unit fully-connected hidden layer with ReLU and a 10-unit linear output head produce the class logits. The total parameter count is 467,818 (≈ 4.7 × 10⁵), as printed by the notebook.

Several decisions are deliberate. Convolutional layers are appropriate because Fashion-MNIST inputs are images with strong spatial locality, and convolutions provide translation-equivariant feature extraction with weight sharing — properties that are foundational to modern computer-vision architectures [2]. ReLU activations are used throughout because their non-saturating positive half mitigates the vanishing-gradient problem associated with sigmoid/tanh and gives faster convergence in deep networks [3]. The training objective is multi-class cross-entropy loss, which is the maximum-likelihood objective for a softmax classifier and is the canonical choice for *k*-way classification [4]. The optimizer is mini-batch SGD with momentum 0.9, learning rate 0.01, and batch size 128 — a conservative, well-understood setup that lets us attribute experimental differences to the variable being changed rather than to optimizer behavior. Training was run for 8 epochs.

## 4. Experimental Comparison

The experimental configuration changes **exactly one** variable: regularization. The experimental model is structurally identical to the baseline except that dropout is inserted at three points: channel-wise dropout (`nn.Dropout2d`, p = 0.3) after each of the two max-pool stages, and standard element-wise dropout (`nn.Dropout`, p = 0.3) on the 128-unit hidden layer of the classifier head. Channel-wise dropout is the recommended form of dropout for convolutional feature maps because dropping individual elements within a feature map fails to break local spatial correlations [5]. Dataset, train/validation/test splits, batch size, optimizer (SGD with the same learning rate and momentum), epoch budget, and loss function are all held fixed, and the model weights are seeded identically (`torch.manual_seed(42)` immediately before each model is constructed). Mini-batch order during training is *not* identical between runs because `DataLoader(shuffle=True)` consumes the global RNG; this leaves a small amount of stochastic variation in the comparison, but every modeling decision other than the dropout layer is held constant. This satisfies the rubric requirement that the comparison differs in *exactly one* major aspect — here, the regularization-or-optimization-strategy category. Dropout was chosen because it is the canonical regularizer for CNN classifier heads and is well-justified theoretically as an approximation to ensembling thinned subnetworks [5].

## 5. Results and Interpretation

Training logs and final metrics from the executed notebook are summarized below.

| Metric | Baseline (no dropout) | Experimental (dropout p = 0.3) |
|---|---|---|
| Final train accuracy | 92.72 % | 90.05 % |
| Final validation accuracy | 91.12 % | 90.42 % |
| Final validation loss | 0.2362 | 0.2579 |
| Test accuracy | **90.81 %** | **90.19 %** |
| Test loss | 0.2521 | 0.2755 |

![Training and validation loss/accuracy curves](report_figures/curves.png)

*Figure 2. Per-epoch loss (left) and accuracy (right) for both models. Solid = training, dashed = validation.*

The results are interesting precisely because the headline test accuracy is essentially tied (a 0.62-point gap, well within run-to-run variance), but the *training behavior* is qualitatively different. The baseline shows the characteristic onset of overfitting: validation loss flattens around epoch 7 (0.2369) while training loss continues to fall (0.1958), opening a 1.6-point train/validation accuracy gap by epoch 8. The dropout model, in contrast, has training accuracy slightly *below* validation accuracy throughout — the canonical signature of an under-converged but properly regularized network [5]. With only 8 CPU epochs, the regularizer has clearly suppressed overfitting but has not yet had time to translate that into a generalization advantage on the test set.

The per-class accuracy table reveals the most concrete behavioral difference between the two models:

| Class | Baseline | Experimental | Δ |
|---|---|---|---|
| T-shirt/top | 0.820 | 0.819 | −0.001 |
| Trouser | 0.987 | 0.978 | −0.009 |
| Pullover | 0.851 | 0.791 | **−0.060** |
| Dress | 0.932 | 0.897 | −0.035 |
| Coat | 0.806 | 0.900 | **+0.094** |
| Sandal | 0.986 | 0.987 | +0.001 |
| Shirt | 0.799 | 0.738 | **−0.061** |
| Sneaker | 0.946 | 0.967 | +0.021 |
| Bag | 0.977 | 0.978 | +0.001 |
| Ankle boot | 0.977 | 0.964 | −0.013 |

Dropout gave the largest single-class improvement on **Coat (+9.4 points)**, the worst-performing class for the baseline, while simultaneously hurting **Shirt (−6.1)** and **Pullover (−6.0)** — its visually most-similar neighbors. This is a real, concrete example of how a regularizer can *redistribute* error mass between classes rather than uniformly lowering it: the regularized model commits less to the easily-confused upper-body categories and routes more borderline examples to "Coat." The confusion matrix below confirms this — most off-diagonal mass is concentrated in the Shirt/Pullover/Coat/T-shirt block, which is consistent with Fashion-MNIST being explicitly designed to be a more challenging visual benchmark than digit-MNIST [1].

![Confusion matrix — experimental model on the test set](report_figures/confusion.png)

*Figure 3. Confusion matrix for the experimental (dropout) model on the test set. The dense Shirt/Pullover/Coat/T-shirt sub-block is visible off-diagonal.*

![Misclassified examples from the experimental model](report_figures/misclassified.png)

*Figure 4. Eight randomly-sampled test misclassifications. Most are visually plausible confusions within the upper-body garment cluster.*

**In plain language.** The two models score almost the same overall (about 90 % correct on the test set). The difference shows up when you ask *which* items each model gets right. The plain model overfits a little — it is already memorizing training quirks by the last epoch. The dropout model is more cautious; it stops memorizing, but it also gets slightly fewer Shirt and Pullover examples right and many more Coat examples right. Same headline number, different behavior — which is exactly the kind of trade-off practitioners need to look at before shipping a model.

## 6. Limitations and Risks

**Compute budget.** Training was capped at 8 epochs on CPU. Dropout-regularized networks typically need more epochs to reach the same training-set fit because each effective subnetwork sees fewer updates [5]; the fact that the experimental model's training accuracy was still rising at epoch 8 strongly suggests that the test-accuracy gap would close (or invert) with more epochs. The reported numbers should therefore be read as a snapshot, not a steady-state comparison.

**Single seed.** Each configuration was trained once with a fixed seed (42). A 0.62-point test-accuracy gap is small relative to the epoch-to-epoch noise visible in the curves, so the precise sign of the gap may flip with another seed. A more rigorous comparison would average over multiple seeds.

**Dataset limitations.** Fashion-MNIST is small (28 × 28), grayscale, and pre-cropped. Performance on this dataset is not predictive of performance on full-resolution real-world product imagery, and absolute accuracy numbers should not be extrapolated to deployment scenarios.

**Architecture and metric scope.** Only one regularizer (dropout p = 0.3) was tested at one rate. Other regularization choices — weight decay, data augmentation, batch normalization — were not explored. The evaluation focuses on accuracy and per-class accuracy; calibration, robustness to distribution shift, and inference cost are not measured.

## 7. Ethical and Responsible Use

Even on a benign dataset like Fashion-MNIST, the experimental setup illustrates a responsibility risk worth naming: **non-uniform error redistribution under a "small" model change.** Switching from the baseline to the experimental model produces nearly identical aggregate accuracy but moves roughly six percentage points of accuracy from "Shirt"/"Pullover" to "Coat." If the same architectural pattern were used on a dataset where classes correlate with people, communities, or commercial outcomes, an aggregate-accuracy-only evaluation would hide a real shift in *who* the model fails on. This is a well-documented hazard in fairness research: aggregate metrics can mask large subgroup-level disparities, and intersectional or per-class disaggregated evaluation is necessary to detect them [6]. The mitigation here is the per-class table itself — and, in production settings, the responsibility to choose the disaggregation axis (class, demographic group, region, etc.) before reading the headline number.

## 8. Future Improvements

With more time and compute, the most informative next steps would be: (i) extending training to 30–50 epochs with a learning-rate schedule (cosine or step decay), so the dropout model has time to converge and the train/test gap stabilizes; (ii) running each configuration over 3–5 seeds and reporting mean ± standard deviation, which would let small differences be assessed for significance; (iii) adding orthogonal regularizers (data augmentation such as random crops/flips, weight decay) and reporting their independent and combined contributions; (iv) replacing the FC head with global average pooling and adding batch normalization, which together typically outperform a pure dropout solution on small image datasets [2]; and (v) extending the evaluation to include calibration (expected calibration error) and a per-class precision/recall breakdown rather than only accuracy, so the redistribution effect observed in §5 can be characterized more precisely.

## 9. References

[1] H. Xiao, K. Rasul, and R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms," *arXiv preprint*, arXiv:1708.07747, 2017.

[2] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA: MIT Press, 2016, ch. 9 ("Convolutional Networks").

[3] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks," in *Advances in Neural Information Processing Systems* (NeurIPS), 2012, pp. 1097–1105.

[4] PyTorch Contributors, "torch.nn.CrossEntropyLoss — PyTorch Documentation." [Online]. Available: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

[5] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting," *Journal of Machine Learning Research*, vol. 15, no. 56, pp. 1929–1958, 2014.

[6] J. Buolamwini and T. Gebru, "Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification," in *Proc. Conference on Fairness, Accountability, and Transparency (FAT*)*, 2018, pp. 77–91.
