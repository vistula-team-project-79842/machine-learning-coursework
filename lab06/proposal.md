# Individual Project Proposal

- **Student:** Mehmet Can Arıtürk
- **Student ID:** 79842
- **Course:** Machine Learning [CYI5SE039CY], Group 11, Vistula University

## Problem
Recognising the type of a clothing item from a small grayscale photo, running
directly on a phone or a low-power edge device with no server. A shop or
second-hand app could use it to suggest a category automatically when a user
uploads an item. On-device inference keeps photos private and works offline,
but the model must be small and fast.

## Dataset
**Fashion-MNIST** (Zalando Research). It has 70,000 grayscale images of
28×28 pixels in 10 balanced classes (60,000 train, 10,000 test). It is public
under the MIT licence and loads directly with `torchvision.datasets.FashionMNIST`.
I split 5,000 training images off as a validation set, with seed 42.

## Baseline
The best CNN from Lab 3 (two conv blocks + one linear layer), trained with the
Lab 6 YAML/MLflow pipeline: 20,490 parameters, about 82 KB, and about 0.18 ms
per image on a laptop CPU. It reaches 0.894 test accuracy after 5 epochs and
0.901 with a cosine schedule after 10 epochs.

## Success metric
**Test accuracy** on the 10,000 official test images. Target: at least
**0.91**, with the final optimised model losing at most **1 percentage point**
against its own full-precision version.

## Deployment constraints
- **Latency ≤ 50 ms** for one image on CPU (median of 100 runs after warm-up).
- **Model size ≤ 5 MB** on disk.

## Planned optimisation: quantization
1. Improve the baseline within the budget (for example, wider conv layers,
   a third conv block, dropout and a learning-rate schedule).
2. Apply **post-training int8 quantization** in PyTorch and compare size,
   latency and accuracy against the float32 model.
3. If accuracy drops by more than 1 point, use **quantization-aware training**.

## Deliverables
Code, data card and model card in `project/`, plus a results table that
compares float32 and int8 models on accuracy, size and latency.