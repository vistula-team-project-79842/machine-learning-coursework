# Lab 7: Compression: Pruning and Distillation

## Goal

The goal of this lab is to compress an oversized CNN with pruning and
knowledge distillation, and to check which methods only reduce storage
and which ones really reduce latency, compute and energy.

## Method

- **Environment:** Python 3.11.8 and PyTorch 2.3.1 on CPU. Package
  versions are in `results/versions.txt`.
- **Data:** Fashion-MNIST with 55,000 training, 5,000 validation and
  10,000 test images. All seeds are set to 42.
- **Baseline:** A CNN with two conv layers (32 and 64 filters) and two
  linear layers, 1,025,866 parameters, trained for 5 epochs with Adam
  (lr 0.001, batch 128).
- **Unstructured pruning:** Weights were ranked by absolute value and
  the smallest were set to zero at sparsity 0, 0.25, 0.5, 0.75, 0.9 and
  0.95. Global pruning ranks all weights together; layer-wise pruning
  removes the same fraction from every layer.
- **Structured pruning:** The filters with the smallest L2 norm were
  removed from both conv layers at 10%, 25% and 50%, and a smaller
  model was built from the remaining weights.
- **Fine-tuning:** 3 epochs with lr 0.0003. For unstructured pruning the
  mask was fixed, so removed weights stayed at zero. The model with
  sparsity 0 was fine-tuned too, as a fair reference.
- **Latency:** One image on CPU after a warm-up, median of 100 runs,
  repeated in 5 rounds over all models. The median round is reported.
- **Size:** Each model was saved to disk in dense format and in sparse
  CSR format (non-zero values and their positions).
- **Distillation:** The teacher is the baseline. The student is a CNN
  with 105,866 parameters. The loss is
  `alpha * CE + (1 - alpha) * T^2 * KL(student || teacher)` with T = 4
  and alpha = 0.5. The student was trained with and without the teacher
  for 5 epochs, with the same initial weights and data order.
- **Compute and energy:** MACs were counted with `thop`. Energy was
  estimated with `codecarbon` (CPU and RAM) over 3,000 images per run,
  median of 5 runs.

## Results

### Baseline

| Test accuracy | Parameters | Size (KB) | Latency (ms) |
|---:|---:|---:|---:|
| 0.9091 | 1,025,866 | 4,009.9 | 0.3587 |

This first latency was measured while other programs were running. The
later measurements, taken together under the same conditions, gave about
0.27 ms and are used for all comparisons.

### Accuracy against sparsity

Test accuracy before and after fine-tuning:

| Sparsity | Global before | Global after | Layer-wise before | Layer-wise after |
|---:|---:|---:|---:|---:|
| 0 | 0.9091 | 0.9220 | 0.9091 | 0.9220 |
| 0.25 | 0.9092 | 0.9249 | 0.8938 | 0.9251 |
| 0.5 | 0.9091 | 0.9253 | 0.7725 | 0.9258 |
| 0.75 | 0.9057 | 0.9257 | 0.4287 | 0.9131 |
| 0.9 | 0.8277 | 0.9243 | 0.2553 | 0.8707 |
| 0.95 | 0.7155 | 0.9160 | 0.1015 | 0.8248 |

| Filters removed | Parameters | Before | After |
|---:|---:|---:|---:|
| 10% | 928,456 | 0.8980 | 0.9224 |
| 25% | 766,826 | 0.8755 | 0.9232 |
| 50% | 510,090 | 0.8297 | 0.9203 |

![Pruning curves](results/pruning_curves.png)

The unpruned model also improved from 0.9091 to 0.9220 with the 3 extra
epochs. The pruned models should therefore be compared with 0.9220, and
the improvement over the baseline is not an effect of pruning.

Global pruning kept its accuracy up to 90% sparsity, while layer-wise
pruning dropped clearly from 90%. Most weights are in the first linear
layer, so global pruning can remove them there, while layer-wise pruning
also removes 90% of the small conv layers.

### Latency and storage

| Model | Latency (ms) | Dense (KB) | Sparse (KB) |
|---|---:|---:|---:|
| Baseline | 0.2697 | 4,010.4 | 8,019.6 |
| Global 0.5 | 0.3094 | 4,010.4 | 4,013.7 |
| Global 0.75 | 0.3180 | 4,010.4 | 2,010.9 |
| Global 0.9 | 0.3070 | 4,010.4 | 809.2 |
| Global 0.95 | 0.2932 | 4,010.4 | 408.5 |
| Layer-wise 0.9 | 0.2731 | 4,010.4 | 809.3 |
| Structured 10% | 0.2693 | 3,629.8 | 7,258.3 |
| Structured 25% | 0.2471 | 2,998.5 | 5,995.7 |
| Structured 50% | 0.1986 | 1,995.7 | 3,990.1 |

All models are in `results/pruned_latency_size.csv`.

**Storage:** The dense file does not shrink, because zeros are stored
like any other number. The sparse format also stores a position for each
value, so it is twice as large for an unpruned model, breaks even at
about 50% sparsity, and is about 10 times smaller at 95%.

**Latency:** The unstructured models took between 0.27 and 0.34 ms with
no trend across sparsity, so these differences are measurement noise.
Dense CPU kernels multiply every value in fixed blocks with vector
instructions and do not check for zeros, so the amount of work stays the
same. Skipping scattered zeros would need index lookups and irregular
memory access, which usually cost more than the saved multiplications
unless sparsity is very high. Removing whole filters makes the matrices
smaller, so the same fast kernels have less work: the model with 50% of
the filters removed was about 26% faster.

### Distillation

| Model | Test accuracy | Parameters | Size (KB) | Latency (ms) |
|---|---:|---:|---:|---:|
| Teacher | 0.9091 | 1,025,866 | 4,009.9 | 0.2594 |
| Student without teacher | 0.8995 | 105,866 | 416.2 | 0.1752 |
| Student with teacher | 0.8999 | 105,866 | 416.2 | 0.1680 |

The two students differ by only 4 of the 10,000 test images, so
distillation gave no measurable benefit here. A likely reason is that
the teacher is only about 1 point better than the plain student, so it
has little extra to teach. The students have the same architecture, so
their latency difference is noise.

### Summary by efficiency pillar

| Model | Accuracy | Data: images seen | Model: non-zero parameters | Model: size (KB) | Compute: MMACs | Compute: latency (ms) | Energy (mJ/image) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.9091 | 275,000 | 1,025,866 | 4,010.4 | 4.85 | 0.2662 | 13.14 |
| Fine-tuned, not pruned | 0.9220 | 440,000 | 1,025,866 | 4,010.4 | 4.85 | 0.2632 | 13.40 |
| Global 0.9 | 0.9243 | 440,000 | 102,970 | 809.2 | 4.85 | 0.2635 | 13.25 |
| Layer-wise 0.9 | 0.8707 | 440,000 | 102,970 | 809.3 | 4.85 | 0.2613 | 13.25 |
| Structured 50% | 0.9203 | 440,000 | 510,090 | 1,995.7 | 1.52 | 0.1937 | 10.05 |
| Student without teacher | 0.8995 | 275,000 | 105,866 | 416.2 | 1.12 | 0.1920 | 9.81 |
| Student with teacher | 0.8999 | 550,000 | 105,866 | 416.2 | 1.12 | 0.1947 | 9.88 |

Images seen counts every training pass, including the baseline before
pruning and the teacher before distillation. Size is the smaller of the
dense and sparse files.

## Conclusions

1. Global magnitude pruning removed 90% of the weights without losing
   accuracy after fine-tuning, but layer-wise pruning at the same
   sparsity fell to 0.8707, because it also damages the small conv
   layers.

2. Unstructured pruning saved storage only. Latency and energy improved
   only when the amount of computation was reduced: removing half of the
   filters made the model about 27% faster and used about 24% less
   estimated energy than the baseline, with 0.9203 accuracy.

3. The small student was about 10 times smaller than the teacher for
   about 1 point less accuracy, but distillation did not improve it in
   this experiment. I would choose global pruning when file size matters
   most, and structured pruning when speed and energy matter.

## Limitations

The results use one seed and short training, so small accuracy
differences are not reliable. `codecarbon` did not recognise this CPU
and assumed a constant 42.5 W, so the energy values are estimates that
mainly follow the running time. The MAC count of `thop` does not
subtract multiplications by zero.