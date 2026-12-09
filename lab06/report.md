# Lab 6: Training Pipelines and Project Proposal

## Goal

The goal of this lab is to turn the Lab 3 training code into a
reproducible pipeline driven by one YAML config, track experiments with
MLflow, find where training time goes, study how workers, batch size,
optimizers and schedules affect training, check gradient accumulation
and checkpoint resume, and write the individual project proposal.

## Method

- **Environment:** Python 3.11.8 and PyTorch 2.3.1 on CPU. Package
  versions are in `results/versions.txt`.
- **Model and data:** The best model from Lab 3, the CNN (two conv
  blocks and one linear layer, 20,490 parameters), on Fashion-MNIST.
  5,000 training images were split off as a validation set with seed 42.
- **Pipeline:** `src/train.py` reads every setting from `config.yaml`:
  seed, data, model, epochs, batch size, accumulation steps, optimizer,
  scheduler, checkpoint and MLflow settings. All seeds are set to 42 and
  the shuffle order of each epoch is fixed by the seed and the epoch
  number.
- **Checkpoints:** After every epoch the model, optimizer, scheduler,
  epoch, history and MLflow run id are saved, so a run can be resumed.
- **MLflow:** Each run logs its parameters, per-epoch metrics (losses,
  validation accuracy, learning rate, epoch time, throughput), the test
  accuracy, the history CSV, the config and the trained model. All 14
  runs of this lab are stored in `mlruns/`.
- **Profiling:** One training epoch (batch 128, `num_workers=0`) was
  profiled with `torch.profiler`, with each phase marked by
  `record_function`.
- **num_workers:** For 0, 1, 2, 4 and 8 workers, I timed data loading
  alone and a full training epoch: one warm-up, then the median of 5.
- **Batch size:** 32, 64, 128, 256 and 512, each trained for 5 epochs
  in its own process. Throughput is the median over the 5 epochs, and
  peak memory is the peak working set of that process.
- **Optimizers and schedules:** 10 epochs for every run. Adam
  (lr 0.001) with StepLR (step 5, gamma 0.1), CosineAnnealingLR and
  ReduceLROnPlateau (patience 1), and SGD with momentum 0.9 (lr 0.01)
  against Adam, both without a schedule.
- **Gradient accumulation:** Batch 64 with 4 accumulation steps against
  batch 256, 5 epochs each. The loss is divided by the number of steps,
  so both take one optimizer step per 256 samples.
- **Resume:** The baseline config was stopped after epoch 3, then
  resumed from the checkpoint, and compared with the uninterrupted
  baseline run.

## Results

### Baseline pipeline

5 epochs with Adam, batch 128: validation accuracy 0.8964 and
**test accuracy 0.8939**.

### Profile of one epoch

| Phase | CPU time (ms) | Share |
|---|---:|---:|
| Data loading | 4,694.0 | 28.8% |
| Forward pass | 1,304.4 | 8.0% |
| Backward pass | 9,789.8 | 60.0% |
| Optimizer step | 523.3 | 3.2% |

The single largest operation was `aten::convolution_backward`, with
about 55% of the CPU time (`results/profile_top_operations.txt`).

### num_workers

| num_workers | Loading only (samples/s) | Training (samples/s) |
|---:|---:|---:|
| 0 | 22,704 | 3,806 |
| 1 | 10,129 | 3,525 |
| 2 | 8,911 | 2,743 |
| 4 | 3,058 | 2,330 |
| 8 | 1,667 | 1,395 |

![num_workers study](results/workers_study.png)

### Batch size (5 epochs)

| Batch size | Throughput (samples/s) | Peak memory (MiB) | Test accuracy |
|---:|---:|---:|---:|
| 32 | 2,665 | 493.1 | 0.9027 |
| 64 | 3,532 | 490.2 | 0.8966 |
| 128 | 4,207 | 496.9 | 0.8939 |
| 256 | 4,862 | 524.2 | 0.8883 |
| 512 | 5,243 | 565.4 | 0.8676 |

### Optimizers and schedules (10 epochs)

| Run | Final train loss | Best val accuracy | Test accuracy |
|---|---:|---:|---:|
| Adam + StepLR | 0.2217 | 0.9052 | 0.9000 |
| Adam + CosineAnnealingLR | 0.2161 | 0.9064 | 0.9014 |
| Adam + ReduceLROnPlateau | 0.2101 | 0.9060 | 0.8951 |
| SGD + momentum | 0.2250 | 0.9002 | 0.8982 |
| Adam | 0.2101 | 0.9060 | 0.8951 |

ReduceLROnPlateau gave the same result as plain Adam because the
validation loss never got worse for two epochs in a row, so the
learning rate was never reduced.

![Optimizer and schedule study](results/optimizer_study.png)

### Gradient accumulation (5 epochs)

| Run | Final train loss | Final val loss | Test accuracy |
|---|---:|---:|---:|
| Batch 256 | 0.2926 | 0.3141 | 0.8883 |
| Batch 64 × 4 steps | 0.2926 | 0.3136 | 0.8889 |

![Gradient accumulation](results/accumulation_study.png)

### Resume after interruption

The run stopped after epoch 3 and continued from the checkpoint at
epoch 4. The largest difference from the uninterrupted run in training
loss, validation loss and validation accuracy was **0.00e+00**.

![Resume study](results/resume_study.png)

### Project proposal

The one-page proposal is in `proposal.md`: an on-device Fashion-MNIST
clothing classifier with test accuracy as the success metric, latency
≤ 50 ms and size ≤ 5 MB, and quantization as the planned optimization.

## Conclusions

1. The backward pass is the main cost of training this CNN (60% of the
   epoch, mostly convolution gradients). Data loading is the second
   largest part, but adding workers made training slower on this
   Windows machine: each worker is a new process that must load PyTorch
   and receive the data, and for small 28 × 28 images this costs more
   than it saves. `num_workers=0` was the fastest setting here.

2. Larger batches gave higher throughput (about 2× from 32 to 512) and
   only a little more memory, but lower accuracy after a fixed 5
   epochs, because there are fewer optimizer steps. Under the same
   10-epoch budget, Adam with a cosine schedule was the best setup, and
   SGD with momentum was close behind.

3. Gradient accumulation with batch 64 × 4 behaved like batch 256, with
   the same training loss and almost the same accuracy, so it can
   replace a large batch when memory is limited, at the cost of speed.
   Resuming from a checkpoint reproduced the uninterrupted run exactly,
   because the checkpoint stores the optimizer and scheduler state and
   the shuffle order is seeded per epoch.

## Limitations

All timings depend on this computer and its workload, and were measured
on CPU only. The batch-size and optimizer comparisons use one seed and
a short training budget, so small accuracy differences may not hold for
longer training or other seeds.