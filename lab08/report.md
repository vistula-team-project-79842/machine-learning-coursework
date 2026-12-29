# Lab 8: Quantization and Export

## Goal

The goal of this lab is to quantize weights by hand, apply dynamic and
static quantization to the Lab 7 models, export the baseline to ONNX, and
decide which variant to deploy on Cloud, Edge, Mobile and TinyML.

## Method

- **Environment:** Python 3.11.8, PyTorch 2.3.1 and ONNX Runtime 1.18.0
  on an Intel CPU. Package versions are in `results/versions.txt`.
- **Backend:** `fbgemm`, the PyTorch quantization backend for Intel/AMD.
- **Data and models:** Fashion-MNIST with seed 42. The models come from
  Lab 7: the baseline CNN (1,025,866 parameters), the model with 50% of
  its filters removed ("pruned") and the distilled student ("distilled").
- **Manual quantization:** The `conv2` weights of the baseline were
  quantized symmetrically with zero-point 0 and scale
  `max(abs(W)) / (2^(bits-1) - 1)`, which is `max(abs(W)) / 127` for
  8 bits, then mapped back. Per-tensor scaling uses one scale for all
  weights; per-channel scaling uses one scale per output filter.
- **Dynamic quantization:** The two linear layers were stored as int8.
  Activations are quantized while the model runs.
- **Static quantization:** All layers were converted to int8. Activation
  ranges were calibrated on 500 random training images.
- **ONNX:** The baseline was exported with `torch.onnx.export`
  (opset 17). Outputs were compared on all 10,000 test images.
- **Latency:** One image, warm-up, median of 100 runs, repeated in 5
  rounds; the median round is reported. I measured with the default 16
  threads and with 1 thread, because the results were different.

## Results

### Manual quantization

| Bits | Per-tensor MSE | Per-channel MSE | Zeros, per-tensor | Zeros, per-channel |
|---:|---:|---:|---:|---:|
| 8 | 8.596e-07 | 3.122e-07 | 1.9% | 1.2% |
| 4 | 2.863e-04 | 1.008e-04 | 34.0% | 20.1% |
| 2 | 4.457e-03 | 3.315e-03 | 99.1% | 91.3% |

Going from 8 to 4 bits increased the per-tensor error about 330 times.
With 2 bits only three values are left (-1, 0 and 1 times the scale), so
almost all weights became zero. Per-channel scaling had about 2.8 times
less error at 8 and 4 bits. With one scale for the whole tensor, the
largest weight decides the step size for every filter, which is too
coarse for filters with small weights.

### Dynamic quantization

| Model | Test accuracy | Size (KB) | Latency, 16 threads (ms) | Latency, 1 thread (ms) |
|---|---:|---:|---:|---:|
| Baseline | 0.9091 | 4,009.9 | 0.3185 | 0.3636 |
| Dynamic quantization | 0.9098 | 1,062.0 | 0.4687 | 0.3756 |

The model became 3.8 times smaller with the same accuracy, but not
faster. The conv layers still run in float32, and converting activations
at run time costs extra work.

### Static quantization

| Model | Test accuracy | Size (KB) | Latency, 16 threads (ms) | Latency, 1 thread (ms) |
|---|---:|---:|---:|---:|
| Baseline | 0.9091 | 4,009.9 | 0.2785 | 0.3773 |
| Static, real calibration images | 0.9109 | 1,019.4 | 0.4353 | 0.2837 |
| Static, darkened calibration images | 0.8810 | 1,019.4 | 0.4111 | 0.2833 |

Static quantization was about 25% faster than the baseline with 1 thread,
but slower with 16 threads. A likely reason is that the model is so small
that sharing the work between many threads costs more than it saves.

**Why calibration data must represent real data:** Calibration decides
which range of activation values the int8 numbers cover. To test this, I
also calibrated with the same 500 images at 25% brightness. The model
then expected only small values, so larger values from normal test images
were cut off at the top of the range, and accuracy fell from 0.9109 to
0.8810. The opposite problem is also possible: a range that is too wide
wastes the few int8 levels.

### ONNX export

| Runtime | Test accuracy | Latency, default threads (ms) | Latency, 1 thread (ms) |
|---|---:|---:|---:|
| PyTorch | 0.9091 | 0.4675 | 0.4417 |
| ONNX Runtime | 0.9091 | 0.0664 | 0.1549 |

The largest output difference was 9.54e-06, below the required 1e-4. The
same model ran about 7 times faster in ONNX Runtime with default threads
and about 2.9 times faster with 1 thread.

### Comparison of all variants

| Variant | Test accuracy | Size (KB) | Latency, 16 threads (ms) | Latency, 1 thread (ms) |
|---|---:|---:|---:|---:|
| Baseline | 0.9091 | 4,009.9 | 0.3171 | 0.3769 |
| Pruned | 0.9203 | 1,995.2 | 0.2431 | 0.1772 |
| Distilled | 0.8999 | 416.2 | 0.2181 | 0.1722 |
| Dynamic quant | 0.9098 | 1,062.0 | 0.4670 | 0.3935 |
| Static quant | 0.9109 | 1,019.4 | 0.5020 | 0.2969 |
| Pruned + quant | 0.9212 | 514.9 | 0.4194 | 0.2350 |
| Distilled + quant | 0.8992 | 115.4 | 0.3626 | 0.2124 |

![Accuracy against latency and size](results/variant_comparison.png)

The combined variants use static quantization. The pruned model also had
3 extra epochs of fine-tuning in Lab 7, so its higher accuracy is not
caused by pruning alone. Quantization made the pruned and distilled
models smaller but slower in PyTorch.

### Deployment choice

The latency and size limits are the budgets from Lab 1. Memory use was
not measured here.

| Platform | Limits | Choice | Reason |
|---|---|---|---|
| Cloud | 100 ms, 500 MB | Pruned | Size is not a problem; high accuracy and low latency |
| Edge | 50 ms, 50 MB | Pruned | Fits easily and is faster than the quantized version |
| Mobile | 20 ms, 10 MB | Pruned + quant | Highest accuracy at 515 KB, so the app stays small |
| TinyML | 10 ms, 100 KB | None fits | Distilled + quant is closest with 115 KB; a smaller student is needed |

### Project milestone

The project data pipeline, the trained baseline and `metrics.json` are in
`project/`. The baseline has 0.9013 test accuracy, 82.6 KB and 0.16 ms
latency. It meets the size and latency limits, but not yet the accuracy
target of 0.91.

## Conclusions

1. 8-bit quantization works well, but 2-bit does not. With 8 bits the
   model became about 4 times smaller and the accuracy did not really
   change. With 2 bits almost every weight became 0. Giving each filter
   its own scale made the error smaller.

2. A smaller model is not always a faster model. Dynamic quantization did
   not make it faster, and static quantization made it faster only with
   1 thread. The real speed-up came from ONNX Runtime.

3. When I calibrated with darker images, accuracy dropped by about 3
   points (from 0.9109 to 0.8810). I would choose pruning together with
   quantization because it gave the best balance of accuracy and size.
   However, no variant fit within the 100 KB TinyML limit, as the
   smallest model was 115 KB.

## Limitations

The results use one seed, so accuracy differences below about 0.5 points
are not reliable. Latency was measured on one laptop CPU and changed
between runs, so it does not show the real speed on phones or
microcontrollers. The quantized models were not tested in ONNX Runtime.