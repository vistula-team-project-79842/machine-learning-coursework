# Lab 9: Benchmarking and Acceleration Concepts

## Goal

The goal of this lab is to measure the speed of a Fashion-MNIST CNN with
a protocol written in advance, find what limits different workloads,
estimate energy and carbon, and compare PyTorch with ONNX Runtime fairly.

## Method

- **Protocol:** `protocol.md` was written and committed before the first
  measurement. It defines the workload, metrics, system, run rules and
  decision rules.
- **Model:** The Lab 7 baseline CNN (1,025,866 parameters, float32) and
  its ONNX export from Lab 8.
- **Timing:** 10 warm-up runs and 100 timed runs per configuration, seed
  42, laptop plugged in and in Silent mode.
- **Closed apps:** Browser, media, chat and editor apps were closed, and
  only a PowerShell window was open.
- **Repeated measurements:** All experiments were run three times. In the
  first two sets some apps were still open in the background, so this
  report uses only the third set. The first set is in the Git history.
- **System:** Intel Core Ultra 7 255H (16 cores, 16 threads), 16 GB
  memory, PyTorch 2.3.1, ONNX Runtime 1.18.0. Package versions are in
  `results/versions.txt`.
- **Additions to the protocol:** Thread scaling was also measured with
  batch size 128, and the roofline experiment was also measured with 14
  threads. The reasons are given below.

## Results

### Single-sample latency

| p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Maximum (ms) |
|---:|---:|---:|---:|---:|
| 0.252 | 0.424 | 0.610 | 0.281 | 0.656 |

![Latency histogram and cold start](results/single_latency.png)

The mean hides the slow runs: p99 is about 2.4 times p50.

**Cold start:** In 10 new processes, the first prediction took 2.74 ms
(median), about 11 times the warm p50. The second took only 0.33 ms. A
likely reason is that memory and threads are prepared during the first
call. This time does not include starting Python or loading the model.

### Throughput and batch size

| Batch size | Images per second | Gain | p50 per batch (ms) |
|---:|---:|---:|---:|
| 1 | 3,942 | - | 0.254 |
| 2 | 5,422 | 37.5% | 0.369 |
| 4 | 8,863 | 63.5% | 0.451 |
| 8 | 12,657 | 42.8% | 0.632 |
| 16 | 16,989 | 34.2% | 0.942 |
| 32 | 20,195 | 18.9% | 1.585 |
| 64 | 21,435 | 6.1% | 2.986 |
| 128 | 22,495 | 4.9% | 5.690 |

![Throughput against batch size](results/batch_throughput.png)

With the 10% rule from the protocol, throughput stops improving after
batch size 32. From 32 to 128 it grows by only 11%, while the time for
one batch becomes 3.6 times longer.

### Thread scaling

| Threads | Speedup, batch 1 | Speedup, batch 128 | Ideal |
|---:|---:|---:|---:|
| 1 | 1.00 | 1.00 | 1 |
| 2 | 1.06 | 1.89 | 2 |
| 4 | 0.89 | 3.29 | 4 |
| 8 | 1.04 | 4.69 | 8 |
| 16 | 1.33 | 4.95 | 16 |

![Speedup against ideal linear speedup](results/thread_scaling.png)

A single image is too little work to share, so more threads hardly help
and 4 threads were even slower. Batch size 128 was added to show a
larger workload. It is close to ideal with 2 threads, but gains only
about 6% from 8 to 16 threads. Possible reasons are that only 6 of the
16 cores are fast performance cores, that all cores share the memory,
and that Silent mode limits power. This experiment cannot separate them.

### Roofline experiment

**Published limits:**

- **Compute:** Intel lists 448 GFLOPS for this CPU in its
  [APP metrics](https://www.intel.com/content/www/us/en/content-details/874290/app-metrics-for-intel-microprocessors-intel-core-ultra-processors.html).
  I assumed this is for 64-bit numbers and doubled it to 896 GFLOP/s for
  float32.
- **Memory:** 7467 MT/s x 16 bytes = 119.5 GB/s, assuming a 128-bit
  memory bus.
- **Balance:** 896 / 119.5 = 7.5 FLOP per byte. Workloads above this
  value are compute-bound, and workloads below it are memory-bound.

| Workload | FLOP/byte | 16 threads | 14 threads | Class |
|---|---:|---:|---:|---|
| Matrix 128 | 21.3 | 72.6 GFLOP/s | 176.2 GFLOP/s | Compute-bound |
| Matrix 256 | 42.7 | 267.0 GFLOP/s | 401.8 GFLOP/s | Compute-bound |
| Matrix 512 | 85.3 | 821.7 GFLOP/s | 505.7 GFLOP/s | Compute-bound |
| Matrix 1024 | 170.7 | 934.2 GFLOP/s | 976.1 GFLOP/s | Compute-bound |
| Matrix 2048 | 341.3 | 86.5 GFLOP/s | 1017.1 GFLOP/s | Compute-bound |
| Element-wise add | 0.083 | 55.5 GB/s | 54.1 GB/s | Memory-bound |

![Roofline plot](results/roofline.png)

- **Small matrices** are far below the limit. Sizes 128 and 256 finish in
  less than 0.2 ms, so the cost of starting threads is probably large.
- **Matrix 2048 with 16 threads** was very slow and unstable (p50 199 ms,
  p95 644 ms). When all cores are used, one interrupted thread can make
  the others wait. I added 14 threads to test this, and the time fell to
  16.9 ms. This supports the explanation but does not prove it.
- **Above the limit:** Three results are up to 14% above 896 GFLOP/s. The
  published number is probably based on the 2.0 GHz base frequency, and
  the CPU can run faster than that. It is a reference, not a hard limit.
- **Element-wise add** does little compute per byte, so memory sets its
  speed. It reached about 46% of the published bandwidth.

### Energy and carbon

| Run | Time (s) | Energy (kWh) | Carbon (g CO2eq) | Energy per image (J) |
|---|---:|---:|---:|---:|
| Training, 5 epochs | 50.2 | 0.000674 | 0.427 | 0.0088 |
| Inference, 10,000 single images | 2.6 | 0.000035 | 0.022 | 0.0125 |

Training used about 19 times more energy than the inference run. After
about 194,000 single predictions, inference would use more energy than
this training run.

**These are estimates, not measurements:**

- CodeCarbon could not read the real CPU power. It assumed a constant
  42.5 W, so the energy mostly follows the running time.
- Carbon uses the average electricity mix of Poland (about 633 g/kWh),
  not the electricity used at that moment.
- Only CPU and memory are included. The GPU was not used by the model
  and is left out, as are the screen, disk and charger losses.

### PyTorch and ONNX Runtime

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Fastest round (ms) | Slowest round (ms) |
|---|---:|---:|---:|---:|---:|
| PyTorch | 0.257 | 0.333 | 0.473 | 0.236 | 0.263 |
| ONNX Runtime | 0.062 | 0.065 | 0.091 | 0.054 | 0.063 |

![Runtime comparison](results/runtime_comparison.png)

Both runtimes were measured in 10 rounds of 100 runs in alternating
order. ONNX Runtime was 4.2 times faster. Its slowest round (0.063 ms)
was faster than the fastest PyTorch round (0.236 ms), so **the difference
exceeds run-to-run variation**. The outputs differed by at most 1.91e-06.

The exact factor is less certain. It was 4.9, 4.6 and 4.2 in the three
sets of measurements, and about 7 in Lab 8. ONNX Runtime was clearly
faster every time.

## Conclusions

1. The average latency was 0.28 ms, though it misses the slow outliers.
   The p99 was 0.61 ms (about 2.4x p50), and the first run in a fresh
   process took 2.74 ms.

2. Bigger batches and more threads only helped up to a point. Throughput
   almost stopped going up after batch size 32, and 16 threads gave up
   to 5x speedup instead of 16x.

3. ONNX Runtime was about 4.2x faster than PyTorch, and I trust the gap
   since even its slowest round beat PyTorch's fastest one.

## Limitations

All results come from one laptop in Silent mode, so they do not describe
other devices. Background tasks of Windows could not be removed
completely. With 100 runs, p99 depends on only one or two values. The
published compute limit was converted to float32 by calculation.