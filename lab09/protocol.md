# Benchmark Protocol

This protocol was written before the measurements. It follows the
benchmark components of Chapter 12.4.

## Task and workload

- **Task:** Classify Fashion-MNIST images into 10 classes.
- **Main workload:** Single-sample inference on CPU (batch size 1).
- **Input:** Images from the official test set, normalized as in Lab 7.
  Loading and normalization are not included in the timing.
- **Model:** The baseline CNN from Lab 7 with 1,025,866 parameters
  (float32), and its ONNX export from Lab 8.

## Metrics

- **Latency:** p50, p95 and p99 in milliseconds.
- **Throughput:** Images per second, batch size divided by the median
  batch time.
- **Thread speedup:** Median time with 1 thread divided by median time
  with n threads.
- **Compute and memory:** FLOP/s = `2 * n^3 / time` for matrix
  multiplication and bytes/s = `3 * 4 * N / time` for element-wise add.
- **Energy and carbon:** CodeCarbon estimates in kWh and kg CO2eq.

## System

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 7 255H, 16 cores, 16 threads |
| Memory | 16 GB LPDDR5X, 7467 MT/s |
| Operating system | Windows 11 Home |
| Python / PyTorch | 3.11.8 / 2.3.1 (CPU) |
| ONNX Runtime | 1.18.0 (CPUExecutionProvider) |
| Default threads | 16 |

All package versions are in `results/versions.txt`.

## Run rules

- **Seed:** 42 for Python, NumPy and PyTorch.
- **Warm-up:** 10 runs, not included in the results.
- **Repetitions:** 100 timed runs per configuration.
- **Timer:** `time.perf_counter()` around the inference call only.
- **Cold start:** Measured separately in new processes, because warm-up
  hides it.
- **Threads:** The default setting, except in the thread experiment.

## Controlled conditions

- The laptop is plugged in and stays in the same power mode (Silent).
- Browser, music and video apps are closed.
- The laptop is not used during a measurement.
- Only one benchmark runs at a time.

## Decision rules

- **Batch size:** Throughput has stopped improving when a larger batch
  adds less than 10%.
- **Runtime comparison:** PyTorch and ONNX Runtime are measured in
  alternating order in 10 rounds. The difference is accepted only if the
  slowest round of the faster runtime is still faster than the fastest
  round of the slower runtime.
- All results are reported, including unexpected ones.

## Known limitations

- With 100 runs, p99 depends on only one or two values.
- One laptop is tested, and background tasks of Windows cannot be
  removed completely.
- Silent mode limits CPU power, so results may be below the CPU's peak.