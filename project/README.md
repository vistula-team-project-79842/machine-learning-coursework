# Individual Project: On-device Clothing Classifier

**Student:** Mehmet Can Arıtürk (79842)

The project classifies clothing images into 10 classes with a model small
and fast enough for a phone or edge device. The full plan is in
`lab06/proposal.md`.

## Targets

- Test accuracy of at least 0.91
- Latency of at most 50 ms per image on CPU
- Model size of at most 5 MB
- Planned optimisation: quantization

## Milestone 1: data pipeline and baseline

| Metric | Baseline | Target |
|---|---:|---:|
| Test accuracy | 0.9013 | 0.91 |
| Validation accuracy | 0.9188 | - |
| Latency (ms) | 0.16 | 50 |
| Size (KB) | 82.6 | 5,120 |
| Parameters | 20,490 | - |

The baseline meets the latency and size limits, but not the accuracy
target yet. It leaves a lot of room to use a larger model before
quantization.

## How to run

From the repository root:

```powershell
python project/src/data_pipeline.py
python project/src/train_baseline.py
```

- `data_pipeline.py` downloads, validates, splits and hashes the data.
- `train_baseline.py` trains the CNN and writes `results/baseline.pt` and
  `results/metrics.json`.