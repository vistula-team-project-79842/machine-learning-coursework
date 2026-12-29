# Machine Learning Coursework

This repository contains my machine learning lab work.

## Environment

The labs use Python 3.11.8 and the packages listed in `requirements.txt`.
To install them in an activated virtual environment:

```powershell
python -m pip install -r requirements.txt
```

## Lab 1

Lab 1 compares Logistic Regression and Random Forest on the Breast
Cancer Wisconsin dataset. The report and results are in `lab01/`.

Run the scripts from the project root:

```powershell
python lab01/src/print_versions.py
python lab01/src/baseline.py
python lab01/src/measure_system.py
python lab01/src/measure_memory.py
```

## Lab 2

Lab 2 builds a two-hidden-layer neural network from scratch using the
digits dataset. The report and results are in `lab02/`.

Run the scripts from the project root:

```powershell
python lab02/src/prepare_data.py
python lab02/src/network.py
python lab02/src/gradient_check.py
python lab02/src/train.py
python lab02/src/plot_loss.py
python lab02/src/timing.py
```

## Lab 3

Lab 3 compares MLP, CNN and attention models on Fashion-MNIST.
The report and results are in `lab03/`.

Run the scripts from the project root:

```powershell
python lab03/src/data_setup.py
python lab03/src/check_models.py
python lab03/src/flop_check.py
python lab03/src/train.py
python lab03/src/latency.py
python lab03/src/plot_results.py
```


## Lab 4

Lab 4 builds a reproducible, leakage-free data pipeline for the UCI
Adult dataset. The report, data card and results are in `lab04/`.

Run the whole pipeline from the project root with one command:

```powershell
python lab04/src/run_pipeline.py
```


## Lab 5

Lab 5 builds a scalar automatic-differentiation engine, checks it
against PyTorch, and compares eager and traced execution.
The report and results are in `lab05/`.

Run the scripts from the project root:

```powershell
python lab05/src/engine.py
python lab05/src/gradient_check.py
python lab05/src/train_moons.py
python lab05/src/execution_modes.py
```


## Lab 6

Lab 6 turns the Lab 3 CNN into a YAML-driven training pipeline with
MLflow tracking and checkpoints, and studies profiling, workers, batch
size, optimizers, schedules, gradient accumulation and resume.
The report, results and individual project proposal are in `lab06/`.

Run the scripts from the project root:

```powershell
python lab06/src/train.py --config lab06/config.yaml
python lab06/src/profile_epoch.py
python lab06/src/workers_study.py
python lab06/src/batch_study.py
python lab06/src/optimizer_study.py
python lab06/src/accumulation_study.py
python lab06/src/resume_study.py
```



## Lab 7

Lab 7 compresses an oversized CNN on Fashion-MNIST with pruning and
knowledge distillation, and compares accuracy, size, latency, compute
and energy. The report and results are in `lab07/`.

Run the scripts from the project root, in this order:

```powershell
python lab07/src/train_baseline.py
python lab07/src/pruning.py
python lab07/src/plot_pruning.py
python lab07/src/measure_pruned.py
python lab07/src/distillation.py
python lab07/src/summary.py
```


## Lab 8

Lab 8 quantizes the Lab 7 models, exports the baseline to ONNX, and
compares the variants for different platforms. The report and results are
in `lab08/`. The scripts need the Lab 7 checkpoints, so run Lab 7 first.

Run the scripts from the project root:

```powershell
python lab08/src/manual_quantization.py
python lab08/src/dynamic_quantization.py
python lab08/src/static_quantization.py
python lab08/src/export_onnx.py
python lab08/src/compare_variants.py
```


## Lab 9

Lab 9 benchmarks the Lab 7 CNN: latency percentiles, batch size and
thread scaling, a roofline experiment, energy estimates, and PyTorch
against ONNX Runtime. The protocol, report and results are in `lab09/`.
The scripts need the Lab 7 checkpoint and the Lab 8 ONNX file, so run
those labs first.

Run the scripts from the project root:

```powershell
python lab09/src/single_latency.py
python lab09/src/batch_throughput.py
python lab09/src/thread_scaling.py
python lab09/src/roofline.py
python lab09/src/energy.py
python lab09/src/runtime_comparison.py
```


## Lab 10

Lab 10 serves the Lab 8 ONNX model with FastAPI and adds tests, GitHub
Actions, a load test and drift monitoring. The report and results are in
`lab10/`. The model file is included, so the service can be started
directly:

```powershell
python -m uvicorn service:app --app-dir lab10/src --port 8000
```

In a second terminal:

```powershell
python lab10/src/send_requests.py
python -m pytest lab10/tests project/tests -v
python lab10/src/load_test.py
python lab10/src/drift_demo.py
```


## Project

The individual project is an on-device clothing classifier. The code,
data card and baseline results are in `project/`.