# Lab 10: Deployment and MLOps

## Goal

The goal of this lab is to serve a trained model as a REST service, test
it automatically, measure its speed under load, and detect when its
inputs change.

## Method

- **Model:** The Lab 7 baseline CNN, exported to ONNX in Lab 8 (test
  accuracy 0.9091, 4008.7 KB). It was chosen because Lab 9 measured the
  same file offline.
- **Service:** FastAPI with ONNX Runtime and one model thread. The model
  is loaded once at startup.
- **Tests:** pytest, run locally and with GitHub Actions on every push.
- **Load test:** Locust with 1, 10, 50 and 100 users for 20 seconds each,
  after a 5 second warm-up. The users send requests without waiting.
- **Conditions:** Laptop plugged in, Silent mode, chat and editor apps
  closed. The load test was run twice, because an incoming call opened
  WhatsApp during the first run. This report uses the second run. The p50
  values of the two runs differed by less than 2%.
- **System:** Intel Core Ultra 7 255H, 16 GB memory. Package versions are
  in `results/versions.txt`.

## Results

### Input and output

| | Format |
|---|---|
| Input | 28 x 28 grayscale image, float32, normalized with mean 0.2860 and standard deviation 0.3530 |
| Output | 10 class probabilities, predicted class, label and confidence |

### Service

| Request | Status | Answer |
|---|---:|---|
| `GET /health` | 200 | Status and model name |
| `POST /predict`, valid image | 200 | Sneaker, confidence 0.913 (correct) |
| `POST /predict`, 27 rows | 400 | image must have 28 rows with 28 values each |
| `POST /predict`, pixels 0-255 | 400 | normalized values must be between -0.8102 and 2.0227 |

### Tests and continuous integration

The 22 tests of this lab cover preprocessing, the API, monitoring and
accuracy. The regression test uses 1000 fixed test images. The accuracy
was 0.9200, and the threshold is 0.9091 - 0.02 = 0.8891. The accuracy is
higher than 0.9091 because this is a small sample of the test set.

- [Passing run](https://github.com/vistula-team-project-79842/machine-learning-coursework/actions/runs/52581217773)
  on `main`.
- [Failing run](https://github.com/vistula-team-project-79842/machine-learning-coursework/actions/runs/52582240526)
  on the branch `ci-failing-demo`. The threshold was raised to 0.9891 on
  purpose, so the regression test failed.

![Passing run](results/ci_passing.png)

![Failing run](results/ci_failing.png)

### Load test

| Users | Requests per second | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 622.8 | 1.50 | 1.95 | 2.50 | 0 |
| 10 | 966.1 | 9.66 | 13.09 | 21.19 | 0 |
| 50 | 995.9 | 47.62 | 64.22 | 73.99 | 0 |
| 100 | 785.6 | 121.37 | 142.93 | 154.84 | 0 |
| Lab 9 offline | - | 0.062 | 0.065 | 0.091 | - |

- **One user:** The p50 is about 24 times the offline p50. The model
  itself needs only 0.19 ms of the 1.50 ms. The rest is the work around
  it, such as HTTP, JSON, validation and logging.
- **More users:** The service reaches its limit at about 1000 requests
  per second. After that, more users mostly wait in a queue.
- **100 users:** Throughput was 21% lower than with 50 users, so the
  service was overloaded.
- **Comparison:** Lab 9 used the default number of threads and the
  service uses one, so the two model times are not fully comparable.

### Monitoring and drift

Every request to `/predict` is written to `logs/requests.jsonl` with the
time, input hash, prediction, confidence and latency. The drift check
compares the mean brightness of the last 300 valid requests with 5000
training images. It gives an alert if p < 0.01 in the KS test or if
PSI > 0.2.

| Inputs | KS p-value | PSI | Result |
|---|---:|---:|---|
| 300 normal test images | 0.343 | 0.045 | OK |
| 300 images shifted by +0.5 | 4.29e-66 | 3.069 | ALERT |

Both checks are saved in `logs/drift_checks.jsonl`.

### Retraining policy

The drift check should run once per day. Retraining starts if one of
these is true:

1. There is a drift alert on 3 days in a row.
2. The accuracy on newly labelled images is more than 5 percentage points
   below 0.9091, so below 0.8591.

Before retraining, the logged inputs are checked, because an alert can
also come from a broken client. A new model replaces the old one only if
all tests pass. The rule is implemented and tested in `monitoring.py`,
but the daily run is not automated yet.

### Hidden technical debt

1. **Preprocessing depends on the client.** Every client must normalize
   the image with the correct mean and standard deviation. An image with
   pixels from 0 to 1 is inside the allowed range, so the service accepts
   it without an error and the prediction can be wrong. A solution is to
   accept raw pixels and normalize them inside the service.
2. **Monitoring sees only brightness.** The images can change in other
   ways, such as rotation or new types of clothing, while the mean
   brightness stays the same. The service also gets no true labels, so an
   accuracy drop is not noticed automatically. A solution is to monitor
   the predicted classes and confidence too, and to label a small sample
   regularly.

### Project milestone

The baseline model of the individual project runs as a local prototype
with the same service code (`project/src/serve.py`). Its ONNX file has a
test accuracy of 0.9013 and a size of 81.2 KB. One more test for it runs
in GitHub Actions.

## Conclusions

1. The model itself is fast, so most of the time goes to the service
   around it (1.50 ms online vs. 0.062 ms offline).

2. The service handles about 1000 requests per second, though at 100
   users p50 jumps to 121 ms because requests pile up in the queue.

3. Tests catch bad changes before deployment, while drift checks flag
   input shifts later on.

## Limitations

The service and Locust ran on the same laptop and shared the CPU, so a
separate server could give different results. The service used one
process. The drift was simulated and not observed in real use. The
service runs only locally and has no login or encryption.