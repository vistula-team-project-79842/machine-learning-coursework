import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

USERS = [1, 10, 50, 100]
WARMUP_SECONDS = 5
SECONDS = 20
HOST = "http://127.0.0.1:8010"
WORK = Path("data/lab10_load_test")
LOG = WORK / "requests.jsonl"


def wait_for_service():
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{HOST}/health", timeout=1)
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("the service did not start")


def run_locust(users, seconds):
    times_file = WORK / f"times_{users}.csv"
    subprocess.run(
        [
            sys.executable, "-W", "ignore", "-m", "locust", "-f", "lab10/src/locustfile.py",
            "--headless", "--host", HOST, "-u", str(users), "-r", str(users),
            "-t", f"{seconds}s", "--only-summary", "--loglevel", "ERROR",
        ],
        env={**os.environ, "TIMES_FILE": str(times_file)}, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False,
    )
    return pd.read_csv(times_file, names=["ms", "success"])


WORK.mkdir(parents=True, exist_ok=True)
LOG.unlink(missing_ok=True)
server = subprocess.Popen(
    [
        sys.executable, "-W", "ignore", "-m", "uvicorn", "service:app", "--app-dir", "lab10/src",
        "--port", "8010", "--log-level", "warning",
    ],
    env={**os.environ, "REQUEST_LOG": str(LOG)},
)
rows = []
try:
    wait_for_service()
    run_locust(1, WARMUP_SECONDS)
    for users in USERS:
        logged = len(LOG.read_text().splitlines())
        result = run_locust(users, SECONDS)
        entries = [json.loads(line) for line in LOG.read_text().splitlines()[logged:]]
        p50, p95, p99 = np.percentile(result["ms"], [50, 95, 99])
        rows.append({
            "users": users,
            "requests": len(result),
            "failures": int((~result["success"]).sum()),
            "requests_per_second": len(result) / SECONDS,
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "model_p50_ms": np.median([entry["model_ms"] for entry in entries if entry["status"] == 200]),
        })
        print(f"{users} users finished", flush=True)
finally:
    server.terminate()
    server.wait()

offline = pd.read_csv("lab09/results/runtime_comparison.csv", index_col="runtime").loc["ONNX Runtime"]
table = pd.DataFrame(rows)
table["p50_vs_lab9"] = table["p50_ms"] / offline["p50_ms"]
table.round(3).to_csv("lab10/results/load_test.csv", index=False)
print(table.round(2).to_string(index=False))
print(f"Lab 9 offline: p50={offline['p50_ms']} ms, p95={offline['p95_ms']} ms, p99={offline['p99_ms']} ms")