import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

P_LIMIT = 0.01
PSI_LIMIT = 0.2
DRIFT_DAYS = 3
ACCURACY_DROP = 0.05


def recent_means(log_path, count):
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    return np.array([entry["input_mean"] for entry in entries if entry["status"] == 200][-count:])


def psi(reference, recent, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1]
    expected = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference)
    actual = np.bincount(np.searchsorted(edges, recent), minlength=bins) / len(recent)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def check_drift(reference, recent):
    test = ks_2samp(reference, recent)
    score = psi(reference, recent)
    return {
        "requests": len(recent),
        "ks_statistic": round(float(test.statistic), 4),
        "p_value": float(test.pvalue),
        "psi": round(score, 4),
        "alert": bool(test.pvalue < P_LIMIT or score > PSI_LIMIT),
    }


def should_retrain(daily_alerts, current_accuracy, reference_accuracy):
    drift = len(daily_alerts) >= DRIFT_DAYS and all(daily_alerts[-DRIFT_DAYS:])
    dropped = reference_accuracy - current_accuracy > ACCURACY_DROP
    return drift or dropped