import numpy as np

from monitoring import check_drift, should_retrain

REFERENCE = np.load("lab10/model/reference_means.npy")


def test_training_data_gives_no_alert():
    assert not check_drift(REFERENCE, REFERENCE[::10])["alert"]


def test_shifted_data_gives_alert():
    result = check_drift(REFERENCE, REFERENCE[::10] + 0.5)
    assert result["alert"]
    assert result["p_value"] < 0.01 and result["psi"] > 0.2


def test_retraining_policy():
    assert should_retrain([False, True, True, True], 0.90, 0.91)
    assert not should_retrain([True, True, False, True], 0.90, 0.91)
    assert not should_retrain([True, True], 0.90, 0.91)
    assert should_retrain([False], 0.85, 0.91)