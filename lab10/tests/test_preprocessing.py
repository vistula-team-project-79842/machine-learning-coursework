import numpy as np
import pytest

from preprocessing import normalize, softmax, validate_image, value_range

MEAN, STD = 0.2860, 0.3530


def test_normalize_uses_mean_and_std():
    result = normalize(np.array([[0, 255]], dtype=np.uint8), MEAN, STD)
    assert result.dtype == np.float32
    assert result[0] == pytest.approx([-0.8102, 2.0227], abs=1e-4)


def test_valid_image_is_float32():
    image = validate_image(np.zeros((28, 28)).tolist(), MEAN, STD)
    assert image.shape == (28, 28)
    assert image.dtype == np.float32


def test_limits_of_the_range_are_accepted():
    for value in value_range(MEAN, STD):
        validate_image(np.full((28, 28), value).tolist(), MEAN, STD)


@pytest.mark.parametrize("shape", [(27, 28), (28, 27), (0, 0)])
def test_wrong_shape_is_rejected(shape):
    with pytest.raises(ValueError, match="28 rows"):
        validate_image(np.zeros(shape).tolist(), MEAN, STD)


@pytest.mark.parametrize("value", [-1.0, 255.0])
def test_wrong_range_is_rejected(value):
    with pytest.raises(ValueError, match="between"):
        validate_image(np.full((28, 28), value).tolist(), MEAN, STD)


def test_nan_is_rejected():
    with pytest.raises(ValueError, match="NaN"):
        validate_image(np.full((28, 28), np.nan).tolist(), MEAN, STD)


def test_softmax_sums_to_one():
    result = softmax(np.array([1.0, 2.0, 1000.0]))
    assert result.sum() == pytest.approx(1)
    assert result.argmax() == 2