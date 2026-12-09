import numpy as np
import pytest
import torch

from app.preprocessing import preprocess, postprocess, validate_shape, validate_range, PreprocessingError

# Hardcoded independently of app.preprocessing's own constants: this test must catch
# a wrong constant being committed there, so it cannot re-derive "expected" from the
# same module under test.
TRAINING_MEAN = 0.2860
TRAINING_STD = 0.3530


def make_grid(value=0.5):
    return [[value for _ in range(28)] for _ in range(28)]


def test_validate_shape_accepts_28x28():
    validate_shape(make_grid())  # should not raise


def test_validate_shape_rejects_wrong_row_count():
    bad = make_grid()[:27]
    with pytest.raises(PreprocessingError, match="rows"):
        validate_shape(bad)


def test_validate_shape_rejects_wrong_col_count():
    bad = make_grid()
    bad[0] = bad[0][:27]
    with pytest.raises(PreprocessingError, match="columns"):
        validate_shape(bad)


def test_validate_range_accepts_0_to_1():
    arr = np.array(make_grid(0.0))
    validate_range(arr)
    arr = np.array(make_grid(1.0))
    validate_range(arr)


def test_validate_range_rejects_negative():
    arr = np.array(make_grid(-0.1))
    with pytest.raises(PreprocessingError, match=r"\[0\.0, 1\.0\]"):
        validate_range(arr)


def test_validate_range_rejects_above_one():
    arr = np.array(make_grid(1.5))
    with pytest.raises(PreprocessingError):
        validate_range(arr)


def test_preprocess_applies_correct_normalization():
    pixels = make_grid(0.5)
    tensor = preprocess(pixels)
    assert tensor.shape == (1, 1, 28, 28)
    expected = (0.5 - TRAINING_MEAN) / TRAINING_STD
    assert torch.allclose(tensor, torch.full((1, 1, 28, 28), expected), atol=1e-5)


def test_preprocess_rejects_bad_shape():
    with pytest.raises(PreprocessingError):
        preprocess(make_grid()[:10])


def test_postprocess_probabilities_sum_to_one():
    logits = torch.randn(1, 10)
    result = postprocess(logits)
    assert len(result["probabilities"]) == 10
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
    assert 0 <= result["predicted_index"] <= 9
    assert 0.0 <= result["confidence"] <= 1.0
