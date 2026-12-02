import pytest
import torch

from src.world.compact import CompactPopulationPredictor


def test_compact_irregular_schedule_and_checkpoint(tmp_path):
    values = torch.randn(5, 3, 4, generator=torch.Generator().manual_seed(3))
    durations = torch.arange(10, dtype=torch.float32).reshape(5, 2) + 1
    names = ["g1", "g2", "g3", "g4"]
    model = CompactPopulationPredictor.fit(values, durations, feature_names=names, rank=2, steps=2)
    pred = model.predict(values[:, 0], durations)
    assert pred.shape == (5, 2, 4)
    path = tmp_path / "nested" / "model.pt"
    model.save(path)
    copy = CompactPopulationPredictor.load(path)
    torch.testing.assert_close(copy.predict(values[:, 0], durations), pred, rtol=0, atol=0)
    with pytest.raises(ValueError, match="feature names"):
        copy.predict(values[:, 0], durations, feature_names=names[::-1])
    with pytest.raises(ValueError, match="phase"):
        copy.predict(values[:, 0], [1, 2, 3])


def test_compact_unphased_prediction_accepts_longer_schedule():
    values = torch.arange(60, dtype=torch.float32).reshape(5, 3, 4)
    model = CompactPopulationPredictor.fit(
        values, [1, 2], feature_names=list("abcd"), rank=2, steps=2, phase_means=False
    )
    pred = model.predict(values[0, 0], [1, 2, 3, 4])
    assert pred.shape == (1, 4, 4)
    with pytest.raises(ValueError, match="nonnegative"):
        model.predict(values[0, 0], [1, -2])
