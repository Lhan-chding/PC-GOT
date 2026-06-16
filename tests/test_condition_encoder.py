import torch

from pcgota.models.condition import ConditionEncoder


def test_condition_encoder_missing_category_is_finite() -> None:
    encoder = ConditionEncoder(condition_dim=16)
    out = encoder(
        torch.ones(3, 2),
        torch.ones(3, 2),
        {"dataset_id": torch.tensor([1, 2, 3])},
    )
    assert out.shape == (3, 16)
    assert torch.isfinite(out).all()
