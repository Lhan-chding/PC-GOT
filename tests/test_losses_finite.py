import torch

from pcgota.losses.data_losses import relative_l2
from pcgota.losses.finite_diff import central_diff_1d


def test_finite_diff_and_masked_relative_l2_are_finite() -> None:
    values = torch.sin(torch.linspace(-1, 1, 16)).view(1, 16)
    grad = central_diff_1d(values)
    assert torch.isfinite(grad).all()
    pred = torch.ones(2, 1, 1, 4)
    target = torch.zeros_like(pred)
    mask = torch.ones_like(pred)
    loss = relative_l2(pred, target + 1.0, mask)
    assert torch.isfinite(loss)
