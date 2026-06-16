import torch
from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data.collate import collate
from pcgota.data.synthetic import SyntheticPDEDataset


def test_synthetic_dataset_length_shape_and_seed(tmp_path) -> None:
    root = str(tmp_path / "synthetic").replace("\\", "/")
    cfg = load_config(["data=synthetic_burgers", "data.num_samples=8", "data.nx=16", f"data.root={root}"])
    ds1 = SyntheticPDEDataset(cfg["data"], seed=123)
    ds2 = SyntheticPDEDataset(cfg["data"], seed=123)
    assert len(ds1) == 8
    assert torch.equal(ds1[0].x, ds2[0].x)
    batch = next(iter(DataLoader(ds1, batch_size=4, collate_fn=collate)))
    assert batch.x.shape == (4, 1, 1, 16)
    assert batch.y.shape == (4, 1, 1, 16)
    assert batch.cond_numeric.shape == (4, 3)
