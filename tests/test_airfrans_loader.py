import numpy as np
from torch.utils.data import DataLoader

from pcgota.data.airfrans import AirfRANSPointDataset
from pcgota.data.collate import collate


def test_airfrans_loader_npz_field_contract(tmp_path) -> None:
    arr = np.zeros((24, 12), dtype=np.float32)
    arr[:, 0] = np.linspace(-1, 1, 24)
    arr[:, 1] = np.linspace(0, 1, 24)
    arr[:, 2:4] = 1.0
    arr[:, 7:11] = np.random.default_rng(1).normal(size=(24, 4))
    arr[:3, 11] = 1.0
    np.savez(tmp_path / "case_0.npz", array=arr)
    ds = AirfRANSPointDataset(
        {"root": str(tmp_path), "task": "aoa", "max_points": 16, "knn_k": 4, "categorical": {"dataset_id": 3}},
        seed=7,
    )
    batch = next(iter(DataLoader(ds, batch_size=1, collate_fn=collate)))
    assert batch.x_node.shape[1] == 7
    assert batch.y.shape[1] == 4
    assert batch.edge_index.shape[0] == 2
