import numpy as np
import pytest
from torch.utils.data import DataLoader

from pcgota.data.collate import collate

h5py = pytest.importorskip("h5py")
from pcgota.data.maxwellbench import MaxwellBenchFEMDataset


def test_maxwellbench_dummy_h5_schema(tmp_path) -> None:
    subset_dir = tmp_path / "Transformer_2D_UU"
    subset_dir.mkdir()
    path = subset_dir / "Data_0.h5"
    with h5py.File(path, "w") as h5:
        root = h5.create_group("Transformer_2D_UU")
        fields = root.create_group("Fields")
        fields.create_dataset(
            "Nodes",
            data=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, 1, 1]], dtype=np.float32),
        )
        fields.create_dataset("Nodes_connectivity", data=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64))
        fields.create_dataset("Body_elements", data=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64))
        fields.create_dataset("Body_areas", data=np.ones((2, 1), dtype=np.float32))
        physics = root.create_group("Physics")
        physics.create_dataset("realBx_elem", data=np.ones((2, 1), dtype=np.float32))
        physics.create_dataset("realBy_elem", data=np.ones((2, 1), dtype=np.float32) * 2)
    cfg = {
        "root": str(tmp_path),
        "train_subsets": ["Transformer_2D_UU"],
        "task": "transformer_2d_uu",
        "in_channels": 7,
        "categorical": {"dataset_id": 4},
    }
    ds = MaxwellBenchFEMDataset(cfg)
    batch = next(iter(DataLoader(ds, batch_size=1, collate_fn=collate)))
    assert batch.y.shape == (2, 4)
    assert batch.target_mask[:, :2].all()
    assert not batch.target_mask[:, 2:].any()
