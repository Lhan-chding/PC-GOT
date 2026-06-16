import pytest
from torch.utils.data import DataLoader

from pcgota.data.collate import collate

h5py = pytest.importorskip("h5py")
from pcgota.data.pdebench import PDEBenchDenseDataset


def test_pdebench_loader_reads_configured_h5_key(tmp_path) -> None:
    path = tmp_path / "dummy.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("u", data=[[[[0.0], [1.0], [2.0], [3.0]], [[1.0], [2.0], [3.0], [4.0]]]])
    cfg = {
        "root": str(tmp_path),
        "file_glob": "*.h5",
        "array_key": "u",
        "t_in": 1,
        "t_out": 1,
        "categorical": {"dataset_id": 1},
    }
    ds = PDEBenchDenseDataset(cfg)
    batch = next(iter(DataLoader(ds, batch_size=1, collate_fn=collate)))
    assert batch.x.shape == (1, 1, 1, 4)
    assert batch.y.shape == (1, 1, 1, 4)
