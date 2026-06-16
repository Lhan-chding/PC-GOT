from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data.collate import collate
from pcgota.data.synthetic import SyntheticPDEDataset
from pcgota.models.pcgota import PCGOTALite


def test_pcgota_lite_dense_forward_shape() -> None:
    cfg = load_config(["data=synthetic_burgers", "model=pcgota_lite", "data.num_samples=4", "data.nx=16"])
    batch = next(iter(DataLoader(SyntheticPDEDataset(cfg["data"]), batch_size=2, collate_fn=collate)))
    model = PCGOTALite(cfg)
    pred = model(batch)
    assert pred.shape == batch.y.shape
