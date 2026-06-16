import torch
from torch.utils.data import DataLoader

from pcgota.config import load_config
from pcgota.data.collate import collate
from pcgota.data.synthetic import SyntheticPDEDataset
from pcgota.models.pcgota import PCGOTALite
from pcgota.tta import clone_for_tta


def test_tta_freezes_backbone_and_does_not_mutate_original() -> None:
    cfg = load_config(["data=synthetic_burgers", "model=pcgota_lite"])
    model = PCGOTALite(cfg)
    batch = next(iter(DataLoader(SyntheticPDEDataset(cfg["data"]), batch_size=2, collate_fn=collate)))
    _ = model(batch)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    tta_model = clone_for_tta(model)
    assert any(param.requires_grad for name, param in tta_model.named_parameters() if "residual_adapter" in name)
    assert not any(param.requires_grad for name, param in tta_model.named_parameters() if "residual_adapter" not in name)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])
