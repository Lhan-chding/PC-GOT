from __future__ import annotations

from pcgota.models.baselines.deeponet import DeepONetBaseline
from pcgota.models.baselines.fno import FNOBaseline
from pcgota.models.baselines.meshgraphnet import MeshGraphNetBaseline
from pcgota.models.pcgota import PCGOTALite, PCGOTAMesh


def build_model(cfg: dict):
    name = cfg["model"]["name"]
    if name == "pcgota_lite" or name == "pcgota_full":
        return PCGOTALite(cfg)
    if name == "pcgota_mesh":
        return PCGOTAMesh(cfg)
    if name == "fno_baseline":
        return FNOBaseline(cfg)
    if name == "deeponet_baseline":
        return DeepONetBaseline(cfg)
    if name == "meshgraphnet_baseline":
        return MeshGraphNetBaseline(cfg)
    raise KeyError(f"Unknown model: {name}")


__all__ = [
    "DeepONetBaseline",
    "FNOBaseline",
    "MeshGraphNetBaseline",
    "PCGOTALite",
    "PCGOTAMesh",
    "build_model",
]
