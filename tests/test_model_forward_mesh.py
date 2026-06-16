import torch

from pcgota.config import load_config
from pcgota.data.base import MeshBatch
from pcgota.models.pcgota import PCGOTAMesh


def test_pcgota_mesh_forward_shape() -> None:
    cfg = load_config(["data=airfrans_aoa", "model=pcgota_mesh"])
    n = 8
    pos = torch.rand(n, 2)
    edge_index = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
    batch = MeshBatch(
        dataset_name="dummy",
        task_name="mesh",
        pos=pos,
        x_node=torch.rand(n, 7),
        edge_index=edge_index,
        edge_attr=torch.rand(n - 1, 3),
        batch=torch.zeros(n, dtype=torch.long),
        query_pos=pos,
        y=torch.rand(n, 4),
        query_batch=torch.zeros(n, dtype=torch.long),
        cond_numeric=torch.ones(1, 3),
        cond_mask=torch.ones(1, 3),
        cond_category={"dataset_id": torch.tensor([3])},
        case_id=["case"],
    )
    pred = PCGOTAMesh(cfg)(batch)
    assert pred.shape == batch.y.shape
