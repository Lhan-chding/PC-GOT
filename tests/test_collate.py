import torch

from pcgota.data.base import MeshBatch
from pcgota.data.collate import mesh_collate


def _sample(n: int, case: str) -> MeshBatch:
    pos = torch.rand(n, 2)
    edge_index = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
    return MeshBatch(
        dataset_name="dummy",
        task_name="mesh",
        pos=pos,
        x_node=torch.rand(n, 3),
        edge_index=edge_index,
        edge_attr=torch.rand(n - 1, 3),
        batch=torch.zeros(n, dtype=torch.long),
        query_pos=pos,
        y=torch.rand(n, 2),
        query_batch=torch.zeros(n, dtype=torch.long),
        cond_numeric=torch.ones(2),
        cond_mask=torch.ones(2),
        cond_category={"dataset_id": torch.tensor(1)},
        case_id=[case],
    )


def test_variable_size_mesh_collate_aligns_queries() -> None:
    batch = mesh_collate([_sample(4, "a"), _sample(6, "b")])
    assert batch.pos.shape[0] == 10
    assert batch.query_pos.shape[0] == batch.y.shape[0] == 10
    assert batch.edge_index.max().item() < 10
    assert batch.cond_numeric.shape == (2, 2)
