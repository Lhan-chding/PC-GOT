from pathlib import Path

from pcgota.train import main


def test_train_smoke_five_steps(tmp_path) -> None:
    run_root = str(tmp_path / "runs").replace("\\", "/")
    main(
        [
            "experiment=smoke_synthetic",
            "trainer=debug",
            "data.num_samples=16",
            "data.batch_size=4",
            "data.nx=16",
            "trainer.max_steps=5",
            "trainer.val_every=5",
            "trainer.save_every=5",
            f"run_root={run_root}",
        ]
    )
    assert list((Path(run_root)).glob("*/checkpoints/last.pt"))
