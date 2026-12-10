import torch

from slurm_lightning.data import CIFAR10DataModule
from slurm_lightning.model import LitClassifier


def test_forward_shape():
    m = LitClassifier(width=8)
    assert m(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_synthetic_datamodule_batches():
    dm = CIFAR10DataModule(synthetic=True, synthetic_size=64, batch_size=16, num_workers=0)
    dm.prepare_data(); dm.setup("fit")
    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (16, 3, 32, 32) and y.shape == (16,)
    assert len(dm.val_dataloader().dataset) == 16


def test_missing_dataset_has_helpful_error(tmp_path):
    dm = CIFAR10DataModule(data_dir=str(tmp_path))
    try: dm.prepare_data()
    except FileNotFoundError as e: assert "sl-download" in str(e)
    else: raise AssertionError("expected FileNotFoundError")
