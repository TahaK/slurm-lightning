"""CIFAR-10 `LightningDataModule` that never needs internet on compute nodes.

Compute nodes on most clusters (TRUBA and UHeM included) cannot reach the internet, so the
dataset is downloaded **once on the login node** with `sl-download` (or
`python -m slurm_lightning.data`) and jobs only read it. `synthetic=True` swaps in random
images of the same shape, which is what the tests and the CPU smoke config use.
"""
import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from lightning.pytorch import LightningDataModule

__all__ = ["CIFAR10DataModule", "download_cifar10", "default_data_dir"]

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
_CIFAR_DIR = "cifar-10-batches-py"


def default_data_dir() -> str:
    "`$SL_DATA_DIR` if set, else `./data`."
    return os.environ.get("SL_DATA_DIR", "data")


def download_cifar10(data_dir: str | os.PathLike) -> Path:
    "Download CIFAR-10 (about 170 MB) into `data_dir`. Run this on a login node, not in a job."
    datasets.CIFAR10(data_dir, train=True, download=True)
    datasets.CIFAR10(data_dir, train=False, download=True)
    return Path(data_dir) / _CIFAR_DIR


class CIFAR10DataModule(LightningDataModule):
    "CIFAR-10 (or a synthetic stand-in) with standard augmentation."

    def __init__(self, data_dir: str | None = None, batch_size: int = 128, num_workers: int = 4,
                 synthetic: bool = False, synthetic_size: int = 512):
        super().__init__()
        self.save_hyperparameters()
        self.data_dir = data_dir or default_data_dir()
        norm = transforms.Normalize(MEAN, STD)
        self.train_tfm = transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
        self.val_tfm = transforms.Compose([transforms.ToTensor(), norm])

    def prepare_data(self):
        # Lightning calls this on local rank 0 of every node. We only *check* here: downloading
        # from a compute node would hang or fail on clusters without internet.
        if self.hparams.synthetic: return
        if not (Path(self.data_dir) / _CIFAR_DIR).is_dir():
            raise FileNotFoundError(
                f"CIFAR-10 not found under {self.data_dir!r}. Download it once on the login node with "
                f"`sl-download --data-dir {self.data_dir}` (compute nodes usually have no internet).")

    def setup(self, stage: str | None = None):
        if self.hparams.synthetic:
            n = self.hparams.synthetic_size
            self.train_ds = datasets.FakeData(n, (3, 32, 32), 10, self.train_tfm, random_offset=0)
            self.val_ds = datasets.FakeData(max(n // 4, 1), (3, 32, 32), 10, self.val_tfm, random_offset=n)
        else:
            self.train_ds = datasets.CIFAR10(self.data_dir, train=True, transform=self.train_tfm)
            self.val_ds = datasets.CIFAR10(self.data_dir, train=False, transform=self.val_tfm)

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        # Under DDP, Lightning swaps in a DistributedSampler automatically, so each rank
        # sees a different 1/world_size shard; `shuffle` is passed on to that sampler.
        nw = self.hparams.num_workers
        return DataLoader(ds, batch_size=self.hparams.batch_size, shuffle=shuffle, num_workers=nw,
                          pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)

    def train_dataloader(self): return self._loader(self.train_ds, shuffle=True)
    def val_dataloader(self): return self._loader(self.val_ds, shuffle=False)


def main(argv=None):
    "CLI: `sl-download --data-dir /arf/scratch/$USER/data`."
    p = argparse.ArgumentParser(description=download_cifar10.__doc__)
    p.add_argument("--data-dir", default=default_data_dir())
    path = download_cifar10(p.parse_args(argv).data_dir)
    print(f"CIFAR-10 ready at {path}")


if __name__ == "__main__": main()
