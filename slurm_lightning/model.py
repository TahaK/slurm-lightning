"""A small CIFAR-10 CNN as a `LightningModule`.

The model is deliberately tiny: the point of this repo is the Slurm plumbing, not the accuracy.
"""
import torch
from torch import nn
from torch.nn import functional as F
from lightning.pytorch import LightningModule

__all__ = ["LitClassifier"]


def _block(c_in: int, c_out: int) -> nn.Sequential:
    "3x3 conv with stride 2, so every block halves the spatial size."
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU())


class LitClassifier(LightningModule):
    "A three-block CNN for 32x32 RGB images (B,3,32,32 -> B,num_classes)."

    def __init__(self, num_classes: int = 10, width: int = 32, lr: float = 1e-3, weight_decay: float = 0.0):
        super().__init__()
        self.save_hyperparameters()
        w = width
        self.net = nn.Sequential(
            _block(3, w), _block(w, 2 * w), _block(2 * w, 4 * w),  # 32 -> 16 -> 8 -> 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        # sync_dist=True averages the value over all DDP ranks before logging.
        self.log(f"{stage}/loss", loss, on_step=stage == "train", on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{stage}/acc", acc, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
