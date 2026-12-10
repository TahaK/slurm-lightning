"""Training entry point: `LightningCLI` plus one small callback that reports the Slurm layout.

Run `sl-train fit --config configs/default.yaml`, or the same thing with `python -m slurm_lightning.cli`.
Every Trainer, model and data argument can be overridden from the command line, e.g.
`--trainer.max_epochs=5 --data.batch_size=256`.
"""
import os
import socket

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.cli import LightningCLI

from slurm_lightning.data import CIFAR10DataModule
from slurm_lightning.model import LitClassifier

__all__ = ["SlurmInfo", "SlurmLightningCLI", "cli_main", "main"]


class SlurmInfo(Callback):
    "Print one line per rank describing where it runs, so you can confirm the layout from the job log."

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        env = trainer.strategy.cluster_environment
        dev = trainer.strategy.root_device
        print(f"[rank {trainer.global_rank}/{trainer.world_size}] host={socket.gethostname()} "
              f"node_rank={trainer.node_rank} local_rank={trainer.local_rank} device={dev} "
              f"env={type(env).__name__ if env else None} job={os.environ.get('SLURM_JOB_ID', '-')}",
              flush=True)


class SlurmLightningCLI(LightningCLI):
    """`LightningCLI` where loggers and checkpoints follow `trainer.default_root_dir`.

    The sbatch scripts set `--trainer.default_root_dir=runs/<job-name>-<job-id>`, so each job keeps its
    logs, `last.ckpt` and Lightning's `hpc_ckpt_*.ckpt` (written on SIGUSR1) in one place. The job id
    survives a requeue, so the requeued job finds its own checkpoint and nothing else.
    """

    def before_instantiate_classes(self) -> None:
        cfg = self.config.get(self.subcommand, self.config) if self.subcommand else self.config
        root = cfg.trainer.get("default_root_dir")
        if not root: return
        loggers = cfg.trainer.get("logger")
        for lg in loggers if isinstance(loggers, list) else [loggers]:
            if hasattr(lg, "init_args") and "save_dir" in lg.init_args: lg.init_args.save_dir = root
        for cb in cfg.trainer.get("callbacks") or []:
            if getattr(cb, "class_path", "").endswith("ModelCheckpoint") and not cb.init_args.get("dirpath"):
                cb.init_args.dirpath = os.path.join(root, "checkpoints")


def cli_main(args=None, run: bool = True) -> LightningCLI:
    "Build the CLI. `args` lets tests and notebooks call it without a subprocess."
    return SlurmLightningCLI(
        LitClassifier, CIFAR10DataModule,
        trainer_defaults={"callbacks": [SlurmInfo()]},
        save_config_kwargs={"overwrite": True},
        args=args, run=run)


def main(): cli_main()


if __name__ == "__main__": main()
