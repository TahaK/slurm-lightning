import csv

from slurm_lightning.cli import cli_main
from conftest import CONFIGS


def _args(root, *extra):
    return ["--config", str(CONFIGS / "default.yaml"), "--config", str(CONFIGS / "smoke_cpu.yaml"),
            f"--trainer.default_root_dir={root}", *extra]


def test_configs_parse():
    for extra in ([], ["--config", str(CONFIGS / "short_gpu.yaml")]):
        cli = cli_main(_args("runs/x", *extra), run=False)
        assert cli.trainer.num_nodes == 1


def test_fit_writes_logs_and_checkpoints_under_root(tmp_path):
    root = tmp_path / "runs" / "job-1"
    cli = cli_main(["fit", *_args(root)])
    assert cli.trainer.current_epoch == 2
    assert (root / "checkpoints" / "last.ckpt").is_file()
    metrics = list(csv.DictReader(open(root / "csv" / "version_0" / "metrics.csv")))
    assert any(r.get("val/acc") for r in metrics)
    assert list((root / "tb").glob("version_0/events.out.tfevents*"))


def test_resume_from_last_ckpt(tmp_path):
    root = tmp_path / "runs" / "job-1"
    cli_main(["fit", *_args(root)])
    cli = cli_main(["fit", *_args(tmp_path / "runs" / "job-2", "--trainer.max_epochs=3"),
                    f"--ckpt_path={root / 'checkpoints' / 'last.ckpt'}"])
    assert cli.trainer.current_epoch == 3
    assert cli.trainer.global_step == 12  # 3 epochs x 4 batches: the first 8 steps came from the checkpoint
