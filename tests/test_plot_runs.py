import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_runs import parse_log, load_runs


def test_parse_log_last_session(tmp_path):
    log = tmp_path / "log.txt"

    log.write_text(
        """===== started at 2026-12-03 10:00 =====
epoch   1  train_loss=0.02778  val_loss=0.02946  lr=1.0e-03
epoch   2  train_loss=0.02123  val_loss=0.02553  lr=7.5e-04
===== continued from model.pt at 2026-12-03 22:50 =====
epoch   1  train_loss=0.01811  val_loss=0.02729  lr=1.0e-05
"""
    )

    epochs = parse_log(log)

    # Only the last session should be returned.
    assert list(epochs.keys()) == [1]
    assert epochs[1]["train_loss"] == 0.01811
    assert epochs[1]["val_loss"] == 0.02729
    assert epochs[1]["lr"] == 1.0e-05

def test_load_runs_same_folder_name(tmp_path):
    run_a = tmp_path / "experiment_a" / "run_01"
    run_b = tmp_path / "experiment_b" / "run_01"

    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)

    (run_a / "log.txt").write_text(
        """===== started at 2026-12-03 10:00 =====
epoch 1 train_loss=0.9
===== continued from model.pt at 2026-12-03 22:00 =====
epoch 1 train_loss=0.4
"""
    )

    (run_b / "log.txt").write_text(
        """===== started at 2026-12-03 10:00 =====
epoch 1 train_loss=0.5
===== continued from model.pt at 2026-12-03 22:00 =====
epoch 1 train_loss=0.2
"""
    )

    runs = load_runs([tmp_path])

    assert len(runs) == 2

    values = {
        epochs[1]["train_loss"]
        for epochs in runs.values()
    }

    assert values == {0.4, 0.2}
