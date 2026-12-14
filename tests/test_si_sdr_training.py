"""
Checks SI-SDR in `train_pesq.py`, on random audio with a small TCN on the CPU:
  - `si_sdr` gives what evaluate.py's `compute_si_sdr` gives, per clip, and
    does not depend on the level of the estimate
  - it tops out at `max_db`, and gradients pass through it
  - `pesq.si_sdr_weight` = 0, the default, leaves the loss as it is without the
    term; 1 subtracts SI-SDR / `pesq.si_sdr_scale`; a model learns on it alone
  - the validation scores are the means over the clips, and a clip with a
    silent reference is left out of the SI-SDR mean

  .venv/bin/python tests/test_si_sdr_training.py
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.model import make_model  # noqa: E402
from evaluate import compute_si_sdr  # noqa: E402
from train_pesq import CombinedLoss, si_sdr, val_scores  # noqa: E402

SETTINGS = {"stft": {"n_fft": 256, "hop": 64, "long_factor": 0, "causal": True},
            "model": {"type": "tcn", "output": "complex_mask", "filterbank": ""},
            "tcn": {"channels": 8, "kernel": 3, "dilations": [1, 2]}}
CPU = torch.device("cpu")
SAMPLE_RATE = 16000
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def config(**pesq: float) -> dict:
    """config.toml with the small TCN, the STOI term off, and `pesq` settings."""
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SETTINGS))
    cfg["pesq"].update({"stoi_weight": 0, **pesq})
    return cfg


def loss_of(noisy: torch.Tensor, clean: torch.Tensor, **pesq: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The loss and its terms of a fresh model, the same weights every time."""
    cfg = config(**pesq)
    torch.manual_seed(0)
    return CombinedLoss(cfg, CPU, SAMPLE_RATE)(make_model(cfg), noisy, clean)


def main() -> None:
    torch.manual_seed(0)
    clean = 0.1 * torch.randn(3, SAMPLE_RATE)
    noise = torch.randn(3, SAMPLE_RATE)
    levels = torch.tensor([[0.3], [0.03], [0.003]])  # about -10, 10 and 30 dB
    noisy = clean + levels * noise + 0.01  # with an offset, which SI-SDR removes

    ours = si_sdr(clean, noisy)
    theirs = [compute_si_sdr(c.numpy(), n.numpy()) for c, n in zip(clean, noisy)]
    worst = max(abs(a.item() - b) for a, b in zip(ours, theirs))
    check(worst < 0.01, f"si_sdr = evaluate.py's compute_si_sdr on each clip (largest difference {worst:.1e} dB)")
    check(torch.allclose(si_sdr(clean, 5 * noisy), ours, atol=1e-3), "the level of the estimate doesn't change it")
    check(torch.allclose(si_sdr(clean, noisy[:, :-100]), si_sdr(clean[:, :-100], noisy[:, :-100])),
          "an estimate that is shorter is scored on its own length")

    check(abs(si_sdr(clean, clean, max_db=30)[0].item() - 30) < 0.01, "an exact copy scores max_db")
    limited, free = si_sdr(clean, noisy, max_db=30), ours
    check(abs(limited[0] - free[0]) < 0.01 and limited[2] < free[2] - 2,
          "max_db leaves a low score alone and holds a high one back")
    check(si_sdr(clean, torch.zeros_like(clean))[0].item() == -120, "a silent estimate scores -120 dB, not -inf")
    silent_est = torch.zeros_like(clean, requires_grad=True)
    si_sdr(clean, silent_est).sum().backward()
    check(bool(torch.isfinite(silent_est.grad).all()), "a silent estimate gives a finite gradient, not nan")
    check(math.isnan(si_sdr(torch.zeros(1, 100), noisy[:1, :100]).item()), "a silent reference has no score (nan)")
    est = noisy.clone().requires_grad_()
    si_sdr(clean, est).sum().backward()
    check(est.grad is not None and bool(torch.isfinite(est.grad).all()) and bool(est.grad.abs().sum() > 0),
          "gradients pass through it")

    base, base_terms = loss_of(noisy, clean)
    off, off_terms = loss_of(noisy, clean, si_sdr_weight=0)
    check(torch.equal(base, off) and "si_sdr" not in off_terms, "the default weight, 0, leaves the loss as it is")
    on, on_terms = loss_of(noisy, clean, si_sdr_weight=1, si_sdr_scale=20, si_sdr_max=30)
    check(torch.allclose(on, base - on_terms["si_sdr"] / 20, atol=1e-5),
          "weight 1 subtracts SI-SDR / si_sdr_scale from the loss")
    twice, _ = loss_of(noisy, clean, si_sdr_weight=2, si_sdr_scale=20, si_sdr_max=30)
    check(torch.allclose(twice, base - 2 * on_terms["si_sdr"] / 20, atol=1e-5), "weight 2 subtracts it twice")

    cfg = config(pesq_weight=0, mse_weight=0, si_sdr_weight=1)
    torch.manual_seed(0)
    model = make_model(cfg)
    criterion = CombinedLoss(cfg, CPU, SAMPLE_RATE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    scores = []
    for _ in range(15):
        opt.zero_grad()
        total, terms = criterion(model, noisy, clean)
        total.backward()
        opt.step()
        scores.append(terms["si_sdr"].item())
    check(scores[-1] > scores[0] + 0.5,
          f"a model trained on SI-SDR alone improves it ({scores[0]:.2f} -> {scores[-1]:.2f} dB)")

    def as_pair(c: torch.Tensor, n: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        return n.numpy(), c.numpy()
    pairs = [as_pair(c, n) for c, n in zip(clean, noisy)]
    step = SAMPLE_RATE
    noisy_scores = val_scores(criterion.pesq, pairs, cfg, CPU, step)
    check(set(noisy_scores) == {"PESQ", "SI_SDR"} and abs(noisy_scores["SI_SDR"] - sum(theirs) / 3) < 0.01,
          "the validation SI-SDR of the noisy input is the mean of compute_si_sdr over the clips")
    model.eval()
    model_scores = val_scores(criterion.pesq, pairs, cfg, CPU, step, model)
    check(all(math.isfinite(value) for value in model_scores.values()), "a model's validation scores are finite")
    silent = (noisy[0].numpy(), np.zeros(SAMPLE_RATE, dtype=np.float32))
    with_silent = val_scores(criterion.pesq, [*pairs, silent], cfg, CPU, step)
    check(abs(with_silent["SI_SDR"] - noisy_scores["SI_SDR"]) < 1e-6,
          "a clip with a silent reference is left out of the SI-SDR mean")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
