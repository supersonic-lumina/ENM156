"""
Checks the GSU-DBNet baseline (src/baselines/gsu_dbnet.py) on random input, on the CPU:
  - the hand-written backward pass of the GSU recurrence gives autograd's gradients
  - freq_conv gives what the convolution it replaces gives
  - the DeepFilter passes the input through with unit coefficients, and never
    uses a later frame
  - the network has the size the paper states, keeps the length of its input,
    and runs with each path or branch left out
  - the loss is at its floor for a perfect estimate, and a few training steps lower it
  - the training crops pad short clips and scale 16-bit audio to +-1
torch.compile (GSUDBNet.compile_steps) is not checked here: it needs a C++ compiler.

  .venv/bin/python tests/test_gsu_dbnet.py
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from baselines.gsu_dbnet import (DF_F, DF_T, GSU, GSUDBNet, deep_filter, freq_conv, loss_fn,  # noqa: E402
                                 stft)
from train_gsu_dbnet import random_crops  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def largest_difference(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def check_gsu_gradients() -> None:
    gsu = GSU(5, 7).double()
    x = torch.randn(3, 11, 5, dtype=torch.double, requires_grad=True)
    inputs = [x, *gsu.parameters()]
    for reverse in (False, True):
        fast, slow = gsu(x, reverse), gsu.reference(x, reverse)
        weights = torch.randn_like(fast)  # a different gradient into every spike
        fast_grads = torch.autograd.grad((fast * weights).sum(), inputs)
        slow_grads = torch.autograd.grad((slow * weights).sum(), inputs)
        worst = largest_difference(list(fast_grads), list(slow_grads))
        direction = "backwards" if reverse else "forwards"
        check(torch.equal(fast, slow) and worst < 1e-12,
              f"GSU {direction}: the same spikes and gradients as plain autograd (largest difference {worst:.1e})")


def check_freq_conv() -> None:
    x = torch.randn(2, 4, 3, 17)
    for kernel, stride in ((5, 2), (3, 2), (1, 1)):
        conv = nn.Conv2d(4, 6, (1, kernel), stride=(1, stride), padding=(0, kernel // 2))
        worst = (freq_conv(x, conv) - conv(x)).abs().max().item()
        check(worst < 1e-5, f"freq_conv = Conv2d, kernel {kernel}, stride {stride} (largest difference {worst:.1e})")
        up = nn.ConvTranspose2d(4, 6, (1, kernel), stride=(1, stride), padding=(0, kernel // 2))
        worst = (freq_conv(x, up) - up(x)).abs().max().item()
        check(worst < 1e-5,
              f"freq_conv = ConvTranspose2d, kernel {kernel}, stride {stride} (largest difference {worst:.1e})")


def check_deep_filter() -> None:
    frames, bins = 12, 9
    x = torch.randn(2, frames, bins, dtype=torch.complex64)
    coef = torch.zeros(2, 2, DF_F, DF_T, frames, bins)
    coef[:, 0, 1, 0] = 1  # real part 1 for the bin itself in the current frame
    coef = coef.view(2, 2 * DF_F * DF_T, frames, bins)
    check(torch.allclose(deep_filter(coef, x), x), "DeepFilter with unit coefficients passes the input through")
    coef = torch.randn(2, 2 * DF_F * DF_T, frames, bins)
    changed = x.clone()
    changed[:, 8:] += 1
    same_until = (deep_filter(coef, x) - deep_filter(coef, changed)).abs().amax((0, 2)) == 0
    check(bool(same_until[:8].all()) and not bool(same_until[8:].any()),
          "DeepFilter: changing frames 8.. changes no output before frame 8")


def check_network() -> None:
    model = GSUDBNet()
    n_params = sum(p.numel() for p in model.parameters())
    check(n_params == 379_237, f"the full network has 379 k parameters (the paper: 0.39 M), got {n_params}")

    wav = 0.1 * torch.randn(2, 4000)
    small = {"hidden": 8, "blocks": 1}
    est, spec = GSUDBNet(**small)(wav)
    check(est.shape == wav.shape and spec.shape == stft(wav).shape and spec.is_complex(),
          "the output has the length of the input, and its spectrum the input's frames and bins")
    for left_out in ("freq_path", "time_path", "mag_branch", "comp_branch"):
        est, _ = GSUDBNet(**small, **{left_out: False})(wav)
        check(est.shape == wav.shape and bool(torch.isfinite(est).all()), f"it runs without the {left_out}")
    try:
        GSUDBNet(mag_branch=False, comp_branch=False)
        refused = False
    except ValueError:
        refused = True
    check(refused, "leaving out both branches is refused")


def check_loss_and_training() -> None:
    clean = 0.1 * torch.randn(2, 4000)
    noisy = clean + 0.05 * torch.randn(2, 4000)
    total, parts = loss_fn(clean, stft(clean), clean)
    check(parts["ri"] < 1e-8 and parts["mag"] < 1e-8 and parts["sisnr"] > 50,
          f"a perfect estimate: no spectral error, SI-SNR {parts['sisnr']:.0f} dB")
    worse, _ = loss_fn(noisy, stft(noisy), clean)
    check(worse > total, "the noisy input has a higher loss than the clean one")

    model = GSUDBNet(hidden=8, blocks=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(8):
        est, spec = model(noisy)
        loss, _ = loss_fn(est, spec, clean)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    grads = [p.grad for p in model.parameters()]
    check(all(g is not None and bool(torch.isfinite(g).all()) for g in grads),
          "every parameter gets a finite gradient")
    check(losses[-1] < losses[0], f"8 training steps lower the loss ({losses[0]:.2f} -> {losses[-1]:.2f})")


def check_crops() -> None:
    long_clip = np.full(100, 16384, dtype=np.int16)
    short_clip = np.full(30, -32768, dtype=np.int16)
    noisy, clean = random_crops([(long_clip, long_clip), (short_clip, short_clip)], 50, torch.device("cpu"))
    check(noisy.shape == (2, 50) and noisy.dtype == torch.float32 and torch.equal(noisy, clean),
          "training crops: one float row per clip, noisy and clean cut alike")
    check(bool((noisy[0] == 0.5).all()) and bool((noisy[1, :30] == -1).all()) and bool((noisy[1, 30:] == 0).all()),
          "16-bit values are scaled to +-1, and a short clip is padded with zeros at its end")


def main() -> None:
    torch.manual_seed(0)
    random.seed(0)
    check_gsu_gradients()
    check_freq_conv()
    check_deep_filter()
    check_network()
    check_loss_and_training()
    check_crops()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
