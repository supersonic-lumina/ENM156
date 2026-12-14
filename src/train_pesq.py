"""
Trains the same denoiser as `train.py`, but with a PESQ loss on whole clips
instead of MSE on frames; optionally mixed with `train.py`'s MSE, a STOI
loss and SI-SDR (`pesq.mse_weight`, `pesq.stoi_weight`, `pesq.si_sdr_weight`;
see `config.toml`). With
`pesq.pesq_weight = 0` it trains without the PESQ loss, for example on MSE
alone. Each batch is a piece of pesq.crop_seconds from a random start in
each of a few clips; clips shorter than that are left out, so every batch
has the same shape. The model runs on every frame, the output is turned
back into audio and scored with a differentiable PESQ estimate against the
clean piece. After every epoch the log shows the PESQ estimate and the SI-SDR
of the validation clips. Model and STFT settings come from `config.toml`, like
`train.py`; clips per batch is `pesq.batch_size`.

  .venv/bin/python src/train_pesq.py --set train.output_dir=runs/pesq
  .venv/bin/python src/train_pesq.py --set pesq.pesq_weight=0 --set pesq.stoi_weight=0 \
      --set train.output_dir=runs/mse   # MSE only
  .venv/bin/python src/train_pesq.py --set pesq.init_from=runs/x/model.pt --set train.lr=1e-4 \
      --set train.epochs=5 --set train.output_dir=runs/x_pesq     # fine-tune a trained model
"""
import argparse
import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from denoiser.config import (UNCHECKED, add_config_args, describe_device, get_device, load_config,
                             log_output, print_config, resolve_path, save_run_config)
from denoiser.data import (load_crops, load_pairs, random_crops, sample_ladder, split_files,
                           swap_in_clean)
from denoiser.model import CheckpointSaver, LrSchedule, describe_model, initial_model
from denoiser.features import analysis
from denoiser.pesq_loss import make_pesq_loss
from denoiser.pipeline import enhance, filterbank, loss_fn, run_model, save_samples, target_frames


def whole_clip(pair, device, step):
    """One validation clip as (1, samples) tensors, cut to a multiple of
    `step` samples: fewer different lengths for the GPU to tune for."""
    noisy, clean = pair
    length = len(noisy) // step * step or len(noisy)  # a clip shorter than one step is kept whole
    return (torch.from_numpy(noisy[:length])[None].to(device),
            torch.from_numpy(clean[:length])[None].to(device))


def loss_to_mos(loss, factor):
    """torch-pesq's per-clip loss -> its PESQ (MOS) estimate, as PesqLoss.mos
    computes it from the same distances: loss = factor * raw distance."""
    mos = 4.5 - loss / factor
    return 0.999 + 4 / (1 + torch.exp(-1.3669 * mos + 3.8224))


def si_sdr(clean: torch.Tensor, est: torch.Tensor, max_db: float = 120.0) -> torch.Tensor:
    """Scale-invariant SDR in dB of each clip, (..., samples) -> (...): evaluate.py's
    compute_si_sdr, but differentiable. The score tops out at `max_db`; 120 dB is
    compute_si_sdr's own limit. A silent reference gives nan, a silent estimate -120."""
    length = min(clean.shape[-1], est.shape[-1])
    c = clean[..., :length] - clean[..., :length].mean(-1, keepdim=True)
    e = est[..., :length] - est[..., :length].mean(-1, keepdim=True)
    target = (e * c).sum(-1, keepdim=True) / c.pow(2).sum(-1, keepdim=True) * c
    target_energy = target.pow(2).sum(-1)
    error_energy = (e - target).pow(2).sum(-1)
    energy = error_energy + 10 ** (-max_db / 10) * target_energy
    # a silent estimate: 0 / 1, not 0 / 0, which would also make the gradient nan
    energy = torch.where(target_energy == 0, torch.ones_like(energy), energy)
    ratio = target_energy / energy
    return 10 * torch.log10(ratio.clamp_min(1e-12))


LOSS_WEIGHTS = ("pesq_weight", "mse_weight", "stoi_weight", "si_sdr_weight")


class CombinedLoss:
    """The PESQ, MSE, STOI and SI-SDR terms, each included when its weight in
    [pesq] is above 0. Each term is divided by its typical size (the *_scale
    settings), so the weights say how much a term counts next to the PESQ
    loss (~1). Returns the total and, for printing, the estimated PESQ (also
    when its weight is 0), the MSE, the STOI and the SI-SDR (higher PESQ, STOI
    and SI-SDR are better, lower MSE)."""

    def __init__(self, cfg: dict, device: torch.device, sample_rate: int) -> None:
        self.cfg, self.p = cfg, cfg["pesq"]
        weights = {name: self.p[name] for name in LOSS_WEIGHTS}
        if not any(weights.values()):
            raise SystemExit(f"{', '.join('pesq.' + name for name in LOSS_WEIGHTS)} are all 0: nothing to train on")
        self.pesq_weight = weights["pesq_weight"]
        self.pesq = make_pesq_loss(device, sample_rate)
        if self.p["mse_weight"] and filterbank(cfg) is not None:
            raise SystemExit("pesq.mse_weight must be 0 with model.filterbank: the MSE term is on STFT frames")
        self.stoi = None
        if self.p["stoi_weight"]:
            from torch_stoi import NegSTOILoss  # only needed for the STOI term
            self.stoi = NegSTOILoss(sample_rate=sample_rate).to(device)

    def __call__(self, model: torch.nn.Module, noisy: torch.Tensor,
                 clean: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        est, pred, x = run_model(model, noisy, self.cfg)
        if self.pesq_weight:
            pesq_loss = self.pesq(clean, est)  # per clip
            total = self.pesq_weight * pesq_loss.mean()
        else:  # not part of the loss, but still estimated for the log
            with torch.no_grad():
                pesq_loss = self.pesq(clean, est)
            total = est.new_zeros(())
        terms = {"pesq": loss_to_mos(pesq_loss.detach(), self.pesq.factor).mean()}
        if self.p["mse_weight"]:
            stft = self.cfg["stft"]
            y = target_frames(analysis(clean, stft["n_fft"], stft), self.cfg)
            terms["mse"] = loss_fn(pred, x, y, self.cfg)
            total = total + self.p["mse_weight"] * terms["mse"] / self.p["mse_scale"]
        if self.stoi is not None:
            terms["stoi"] = -self.stoi(est, clean).mean()
            total = total + self.p["stoi_weight"] * (1 - terms["stoi"]) / self.p["stoi_scale"]
        if self.p["si_sdr_weight"]:
            terms["si_sdr"] = si_sdr(clean, est, self.p["si_sdr_max"]).mean()
            total = total - self.p["si_sdr_weight"] * terms["si_sdr"] / self.p["si_sdr_scale"]
        if getattr(model, "spike_rate", None) is not None:  # spiking model: spikes per neuron per step
            terms["rate"] = model.spike_rate
            total = total + self.cfg["snn"]["rate_weight"] * terms["rate"]
        return total, terms


def val_scores(pesq_loss: torch.nn.Module, pairs: Sequence[tuple[np.ndarray, np.ndarray]],
               cfg: dict[str, Any], device: torch.device, step: int,
               model: torch.nn.Module | None = None) -> dict[str, float]:
    """Mean PESQ estimate and SI-SDR (dB) over the clips, one clip at a time.
    Without a model it scores the noisy input itself (the baseline to beat).
    A clip with a silent reference has no SI-SDR and is left out of that mean."""
    mos, sdr = [], []
    with torch.no_grad():
        for pair in pairs:
            noisy, clean = whole_clip(pair, device, step)
            est = enhance(model, noisy, cfg) if model is not None else noisy
            mos.append(pesq_loss.mos(clean, est).item())
            sdr.append(si_sdr(clean, est).item())
    defined = [value for value in sdr if not math.isnan(value)]
    return {
        "PESQ": sum(mos) / len(mos),
        "SI_SDR": sum(defined) / len(defined) if defined else math.nan,
    }


def scores_text(scores: dict[str, float]) -> str:
    return "  ".join(f"val_{name}={value:.3f}" for name, value in scores.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.set)
    tr, sr = cfg["train"], cfg["data"]["sample_rate"]
    out_dir = resolve_path(tr["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_output(out_dir / "log.txt", cfg["pesq"]["init_from"])

    if tr["seed"] >= 0:
        random.seed(tr["seed"])
        torch.manual_seed(tr["seed"])
    device = get_device(cfg)
    print(f"Using device: {describe_device(device)}")
    rate_weight = cfg["snn"]["rate_weight"]
    model, cfg = initial_model(cfg, device, cfg["pesq"]["init_from"], checked=UNCHECKED not in args.set)
    cfg["snn"]["rate_weight"] = rate_weight  # a setting of the loss, not of the checkpoint's model
    save_run_config(cfg, out_dir / "config.toml")  # after initial_model: with init_from, its model settings
    print_config(cfg, ("stft", "model", *(("snn",) if cfg["model"]["type"] == "snn" else ()), "train", "pesq"))
    print(describe_model(cfg))

    print(f"Loading up to {tr['max_train'] or 'all'} train and {tr['max_val'] or 'all'} val clips...")
    crop = round(cfg["pesq"]["crop_seconds"] * sr)
    cache = cfg["data"]["audio_cache"]
    train = load_crops(split_files(cfg, "train"), tr["max_train"], sr, crop, tr["train_every"],
                       resolve_path(cache) if cache else None)
    val = list(load_pairs(split_files(cfg, "val"), tr["max_val"], sr, every=tr["val_every"]))
    hours = sum(len(n) for n, _ in train) / sr / 3600
    print(f"  train clips: {len(train)} of at least {cfg['pesq']['crop_seconds']} s "
          f"({hours:.1f} h of audio)   val clips: {len(val)}")

    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    criterion = CombinedLoss(cfg, device, sr)
    step = round(cfg["pesq"]["crop_step"] * sr)
    saver = CheckpointSaver(tr["save_checkpoints"], out_dir, higher_is_better=True, metric="val_PESQ")

    print(f"noisy (baseline): {scores_text(val_scores(criterion.pesq, val, cfg, device, step))}")
    size = cfg["pesq"]["batch_size"]
    batches = range(0, len(train) - size + 1, size)  # the last partial batch is left out: one shape
    schedule, n_steps = LrSchedule(tr, len(batches)), 0
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        term_sums: dict[str, torch.Tensor] = {}
        skipped = 0
        random.shuffle(train)
        crops = random_crops(train[:size], crop, device) if len(batches) else None
        for i in batches:
            noisy, clean = crops
            noisy = swap_in_clean(noisy, clean, tr["clean_share"])
            lr = schedule.set(opt, n_steps)  # skipped batches count too, so the run's length is fixed
            n_steps += 1
            opt.zero_grad()
            loss, terms = criterion(model, noisy, clean)
            if i + size in batches:  # cut the next crops during this forward pass (the copy to the GPU still waits)
                crops = random_crops(train[i + size:i + 2 * size], crop, device)
            if not torch.isfinite(loss):  # e.g. an all-silent output
                skipped += 1
                continue
            loss.backward()
            opt.step()
            # summed on the device: .item() here would wait for the GPU at every step
            total_loss += loss.detach()
            for name, value in terms.items():
                if name not in term_sums:
                    term_sums[name] = torch.zeros((), dtype=torch.float64, device=device)
                term_sums[name] += value.detach()
        n_done = max(len(batches) - skipped, 1)
        train_loss = total_loss.item() / n_done
        terms_text = "  ".join(f"{name}={value.item() / n_done:.4f}" for name, value in term_sums.items())

        model.eval()
        scores = val_scores(criterion.pesq, val, cfg, device, step, model)
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f} ({terms_text})  {scores_text(scores)}  "
              f"lr={lr:.1e}"
              + (f"  (skipped {skipped} non-finite batches)" if skipped else ""))
        saver.epoch_done(model, cfg, epoch, scores["PESQ"])

    saver.finish(model, cfg, out_dir / "model.pt", tr["epochs"], scores["PESQ"])

    if tr["num_samples"]:
        save_samples(model, sample_ladder(cfg), cfg, device, out_dir)


if __name__ == "__main__":
    main()
