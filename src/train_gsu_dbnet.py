"""
Trains and tests the GSU-DBNet baseline (src/baselines/gsu_dbnet.py) with the
paper's recipe: the VoiceBank-DEMAND training set (data.voicebank_dir), batch 18,
AdamW at lr 1e-3, the lr halved when the validation loss hasn't improved for 10
epochs, gradient norm clipped to 5, up to 150 epochs, and the loss
30 * compressed real/imag MSE + 70 * compressed magnitude MSE - SI-SNR.

Not stated in the paper, assumed here: 2 s random crops (shorter clips are
zero-padded), AdamW's default weight decay 0.01, and the validation loss on the
first 4 s of each validation clip (data.val_dir; left at "" these are VoiceBank's
test clips, like for the other models). The epoch with the lowest validation loss
is kept as best.pt and tested on the whole test set with evaluate.py's measures.

The folder --out gets best.pt, last.pt, log.txt, and test.txt / test.json.
Dataset folders and the device come from the settings (--set, --config).

  .venv/bin/python src/train_gsu_dbnet.py --out runs/gsu_dbnet
  .venv/bin/python src/train_gsu_dbnet.py --out runs/gsu_dbnet --resume      # go on after a stop
  .venv/bin/python src/train_gsu_dbnet.py --out runs/gsu_dbnet --test-only   # test best.pt again
"""
import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from baselines.gsu_dbnet import SAMPLE_RATE, GSUDBNet, loss_fn
from denoiser.config import add_config_args, describe_device, get_device, load_config, resolve_path
from denoiser.data import load_pairs, split_files
from evaluate import Scores, evaluate_estimates

GRAD_NORM = 5.0
VAL_SECONDS = 4
Pair = tuple[np.ndarray, np.ndarray]  # (noisy, clean)


def random_crops(pairs: list[Pair], length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """A `length`-sample piece of each 16-bit pair from a random start, as float (B, length)
    tensors; a shorter clip is padded with zeros at its end."""
    noisy_crops, clean_crops = [], []
    for noisy, clean in pairs:
        missing = max(length - len(noisy), 0)
        noisy, clean = np.pad(noisy, (0, missing)), np.pad(clean, (0, missing))
        start = random.randint(0, len(noisy) - length)
        noisy_crops.append(noisy[start:start + length])
        clean_crops.append(clean[start:start + length])

    def to_tensor(crops: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(crops).astype(np.float32) / 32768).to(device)

    return to_tensor(noisy_crops), to_tensor(clean_crops)


ARCH_ARGS = ("hidden", "no_freq_path", "no_time_path", "no_mag_branch", "no_comp_branch")


def take_arch(args: argparse.Namespace, path: Path) -> None:
    """Sets the network's shape in `args` from the checkpoint at `path`, so --test-only and --resume
    don't need the training run's flags repeated."""
    if not path.is_file():
        raise SystemExit(f"no checkpoint at {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)["args"]
    changed = [f"{key}={saved[key]}" for key in ARCH_ARGS if saved[key] != getattr(args, key)]
    if changed:
        print(f"the network's shape from {path.name}: {', '.join(changed)}", flush=True)
    for key in ARCH_ARGS:
        setattr(args, key, saved[key])


def build(args: argparse.Namespace) -> GSUDBNet:
    return GSUDBNet(hidden=args.hidden, freq_path=not args.no_freq_path, time_path=not args.no_time_path,
                    mag_branch=not args.no_mag_branch, comp_branch=not args.no_comp_branch)


def load_weights(model: GSUDBNet, path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"no checkpoint at {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint


@torch.no_grad()
def val_loss(model: GSUDBNet, val: list[Pair], device: torch.device) -> tuple[float, float]:
    """Mean loss and mean SI-SNR (dB) over the validation clips, one clip at a time."""
    total, sisnr = 0.0, 0.0
    for noisy, clean in val:
        est, spec = model(torch.from_numpy(noisy).to(device)[None])
        loss, parts = loss_fn(est, spec, torch.from_numpy(clean).to(device)[None])
        total += loss.item()
        sisnr += parts["sisnr"]
    return total / len(val), sisnr / len(val)


@torch.no_grad()
def test(model: GSUDBNet, cfg: dict[str, Any], device: torch.device, out: Path, every: int = 1) -> dict[str, Scores]:
    """Scores whole test clips (each `every`th one) with evaluate.py's measures: the noisy
    input, the denoised output and the improvement. Prints the table and writes it to
    test.txt and test.json in `out`."""
    model.eval()
    items = []
    for noisy, clean in load_pairs(split_files(cfg, "test"), 0, SAMPLE_RATE, every=every):
        est, _ = model(torch.from_numpy(noisy).to(device)[None])
        items.append((clean, {"noisy": noisy, "denoised": est[0].cpu().numpy()}))
    scores = evaluate_estimates(items, SAMPLE_RATE)
    width = max(len(name) for name in scores)
    lines = [" " * width + "".join(f"{metric:>8s}" for metric in scores["denoised"])]
    for name, row in scores.items():
        lines.append(f"{name:{width}s}" + "".join(f"{value:8.3f}" for value in row.values()))
    text = "\n".join(lines)
    print(text, flush=True)
    (out / "test.txt").write_text(f"{len(items)} test clips\n{text}\n")
    (out / "test.json").write_text(json.dumps(scores, indent=1) + "\n")
    return scores


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for the checkpoints, the log and the test scores")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--crop", type=float, default=2.0, help="seconds per training crop")
    ap.add_argument("--batch", type=int, default=18)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128, help="neurons per GSU")
    ap.add_argument("--no-freq-path", action="store_true", help="ablation: no GSU along frequency")
    ap.add_argument("--no-time-path", action="store_true", help="ablation: no GSU along time")
    ap.add_argument("--no-mag-branch", action="store_true", help="ablation: complex decoder only")
    ap.add_argument("--no-comp-branch", action="store_true", help="ablation: magnitude decoder only")
    ap.add_argument("--max-train", type=int, default=0, help="training clips to load, 0 = all")
    ap.add_argument("--max-val", type=int, default=300, help="validation clips to load, 0 = all")
    ap.add_argument("--test-every", type=int, default=1, help="test on each Nth clip (1 = all)")
    ap.add_argument("--test-only", action="store_true", help="only test best.pt in --out")
    ap.add_argument("--scores", default="", help="folder for test.txt and test.json (default: --out)")
    ap.add_argument("--resume", action="store_true",
                    help="go on from last.pt in --out: weights, optimizer and lr schedule")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the GSU steps: faster on a GPU after a slow first batch")
    add_config_args(ap)
    args = ap.parse_args()
    if args.no_mag_branch and args.no_comp_branch:
        ap.error("--no-mag-branch and --no-comp-branch together leave no output")
    return args


def main() -> None:
    args = parse_args()
    cfg = load_config(args.set)
    if cfg["data"]["sample_rate"] != SAMPLE_RATE:
        raise SystemExit(f"GSU-DBNet works at {SAMPLE_RATE} Hz, data.sample_rate is {cfg['data']['sample_rate']}")
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(cfg)
    scores = resolve_path(args.scores) if args.scores else out
    scores.mkdir(parents=True, exist_ok=True)
    if args.test_only or args.resume:
        take_arch(args, out / ("best.pt" if args.test_only else "last.pt"))
    model = build(args).to(device)
    if args.compile:
        model.compile_steps()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GSU-DBNet: {n_params} parameters on {describe_device(device)}", flush=True)
    if args.test_only:
        load_weights(model, out / "best.pt", device)
        test(model, cfg, device, scores, args.test_every)
        return

    train_cfg = {**cfg, "data": {**cfg["data"], "train_dir": ""}}  # VoiceBank-DEMAND's own training set
    train = list(load_pairs(split_files(train_cfg, "train"), args.max_train, SAMPLE_RATE, "int16"))
    val = [(noisy[:VAL_SECONDS * SAMPLE_RATE], clean[:VAL_SECONDS * SAMPLE_RATE])
           for noisy, clean in load_pairs(split_files(cfg, "val"), args.max_val, SAMPLE_RATE)]
    if len(train) < args.batch or not val:
        raise SystemExit(f"{len(train)} training and {len(val)} validation clips: "
                         f"need at least one batch ({args.batch}) and one validation clip")
    print(f"train clips {len(train)}, val clips {len(val)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    best, first_epoch = float("inf"), 1
    if args.resume:
        last = load_weights(model, out / "last.pt", device)
        opt.load_state_dict(last["optimizer"])
        plateau.load_state_dict(last["scheduler"])
        first_epoch = last["epoch"] + 1
        if (out / "best.pt").is_file():
            best = torch.load(out / "best.pt", map_location=device, weights_only=True)["val_loss"]
        print(f"resumed after epoch {last['epoch']}", flush=True)

    crop = round(args.crop * SAMPLE_RATE)
    with open(out / "log.txt", "a") as log:
        for epoch in range(first_epoch, args.epochs + 1):
            model.train()
            random.shuffle(train)
            started = time.time()
            sums = {"loss": 0.0, "ri": 0.0, "mag": 0.0, "sisnr": 0.0}
            steps = 0
            for i in range(0, len(train) - args.batch + 1, args.batch):
                noisy, clean = random_crops(train[i:i + args.batch], crop, device)
                est, spec = model(noisy)
                loss, parts = loss_fn(est, spec, clean)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM)
                opt.step()
                steps += 1
                sums["loss"] += loss.item()
                for name, value in parts.items():
                    sums[name] += value
            model.eval()
            loss_val, sisnr_val = val_loss(model, val, device)
            plateau.step(loss_val)
            lr = opt.param_groups[0]["lr"]
            means = "  ".join(f"{name}={value / steps:.4f}" for name, value in sums.items())
            line = (f"epoch {epoch:3d}  {means}  val_loss={loss_val:.4f}  val_SISNR={sisnr_val:.2f}  "
                    f"alpha={torch.sigmoid(model.alpha).item():.3f}  lr={lr:.1e}  {time.time() - started:.0f} s")
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            state = {"state_dict": model.state_dict(), "args": vars(args), "val_dir": cfg["data"]["val_dir"],
                     "epoch": epoch, "val_loss": loss_val}
            torch.save({**state, "optimizer": opt.state_dict(), "scheduler": plateau.state_dict()}, out / "last.pt")
            if loss_val < best:
                best = loss_val
                torch.save(state, out / "best.pt")

    load_weights(model, out / "best.pt", device)
    test(model, cfg, device, scores, args.test_every)


if __name__ == "__main__":
    main()
