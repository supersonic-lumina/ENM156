# Speech denoiser

[![tests](https://github.com/supersonic-lumina/ENM156/actions/workflows/tests.yml/badge.svg)](https://github.com/supersonic-lumina/ENM156/actions/workflows/tests.yml)

A small causal network that removes noise from speech, trained on
VoiceBank-DEMAND-16k: a frame-by-frame MLP, a TCN that also looks at
the past half second, or a spiking network (SNN) that remembers the past in
its neurons (`model.type`). Frames are causal by default, so the same model can
run live (`src/denoiser/stream.py`) with a latency of one short window.
How the spiking network works, and what each `[snn]` setting does, is
explained in [docs/snn.md](docs/snn.md).

## Contents
 
- [Setup](#setup)
- [Running](#running)
  - [Training](#training)
  - [Settings files](#settings-files)
  - [Evaluation](#evaluation)
  - [Listening to a model](#listening-to-a-model)
  - [Plotting](#plotting)
  - [Making training data](#making-training-data)
  - [Tests](#tests)
- [Checkpoints and data](#checkpoints-and-data)
- [Layout](#layout)
- [Contributing](#contributing)
- [License](#license)

## Setup

Pick your system.

| System | Guide |
|-:|:-|
| **Linux** | [docs/setup-linux.md](docs/setup-linux.md) |
| **Windows** | [docs/setup-windows.md](docs/setup-windows.md) |

Where to download the datasets is in [docs/datasets.md](docs/datasets.md).

If you already have Python 3.11 or newer, and the dataset, the short version is:
 
```bash
git clone https://github.com/supersonic-lumina/ENM156.git
```
```bash
cd ENM156
```
```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```
```bash
cp config.local.example.toml config.local.toml   # then set data.voicebank_dir in it
```
 
`config.local.toml` is yours and is git-ignored: put anything specific to your machine there,
such as a smaller `train.batch_size`/`train.max_train`, or `data.audio_device = "cpu"` if the
training audio doesn't fit in your VRAM.

## Running

All commands are run from the repository root. `.venv/bin/python` is the Python of the environment you created during setup.

### Training

> **`train.py` is deprecated** and will be removed. `train_pesq.py` trains the same models on
> pieces of `pesq.crop_seconds` of audio (shorter clips are left out) instead of frame crops;
> for `train.py`'s MSE-only training use
> `--set pesq.pesq_weight=0 --set pesq.stoi_weight=0`, and continue from a checkpoint with
> `--set pesq.init_from=runs/<run>/model.pt` instead of `train.init_from`.

```bash
.venv/bin/python src/train_pesq.py                              # settings from config.toml
.venv/bin/python src/train_pesq.py --set pesq.pesq_weight=0 --set pesq.stoi_weight=0 --set train.output_dir=runs/mse   # MSE only, like train.py
.venv/bin/python src/train_pesq.py --set stft.long_factor=0 --set train.output_dir=runs/short_only
.venv/bin/python src/train_pesq.py --set model.type=tcn --set model.output=mask --set train.output_dir=runs/tcn
.venv/bin/python src/train_pesq.py --set pesq.init_from=runs/default/model.pt --set train.lr=1e-4 --set train.output_dir=runs/default_pesq
.venv/bin/python src/train_pesq.py --set model.type=snn --set pesq.init_from= --set train.output_dir=runs/snn   # spiking network
.venv/bin/python src/train_filterbank.py                        # learned encoder/decoder (step 1)
```

### Settings files

Instead of many `--set` flags, settings can come from a TOML file with `--config`; `--config`
and `--set` apply in the order given, so the later one wins:

```bash
.venv/bin/python src/train_pesq.py --config experiments/snn-1x256.toml --set train.output_dir=runs/snn_1x256
.venv/bin/python src/train_pesq.py --config runs/snn_1x256/config.toml --set train.epochs=5 --set train.output_dir=runs/snn_short
```

Every training run writes the settings it used to `config.toml` in its output folder, and its
`log.txt` starts with the exact command. To repeat or share a run, pass its `config.toml` with
`--config`. Settings that belong to one machine (dataset folders, device) and the output
folder are left out of it as comments, so someone else's file keeps your own paths.
`experiments/` holds the settings of runs worth repeating.

Every setting is checked before a run starts. A misspelled setting or a value it can't have
stops the run with what's wrong, where it came from, and the closest real setting:

```
unknown setting train.epoch (from --set train.epoch=5); did you mean train.epochs?
```

To try a setting before adding it to `SETTINGS` and `config.toml`, run with `--unchecked-settings`:
the problems are then only printed as warnings, for that run.

### Evaluation

```bash
.venv/bin/python src/evaluate.py --model runs/default/model.pt  # SI-SDR, PESQ, STOI, CSIG/CBAK/COVL, SSNR on test clips
.venv/bin/python src/compare_oracles.py --filterbank runs/filterbank/filterbank.pt
```

### Listening to a model

`live_demo.py` takes one checkpoint and denoises the microphone live, or a recording. The checkpoint
holds the settings it was trained with, so there is nothing else to set:

```bash
.venv/bin/python src/live_demo.py runs/default/model.pt                    # microphone -> speakers (use headphones)
.venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav  # play the recording, then it denoised
.venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav --output denoised.wav
```

Live, two rows are kept up to date in the terminal: what is switched on, and under it how much of
real time the model needs, or the answer to a key that couldn't do its job. These keys work while it runs:

| key | |
|---|---|
| `d` | denoising on / off. Off plays the unprocessed sound, delayed alike, so only the noise changes |
| `l` | listening on / off: the sound in your own headphones |
| `m` | microphone for other programs on / off: a call or a recorder can pick "Denoised microphone" as its input |
| `s` | make that microphone the system's default, or put the one from before back. Refused, with the reason, if the script would then get its own sound back, as with an effects program that follows the default |
| `q` | stop; the microphone is removed and the default put back |

The sound is delayed by one frame (`stft.n_fft` samples, 32 ms with the defaults) plus the sound card's
own delay. In the other program, turn its own noise suppression off, or you hear both.

The microphone for other programs is made with PipeWire, which most current Linux desktops run. On
Windows and macOS a program can't make one without a driver: install a virtual cable (VB-CABLE on
Windows, BlackHole on macOS), find its input with `--list-devices` and pass it as `--send-to`; `m` then
switches sending to it, and the other program picks the cable's output as its microphone.
`--microphone` and `--speakers` choose other devices than the system's defaults.

On WSL, sound goes through WSLg to Windows, and the script only reaches it once ALSA is bridged to
WSLg's PulseAudio server; when it can't open a sound device it prints the steps. `--latency high` helps
if the sound crackles there. A microphone for other programs can't be made from inside WSL.

A recording runs through the same blocks as live sound, and the script prints how much of real time the
model needs on your machine, so you can tell whether it would keep up live.

The microphone and the speakers need the `sounddevice` package, which is not installed with
`requirements.txt` (`.venv/bin/pip install sounddevice`; on Linux also `sudo apt install libportaudio2`).
`--input` with `--output` works without it. A model trained with `stft.causal = false` or on a learned
filterbank can't run live; it still denoises a recording.

### Plotting

Training progress can be visualized and compared across multiple runs using the plotting script.
It reads the training logs from each run directory and plots the training metrics.

You can specify individual run directories:

```bash
.venv/bin/python src/plot_runs.py runs/default/model1 runs/default/model2
```

Alternatively, you can specify parent directories to include all runs within them:

```bash
.venv/bin/python src/plot_runs.py runs/default runs/experimental
```

To save the plot as an image, use the --out option.

The currently supported logs as of now are train.py and train_pesq.py.

### Making training data

```bash
PYTHONPATH=src .venv/bin/python -m denoiser.make_mixtures voicebank /path/to/mixed_8s   # 8 s train/val mixtures
```

### Tests

The tests don't need the dataset, and run on every pull request (see the badge above). Run them all with
(stops at, and exits non-zero on, the first failure):

```bash
(for t in tests/test_*.py; do echo "== $t"; .venv/bin/python "$t" || exit 1; done)
```

Or one at a time:
 
```bash
.venv/bin/python tests/test_stream.py         # live output == offline output
.venv/bin/python tests/test_live_demo.py      # live_demo.py on recordings and a made-up microphone, no sound card
.venv/bin/python tests/test_crops.py          # training crops == whole clips
.venv/bin/python tests/test_filterbank.py     # learned filterbank framing
.venv/bin/python tests/test_snn_neurons.py    # spiking neurons on hand-made inputs
.venv/bin/python tests/test_snn_stream.py     # spiking network: live == offline == frame by frame
.venv/bin/python tests/test_snn_stats.py      # operation counts against counts by hand
.venv/bin/python tests/test_config.py         # --config / --set order, a run's config.toml, refusing bad settings
.venv/bin/python tests/test_metrics.py        # PESQ / STOI and the PESQ loss on made-up speech
.venv/bin/python tests/test_pesq_weight.py    # pesq.pesq_weight scales the PESQ term, 0 trains without it
.venv/bin/python tests/test_scripts.py        # every script end to end on a tiny fake dataset (~1 min)
```

## Checkpoints and data

Each checkpoint stores the `stft` and `model` settings it was trained with,
so `evaluate.py` and the live denoiser rebuild it without extra flags.
Besides the final `model.pt`, `train.save_checkpoints` can keep every
epoch's model, the best one so far, or the 3 best (see config.toml).
Everything a training run prints is also saved to `log.txt` next to them.

Training, validation and testing read `train-*`, `val-*` and `test-*.parquet`
from `data.train_dir`, `data.val_dir` and `data.test_dir`; any left at `""`
use VoiceBank-DEMAND (`data.voicebank_dir`), which validates on its test set.
`src/denoiser/make_mixtures.py` makes 8 s train and val mixtures to point them at:
VoiceBank's speech with its own noise (`voicebank`), or VCTK speech with
DEMAND noise (`vctk_demand`). Both keep VoiceBank's test speakers and noise
types out, and validate on VCTK speakers that VoiceBank doesn't use (`[mix]`).

## Layout

| | |
|---:|:---|
| `config.toml` | shared default settings, documented inline |
| `requirements.txt` | Python dependencies |
| `docs/` | other documentation |
| `experiments/` | settings files of runs worth repeating, for `--config` |
| `src/` | the code: the scripts you run (`train_pesq.py`, `evaluate.py`, ...) and the `denoiser` package they share |
| `src/denoiser/config.py` | settings loading: config.toml → config.local.toml → `--config` / `--set`, each checked against `SETTINGS`; a run's config.toml |
| `src/denoiser/data.py` | reading clips from the parquet files, training crops |
| `src/denoiser/make_mixtures.py` | 8 s train/val mixtures from VoiceBank, VCTK and DEMAND |
| `src/denoiser/features.py` | causal / centred STFT, long-window pooling, compression |
| `src/denoiser/pipeline.py` | model inputs, targets, loss and output for each setting |
| `src/denoiser/nets.py` | the networks (MLP, TCN) |
| `src/denoiser/snn/neurons.py` | spiking neurons (leaky integrate-and-fire, leaky readout) |
| `src/denoiser/snn/nets.py` | the spiking networks; settings in `[snn]` |
| `src/denoiser/snn/stats.py` | operations per frame and the energy estimate `evaluate.py` prints |
| `src/denoiser/model.py` | building the configured network, checkpoints |
| `src/denoiser/filterbank.py` | learned encoder/decoder that can replace the STFT (not used by the denoiser yet) |
| `src/denoiser/stream.py` | live, chunk-by-chunk denoising |
| `src/live_demo.py` | listen to a checkpoint: microphone or a recording through `stream.py` |
| `src/denoiser/virtual_mic.py` | a microphone other programs can pick, for `live_demo.py` (PipeWire) |
| `src/denoiser/pesq_loss.py` | differentiable PESQ loss for `train_pesq.py` |
| `legacy/` | the original single-file experiments |

## Contributing

We work with issues, short-lived branches, and reviewed pull requests. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow

## License

Licensed under the GNU Affero General Public License v3.0. See [LICENSE](LICENSE).
