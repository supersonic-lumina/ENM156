"""
Live denoising: feed audio in chunks of stft.hop samples, get denoised
chunks of the same size back. Uses the same causal frames, features and
model as offline processing (the model sees its last `context` input frames,
or carries its state from frame to frame if it is a spiking one), so the
output equals pipeline.enhance on the whole recording, delayed by
n_fft - hop samples.

  stream = StreamingDenoiser(model, cfg, device)
  for chunk in microphone_chunks(cfg["stft"]["hop"]):
      speaker.play(stream.process(chunk))
"""
import torch

from .features import pool_long_mag, window
from .pipeline import input_frames, output_spec
from .snn.nets import SpikingModel


class StreamingDenoiser:
    def __init__(self, model, cfg, device):
        stft = cfg["stft"]
        if not stft["causal"]:
            raise ValueError("live processing needs a model trained with stft.causal = true")
        self.model, self.cfg, self.device = model.eval(), cfg, device
        self.past_frames = getattr(model, "past_frames", model.context - 1)
        self.future_frames = getattr(model, "future_frames", 0)
        self.n_fft, self.hop, self.long_factor = stft["n_fft"], stft["hop"], stft["long_factor"]
        self.long_n_fft = self.n_fft * self.long_factor
        self.window = window(self.n_fft, device)
        self.long_window = window(self.long_n_fft, device) if self.long_factor else None
        # The last samples heard; starts as silence, like the zeros analysis()
        # puts before a recording
        self.history = torch.zeros(max(self.n_fft, self.long_n_fft), device=device)
        # Overlap-add of output frames still waiting for later frames, and the
        # summed squared windows they get normalized by
        self.pending = torch.zeros(self.n_fft, device=device)
        self.envelope = torch.zeros(self.n_fft, device=device)
        self.frames = None  # the model's last `context` input frames, from the first chunk on
        self.state = None  # of a spiking model, instead of those frames

    @property
    def latency(self):
        """Approximate algorithmic latency in samples, including lookahead."""
        return self.n_fft + self.future_frames * self.hop

    @torch.no_grad()
    def process(self, chunk):
        """chunk: hop new input samples (array or tensor) -> hop output samples."""
        chunk = torch.as_tensor(chunk, dtype=torch.float32, device=self.device)
        if chunk.shape != (self.hop,):
            raise ValueError(f"chunks must be {self.hop} samples, got {tuple(chunk.shape)}")
        self.history = torch.cat([self.history[self.hop:], chunk])

        spec = torch.fft.rfft(self.history[-self.n_fft:] * self.window)[:, None]  # (F, 1)
        long = None
        if self.long_factor:
            long_spec = torch.fft.rfft(self.history[-self.long_n_fft:] * self.long_window)[:, None]
            long = pool_long_mag(long_spec, self.long_factor)  # (1, F)
        x = input_frames(spec, long, self.cfg)  # (1, n_in)

        pred_x, pred_spec = x, spec

        if isinstance(self.model, SpikingModel):
            if self.state is None:
                self.state = self.model.init_state((1,), self.device)
            pred, self.state = self.model.step(x, self.state)

        elif self.future_frames:
            # Initially supply silent history, just like offline inference.
            if self.frames is None:
                self.frames = [
                    (torch.zeros_like(x), torch.zeros_like(spec))
                    for _ in range(self.past_frames)
                ]

            self.frames.append((x, spec))

            window_size = (
                self.past_frames + 1 + self.future_frames
            )

            # Wait until enough future frames have arrived.
            if len(self.frames) < window_size:
                return torch.zeros(self.hop, device=self.device)

            window = torch.cat(
                [item[0] for item in self.frames], dim=0
            )

            # The target is past_frames positions into the window.
            pred_x, pred_spec = self.frames[self.past_frames]
            pred = self.model.forward_valid(window)

            # Advance the window by one frame.
            self.frames.pop(0)

        else:
            if self.frames is None:
                self.frames = torch.zeros(
                    self.model.context, x.shape[-1], device=self.device
                )

            self.frames = torch.cat([self.frames[1:], x])
            pred = self.model.forward_valid(self.frames)

        out = output_spec(pred, pred_x, pred_spec, self.cfg)[:, 0]
        frame = torch.fft.irfft(out, n=self.n_fft) * self.window

        self.pending += frame
        self.envelope += self.window ** 2
        # The oldest hop samples get no more frames: they're final
        done = self.pending[:self.hop] / self.envelope[:self.hop].clamp(min=1e-8)
        zeros = torch.zeros(self.hop, device=self.device)
        self.pending = torch.cat([self.pending[self.hop:], zeros])
        self.envelope = torch.cat([self.envelope[self.hop:], zeros])
        return done
