"""
GSU-DBNet (Meng et al., arXiv 2606.23761, "Neuromorphic Speech Enhancement with
Dual-Branch Spiking Neural Networks"), re-implemented from the paper as a spiking
baseline from the literature. No code was released; where the paper doesn't say,
the choice made here is marked "assumed".

  noisy STFT (Hann 400, hop 100, n_fft 512; real, imag, |X| as 3 channels)
  -> encoder: 3 x [Conv2d, GroupNorm, PReLU, CBAM], 16 / 32 / 64 channels,
     frequency 257 -> 129 -> 65 -> 65
  -> separator: 2 x DP-GSU (BiGSU along frequency, GSU along time, H = 128;
     each + linear, GroupNorm, residual), then PReLU and a 1x1 conv
  -> two decoders with U-Net skips: complex (tanh -> DeepFilter coefficients,
     3 bins x 5 frames) and magnitude (sigmoid mask on |X|, noisy phase);
     fused Y = a * Y_c + (1 - a) * Y_m -> iSTFT

GSU (eqs. 3-4): g = W_ih x_t + W_hh h_{t-1} + b, split in two; f = sigmoid(g1);
c_t = f c_{t-1} + (1 - f) g2; h_t = Heaviside(c_t), triangular surrogate gradient
(gamma = 1). No reset, threshold 0.

Assumed: conv kernels (time x frequency) 1x5 / 2x3 / 1x1 with frequency strides
2 / 2 / 1 and causal time padding (the paper's "(5,2), (2,1), (1,1)" pairs are
ambiguous; these give 379 k parameters, the paper says 0.39 M); GroupNorm with 1 group
(over channels, time and frequency: not causal); CBAM reduction 4 with 7x7 spatial
attention (global pooling: not causal); BiGSU directions concatenated (2H) before
the linear layer; decoders mirror the encoder with transposed convs on the
concatenated skips; DeepFilter causal (current + 4 past frames, bins f-1 .. f+1);
the fusion weight a learned (sigmoid, starts at 0.5).

It works on waveforms at 16 kHz and has its own STFT, so it doesn't use the
[stft] and [model] settings. src/train_gsu_dbnet.py trains and tests it.
"""
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT, WIN, HOP = 512, 400, 100
DF_T, DF_F = 5, 3  # DeepFilter orders: time taps, frequency taps

ForwardStep = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
BackwardStep = Callable[..., tuple[torch.Tensor, torch.Tensor]]


class Heaviside(torch.autograd.Function):
    """A spike where c >= 0, with the triangular surrogate gradient of width gamma."""

    @staticmethod
    def forward(ctx, c: torch.Tensor, gamma: float) -> torch.Tensor:
        ctx.save_for_backward(c)
        ctx.gamma = gamma
        return (c >= 0).to(c.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        (c,) = ctx.saved_tensors
        gamma = ctx.gamma
        return grad * (gamma - c.abs()).clamp_min(0) / (gamma * gamma), None


def forward_step(gates: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One GSU step: the gates (N, 2H) and the old state (N, H) -> new state, forget gate, spikes."""
    g1, g2 = gates.chunk(2, -1)
    f = torch.sigmoid(g1)
    c = f * c + (1 - f) * g2
    return c, f, (c >= 0).to(c.dtype)


def backward_step(dout: torch.Tensor, dh_rec: torch.Tensor, c: torch.Tensor, c_prev: torch.Tensor,
                  f: torch.Tensor, g2: torch.Tensor, dc_next: torch.Tensor,
                  gamma: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of forward_step: of the gates (N, 2H), and of the state passed on to the step before."""
    dh = dout + dh_rec
    dc = dh * (gamma - c.abs()).clamp_min(0) / (gamma * gamma) + dc_next
    dg1 = dc * (c_prev - g2) * f * (1 - f)
    dg2 = dc * (1 - f)
    return torch.cat([dg1, dg2], -1), dc * f


class GSUSeq(torch.autograd.Function):
    """The GSU recurrence with hand-written backpropagation through time: the same
    gradients as autograd of GSU.reference, without a graph per step.
    gx (L, N, 2H) input projections, whh (2H, H) -> spikes (L, N, H)."""

    @staticmethod
    def forward(ctx, gx: torch.Tensor, whh: torch.Tensor, gamma: float,
                step: ForwardStep, step_back: BackwardStep) -> torch.Tensor:
        length, n, two_h = gx.shape
        hidden = two_h // 2
        c = gx.new_zeros(n, hidden)
        h = gx.new_zeros(n, hidden)
        cs, fs, hs, g2s = [], [], [], []
        whh_t = whh.t()
        for t in range(length):
            gates = torch.addmm(gx[t], h, whh_t)
            c, f, h = step(gates, c)
            cs.append(c)
            fs.append(f)
            hs.append(h)
            g2s.append(gates[:, hidden:])
        cs, fs, hs, g2s = (torch.stack(v) for v in (cs, fs, hs, g2s))
        ctx.save_for_backward(gx, whh, cs, fs, hs, g2s)
        ctx.gamma, ctx.step_back = gamma, step_back
        return hs

    @staticmethod
    def backward(ctx, dhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        gx, whh, cs, fs, hs, g2s = ctx.saved_tensors
        length, n, two_h = gx.shape
        zero = gx.new_zeros(n, two_h // 2)
        dgates: list[torch.Tensor] = []
        dh_rec, dc_next = zero, zero
        for t in range(length - 1, -1, -1):
            c_prev = cs[t - 1] if t else zero
            dg, dc_next = ctx.step_back(dhs[t], dh_rec, cs[t], c_prev, fs[t], g2s[t], dc_next, ctx.gamma)
            dgates.append(dg)
            dh_rec = dg @ whh
        dgates_all = torch.stack(dgates[::-1])
        h_prev = torch.cat([zero[None], hs[:-1]], 0)
        dwhh = torch.einsum("lng,lnh->gh", dgates_all, h_prev)
        return dgates_all, dwhh, None, None, None


class GSU(nn.Module):
    """Gated spiking unit over a sequence: (N, L, I) -> spikes (N, L, H)."""

    def __init__(self, inp: int, hidden: int, gamma: float = 1.0) -> None:
        super().__init__()
        self.ih = nn.Linear(inp, 2 * hidden)
        self.hh = nn.Linear(hidden, 2 * hidden, bias=False)
        self.hidden, self.gamma = hidden, gamma
        self.step, self.step_back = forward_step, backward_step  # GSUDBNet.compile_steps swaps them

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        gx = self.ih(x).transpose(0, 1)  # (L, N, 2H): all steps at once; only the recurrence is a loop
        if reverse:
            gx = gx.flip(0)
        h = GSUSeq.apply(gx.contiguous(), self.hh.weight, self.gamma, self.step, self.step_back)
        if reverse:
            h = h.flip(0)
        return h.transpose(0, 1)

    def reference(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """The same as forward, with plain autograd (slow): what the tests check GSUSeq against."""
        n, length, _ = x.shape
        gx = self.ih(x)
        h = x.new_zeros(n, self.hidden)
        c = x.new_zeros(n, self.hidden)
        out: list[torch.Tensor] = []
        for t in range(length - 1, -1, -1) if reverse else range(length):
            g1, g2 = (gx[:, t] + self.hh(h)).chunk(2, -1)
            f = torch.sigmoid(g1)
            c = f * c + (1 - f) * g2
            h = Heaviside.apply(c, self.gamma)
            out.append(h)
        return torch.stack(out[::-1] if reverse else out, 1)


class DPGSU(nn.Module):
    """Frequency path (bidirectional GSU over bins), then time path (GSU over frames),
    each + linear, GroupNorm and a residual. (B, C, T, F) -> the same shape."""

    def __init__(self, ch: int = 64, hidden: int = 128, freq_path: bool = True, time_path: bool = True) -> None:
        super().__init__()
        self.freq_path, self.time_path = freq_path, time_path
        if freq_path:
            self.f_fwd, self.f_bwd = GSU(ch, hidden), GSU(ch, hidden)
            self.f_lin, self.f_norm = nn.Linear(2 * hidden, ch), nn.GroupNorm(1, ch)
        if time_path:
            self.t_gsu = GSU(ch, hidden)
            self.t_lin, self.t_norm = nn.Linear(hidden, ch), nn.GroupNorm(1, ch)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, c, t, f = z.shape
        if self.freq_path:
            x = z.permute(0, 2, 3, 1).reshape(b * t, f, c)
            y = self.f_lin(torch.cat([self.f_fwd(x), self.f_bwd(x, reverse=True)], -1))
            z = z + self.f_norm(y.reshape(b, t, f, c).permute(0, 3, 1, 2))
        if self.time_path:
            x = z.permute(0, 3, 2, 1).reshape(b * f, t, c)
            y = self.t_lin(self.t_gsu(x))
            z = z + self.t_norm(y.reshape(b, f, t, c).permute(0, 3, 2, 1))
        return z


def freq_conv(x: torch.Tensor, conv: nn.Conv2d | nn.ConvTranspose2d) -> torch.Tensor:
    """A (1, k) Conv2d or ConvTranspose2d (stride (1, s), padding (0, p)) as unfold / fold
    and one matrix product: the same result, faster on AMD GPUs, where MIOpen's (1, k)
    strided kernels are slow in the backward pass. x is (B, C, T, F)."""
    b, _, t, f = x.shape
    k, stride, pad = conv.weight.shape[-1], conv.stride[1], conv.padding[1]
    if isinstance(conv, nn.ConvTranspose2d):
        w = conv.weight[:, :, 0]  # (C_in, C_out, k)
        cols = torch.einsum("bctf,cok->boktf", x, w).reshape(b, -1, t * f)
        full = (f - 1) * stride + k
        y = F.fold(cols, (t, full), (1, k), stride=(1, stride))  # (B, C_out, T, full)
        y = y[..., pad: full - pad]
    else:
        w = conv.weight[:, :, 0]  # (C_out, C_in, k)
        cols = F.pad(x, (pad, pad)).unfold(3, k, stride)  # (B, C, T, F_out, k)
        y = torch.einsum("bctfk,ock->botf", cols, w)
    return y if conv.bias is None else y + conv.bias[None, :, None, None]


class CBAM(nn.Module):
    """Convolutional block attention: a weight per channel, then a weight per (frame, bin)."""

    def __init__(self, ch: int, reduction: int = 4, kernel: int = 7) -> None:
        super().__init__()
        inner = max(ch // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(ch, inner, 1), nn.ReLU(), nn.Conv2d(inner, ch, 1))
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))
        x = x * torch.sigmoid(channel)
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(pooled))


class EncBlock(nn.Module):
    """Conv2d (kt x kf, frequency stride sf, causal in time), GroupNorm, PReLU, CBAM."""

    def __init__(self, cin: int, cout: int, kt: int, kf: int, sf: int) -> None:
        super().__init__()
        self.kt = kt
        self.conv = nn.Conv2d(cin, cout, (kt, kf), stride=(1, sf), padding=(0, kf // 2))
        self.norm, self.act, self.att = nn.GroupNorm(1, cout), nn.PReLU(cout), CBAM(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kt == 1:
            x = freq_conv(x, self.conv)
        else:
            x = self.conv(F.pad(x, (0, 0, self.kt - 1, 0)))  # past frames only
        return self.att(self.act(self.norm(x)))


class DecBlock(nn.Module):
    """Transposed conv over frequency on the input joined with its skip; GroupNorm and PReLU unless last."""

    def __init__(self, cin: int, cout: int, kf: int, sf: int, last: bool = False) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(cin, cout, (1, kf), stride=(1, sf), padding=(0, kf // 2))
        self.post = nn.Identity() if last else nn.Sequential(nn.GroupNorm(1, cout), nn.PReLU(cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.post(freq_conv(torch.cat([x, skip], 1), self.conv))


class Decoder(nn.Module):
    """The encoder mirrored: (B, 64, T, 65) and the three skips -> (B, out_ch, T, 257)."""

    def __init__(self, out_ch: int) -> None:
        super().__init__()
        self.d3, self.d2 = DecBlock(128, 32, 1, 1), DecBlock(64, 16, 3, 2)
        self.d1 = DecBlock(32, out_ch, 5, 2, last=True)

    def forward(self, z: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        e1, e2, e3 = skips
        return self.d1(self.d2(self.d3(z, e3), e2), e1)


def stft(wav: torch.Tensor) -> torch.Tensor:
    """(B, samples) -> complex (B, F, T)."""
    window = torch.hann_window(WIN, device=wav.device)
    return torch.stft(wav, N_FFT, HOP, WIN, window, return_complex=True)


def istft(spec: torch.Tensor, length: int) -> torch.Tensor:
    window = torch.hann_window(WIN, device=spec.device)
    return torch.istft(spec, N_FFT, HOP, WIN, window, length=length)


def deep_filter(coef: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """coef: (B, 2 * DF_F * DF_T, T, F) real and imaginary coefficients; x: complex (B, T, F).
    Causal in time: Y[t, f] = sum over i, tau of H[t, f, i, tau] * X[t - tau, f + i - 1]."""
    b, _, t, f = coef.shape
    h = torch.complex(*coef.view(b, 2, DF_F, DF_T, t, f).unbind(1))  # (B, DF_F, DF_T, T, F)
    padded = F.pad(torch.view_as_real(x), (0, 0, 1, 1, DF_T - 1, 0))  # frequency +-1, time: the past
    padded = torch.view_as_complex(padded.contiguous())  # (B, T + DF_T - 1, F + 2)
    y = torch.zeros_like(x)
    for i in range(DF_F):
        for tau in range(DF_T):
            start = DF_T - 1 - tau
            y = y + h[:, i, tau] * padded[:, start: start + t, i: i + f]
    return y


class GSUDBNet(nn.Module):
    """The whole network. The four switches leave out a path or a branch, for the paper's ablations."""

    def __init__(self, hidden: int = 128, blocks: int = 2, freq_path: bool = True, time_path: bool = True,
                 mag_branch: bool = True, comp_branch: bool = True) -> None:
        super().__init__()
        if not (mag_branch or comp_branch):
            raise ValueError("GSUDBNet needs the magnitude branch, the complex branch or both")
        self.enc = nn.ModuleList([EncBlock(3, 16, 1, 5, 2), EncBlock(16, 32, 2, 3, 2), EncBlock(32, 64, 1, 1, 1)])
        self.sep = nn.Sequential(*[DPGSU(64, hidden, freq_path, time_path) for _ in range(blocks)])
        self.post = nn.Sequential(nn.PReLU(64), nn.Conv2d(64, 64, 1))
        self.mag_branch, self.comp_branch = mag_branch, comp_branch
        self.dec_c = Decoder(2 * DF_F * DF_T) if comp_branch else None
        self.dec_m = Decoder(1) if mag_branch else None
        self.alpha = nn.Parameter(torch.zeros(()))  # fusion weight sigmoid(alpha), starts at 0.5

    def compile_steps(self) -> None:
        """Runs every GSU step as one compiled kernel (torch.compile) from now on. The loop
        over the steps is what takes the time on a GPU, each step being many small kernels."""
        step = torch.compile(forward_step, dynamic=True)
        step_back = torch.compile(backward_step, dynamic=True)
        for module in self.modules():
            if isinstance(module, GSU):
                module.step, module.step_back = step, step_back

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, samples) -> the enhanced audio (B, samples) and its spectrum, complex (B, F, T)."""
        x = stft(wav).transpose(1, 2)  # (B, T, F)
        h = torch.stack([x.real, x.imag, x.abs()], 1)  # (B, 3, T, F)
        skips: list[torch.Tensor] = []
        for block in self.enc:
            h = block(h)
            skips.append(h)
        z = self.post(self.sep(h))
        outs: list[torch.Tensor] = []
        if self.dec_c is not None:
            outs.append(deep_filter(torch.tanh(self.dec_c(z, skips)), x))
        if self.dec_m is not None:
            outs.append(torch.sigmoid(self.dec_m(z, skips))[:, 0] * x)  # a mask on |X|, noisy phase
        if len(outs) == 2:
            a = torch.sigmoid(self.alpha)
            y = a * outs[0] + (1 - a) * outs[1]
        else:
            y = outs[0]
        y = y.transpose(1, 2)
        return istft(y, wav.shape[-1]), y


def compressed(spec: torch.Tensor, power: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    """A spectrum with its magnitude raised to `power`: (the magnitude, the complex spectrum)."""
    mag = spec.abs().clamp_min(1e-8)
    return mag ** power, spec / mag * mag ** power


def loss_fn(est_wav: torch.Tensor, est_spec: torch.Tensor, clean: torch.Tensor,
            complex_weight: float = 30.0, mag_weight: float = 70.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Eq. 8: complex_weight * (|dr|^2 + |di|^2) + mag_weight * |dm|^2 on power-law
    compressed (0.3) spectra, minus the SI-SNR (dB) of the waveform.
    Returns the total and its parts ("ri", "mag", "sisnr")."""
    est_mag, est_complex = compressed(est_spec)
    clean_mag, clean_complex = compressed(stft(clean))
    loss_ri = (est_complex - clean_complex).abs().pow(2).mean()
    loss_mag = (est_mag - clean_mag).pow(2).mean()
    e = est_wav - est_wav.mean(-1, keepdim=True)
    c = clean - clean.mean(-1, keepdim=True)
    target = (e * c).sum(-1, keepdim=True) / (c.pow(2).sum(-1, keepdim=True) + 1e-8) * c
    ratio = target.pow(2).sum(-1) / ((e - target).pow(2).sum(-1) + 1e-8)
    sisnr = (10 * torch.log10(ratio + 1e-8)).mean()
    total = complex_weight * loss_ri + mag_weight * loss_mag - sisnr
    return total, {"ri": loss_ri.item(), "mag": loss_mag.item(), "sisnr": sisnr.item()}
