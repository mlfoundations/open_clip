"""Plain-torch audio front-end ops: band-limited resampling and log-mel spectrograms.

Numerically equivalent to ``torchaudio.functional.resample`` (``sinc_interp_hann``) and
``torchaudio.transforms.MelSpectrogram`` (HTK mel scale, no filter norm) + ``AmplitudeToDB(top_db=None)``,
which are themselves plain torch. Kernels, windows and filter banks are cached per configuration.
"""
import math
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@lru_cache(maxsize=16)
@torch.inference_mode(False)  # cached tensors must stay usable outside inference mode
def _sinc_resample_kernel(
        orig_freq: int,
        new_freq: int,
        dtype: torch.dtype,
        lowpass_filter_width: int = 6,
        rolloff: float = 0.99,
) -> Tuple[torch.Tensor, int]:
    # orig_freq / new_freq are already divided by their gcd
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, dtype=dtype)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=dtype)[:, None, None] / new_freq + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernel = torch.where(t == 0, torch.tensor(1.0).to(t), t.sin() / t)
    kernel *= window * (base_freq / orig_freq)
    return kernel, width


def resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """Resample ``waveform`` (..., time) from ``orig_freq`` to ``new_freq`` with a Hann-windowed sinc filter."""
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError(f"Sample rates must be positive, got {orig_freq} -> {new_freq}.")
    if int(orig_freq) != orig_freq or int(new_freq) != new_freq:
        raise ValueError(f"Sample rates must be integers, got {orig_freq} -> {new_freq}.")
    if orig_freq == new_freq:
        return waveform
    if not waveform.is_floating_point():
        raise TypeError(f"Expected a floating point waveform, got {waveform.dtype}.")
    if waveform.shape[-1] == 0:
        return waveform
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig, new = int(orig_freq) // gcd, int(new_freq) // gcd
    kernel, width = _sinc_resample_kernel(orig, new, waveform.dtype)
    kernel = kernel.to(waveform.device)

    shape = waveform.shape
    waveform = waveform.reshape(-1, shape[-1])
    length = waveform.shape[-1]
    waveform = F.pad(waveform, (width, width + orig))
    out = F.conv1d(waveform[:, None], kernel, stride=orig)
    out = out.transpose(1, 2).reshape(waveform.shape[0], -1)
    # float32 ceil (not math.ceil) to match torchaudio's output length exactly, e.g. 1110642 @ 44.1k -> 32k
    # is 805908.03 but rounds to 805908.0 in float32
    out = out[..., :int(torch.ceil(torch.as_tensor(new * length / orig, dtype=torch.float32)))]
    return out.reshape(shape[:-1] + out.shape[-1:])


def _hz_to_mel(freq: float) -> float:
    return 2595.0 * math.log10(1.0 + freq / 700.0)


def _mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def mel_filterbank(n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int) -> torch.Tensor:
    """HTK-scale triangular mel filter bank (``n_freqs``, ``n_mels``), unnormalized."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = -slopes[:, :-2] / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)


def _hz_to_mel_slaney(freq: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        return min_log_mel + math.log(freq / min_log_hz) / logstep
    return freq / f_sp


def _mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    linear = f_sp * mels
    log = min_log_hz * torch.exp(logstep * (mels - min_log_mel))
    return torch.where(mels >= min_log_mel, log, linear)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def mel_filterbank_slaney(n_fft: int, f_min: float, f_max: float, n_mels: int, sample_rate: int) -> torch.Tensor:
    """Slaney-scale triangular mel filter bank (``n_fft // 2 + 1``, ``n_mels``) with area normalization (matches librosa)."""
    all_freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate, dtype=torch.float64, device="cpu")
    m_pts = torch.linspace(
        _hz_to_mel_slaney(f_min), _hz_to_mel_slaney(f_max), n_mels + 2, dtype=torch.float64, device="cpu",
    )
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = -slopes[:, :-2] / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)
    enorm = 2.0 / (f_pts[2:] - f_pts[:-2])
    return (fb * enorm.unsqueeze(0)).to(torch.float32)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _hann_window(win_length: int) -> torch.Tensor:
    return torch.hann_window(win_length, dtype=torch.float32, device="cpu")


def log_mel_spectrogram(
        waveform: torch.Tensor,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        win_length: Optional[int] = None,
        *,
        max_frames: Optional[int] = None,
) -> torch.Tensor:
    """Power mel spectrogram in dB (``10 * log10(max(x, 1e-10))``), shape (..., n_mels, frames).

    Centered, reflect-padded STFT with a periodic Hann window, optionally limited to the first ``max_frames``.
    """
    win_length = win_length or n_fft
    f_max = float(sample_rate // 2) if f_max is None else f_max
    window = _hann_window(win_length).to(device=waveform.device, dtype=waveform.dtype)
    fb = mel_filterbank(n_fft // 2 + 1, float(f_min), float(f_max), n_mels, int(sample_rate))
    fb = fb.to(device=waveform.device, dtype=waveform.dtype)

    shape = waveform.shape
    x = waveform.reshape(-1, shape[-1])
    center = True
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        pad = n_fft // 2
        padded_samples = (max_frames - 1) * hop_length + n_fft
        if shape[-1] + 2 * pad >= padded_samples + hop_length:
            prefix_samples = padded_samples - pad
            # Left reflection needs sample `pad`; any right reflection uses the original waveform end.
            x = x[..., :max(prefix_samples, pad + 1)]
            x = F.pad(x, (pad, max(0, prefix_samples - shape[-1])), mode="reflect")[..., :padded_samples]
            center = False

    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode="reflect",
        return_complex=True,
    ).abs().pow(2.0)
    spec = spec.reshape(shape[:-1] + spec.shape[-2:])
    mel = torch.matmul(spec.transpose(-1, -2), fb).transpose(-1, -2)
    return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))


class LogMelFrontend(nn.Module):
    """Pure-torch STFT + Slaney log-mel frontend (drop-in replacement for torchlibrosa Spectrogram + LogmelFilterBank).

    Holds the Hann window and Slaney mel filter bank as non-persistent fp32 buffers that rebuild in fp32 across
    ``.to(dtype)`` calls so the frontend stays numerically sound under fp16/bf16, pure_fp16/pure_bf16, and AMP.
    """

    def __init__(
            self,
            sample_rate: int = 48000,
            n_fft: int = 1024,
            hop_length: int = 480,
            win_length: Optional[int] = None,
            n_mels: int = 64,
            f_min: float = 0.0,
            f_max: Optional[float] = None,
            center: bool = True,
            pad_mode: str = "reflect",
            ref: float = 1.0,
            amin: float = 1e-10,
            top_db: Optional[float] = None,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length or n_fft)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(sample_rate) / 2.0 if f_max is None else float(f_max)
        self.center = center
        self.pad_mode = pad_mode
        self.ref = float(ref)
        self.amin = float(amin)
        if top_db is not None and top_db < 0:
            raise ValueError(f"top_db must be non-negative, got {top_db}.")
        self.top_db = top_db

        self.register_buffer("window", self._build_window(), persistent=False)
        self.register_buffer("mel_fb", self._build_mel_fb(), persistent=False)

    def _build_window(self, device: Optional[torch.device] = None) -> torch.Tensor:
        target = torch.get_default_device() if device is None else device
        return _hann_window(self.win_length).to(device=target, dtype=torch.float32, copy=True)

    def _build_mel_fb(self, device: Optional[torch.device] = None) -> torch.Tensor:
        target = torch.get_default_device() if device is None else device
        return mel_filterbank_slaney(
            self.n_fft, self.f_min, self.f_max, self.n_mels, self.sample_rate,
        ).to(device=target, dtype=torch.float32, copy=True)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Rebuild unconditionally in fp32 (covers lp casts and meta -> to_empty() uninitialized buffers).
        self.window = self._build_window(self.window.device)
        self.mel_fb = self._build_mel_fb(self.mel_fb.device)
        return self

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert raw waveforms ``(B, T)`` to log-mel spectrograms ``(B, 1, frames, n_mels)`` in fp32."""
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            x = waveform.float()
            # Wrappers such as FSDP can cast buffers without calling _apply.
            window = self.window if self.window.dtype == torch.float32 else self._build_window(x.device)
            mel_fb = self.mel_fb if self.mel_fb.dtype == torch.float32 else self._build_mel_fb(x.device)
            if window.device != x.device:
                window = window.to(device=x.device)
            if mel_fb.device != x.device:
                mel_fb = mel_fb.to(device=x.device)
            stft = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=window,
                center=self.center,
                pad_mode=self.pad_mode,
                return_complex=True,
            )
            power = (stft.real.square() + stft.imag.square()).transpose(1, 2).unsqueeze(1)
            mel = torch.matmul(power, mel_fb)
            log_spec = 10.0 * torch.log10(torch.clamp(mel, min=self.amin))
            if self.ref != 1.0:
                log_spec = log_spec - 10.0 * math.log10(max(self.amin, self.ref))
            if self.top_db is not None:
                log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - self.top_db)
            return log_spec


class DropStripes(nn.Module):
    """Randomly zero out contiguous stripes along time (dim=2) or frequency (dim=3) during training."""

    def __init__(self, dim: int, drop_width: int, stripes_num: int):
        super().__init__()
        if dim not in (2, 3):
            raise ValueError(f"DropStripes dim must be 2 (time) or 3 (freq), got {dim}")
        self.dim = dim
        self.drop_width = drop_width
        self.stripes_num = stripes_num

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D spectrogram tensor (B, C, T, F), got shape {tuple(x.shape)}")
        if not self.training or self.stripes_num <= 0 or self.drop_width <= 1:
            return x
        total_width = x.shape[self.dim]
        max_drop = min(self.drop_width, total_width)
        if max_drop <= 1:
            return x
        batch_size = x.shape[0]
        device = x.device
        widths = torch.randint(0, max_drop, (batch_size, self.stripes_num, 1), device=device)
        max_bgn = total_width - widths + 1
        starts = (torch.rand((batch_size, self.stripes_num, 1), device=device) * max_bgn).to(torch.long)
        pos = torch.arange(total_width, device=device).view(1, 1, total_width)
        dropped = ((pos >= starts) & (pos < starts + widths)).any(dim=1)
        dropped = dropped[:, None, :, None] if self.dim == 2 else dropped[:, None, None, :]
        return x.masked_fill(dropped, 0)


class SpecAugmentation(nn.Module):
    """SpecAugment random time and frequency stripe masking (Park et al., 2019)."""

    def __init__(
            self,
            time_drop_width: int,
            time_stripes_num: int,
            freq_drop_width: int,
            freq_stripes_num: int,
    ):
        super().__init__()
        self.time_dropper = DropStripes(dim=2, drop_width=time_drop_width, stripes_num=time_stripes_num)
        self.freq_dropper = DropStripes(dim=3, drop_width=freq_drop_width, stripes_num=freq_stripes_num)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.freq_dropper(self.time_dropper(x))
