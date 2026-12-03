"""Streaming log-Mel frontend and a deterministic synthetic audio codec."""

import wave
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torchaudio.functional import melscale_fbanks

from .protocol import AUDIO_VOCAB_SIZE, K

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280
N_MELS = 64
AUDIO_DOWNSAMPLE = 4


class BaseAudioCodec(ABC):
    sample_rate = SAMPLE_RATE

    @abstractmethod
    def encode(self, source):
        """Encode a source into a tensor of discrete audio frames."""

    @abstractmethod
    def decode(self, codes):
        """Return mono float PCM from complete, undelayed audio frames."""

    def save_wav(self, path, pcm):
        samples = (pcm.detach().cpu().clamp(-1, 1) * 32767).round().to(torch.int16)
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            out.writeframes(samples.numpy().astype("<i2", copy=False).tobytes())


class AudioFrontend(torch.nn.Module):
    n_fft, hop, n_mels = 512, 80, N_MELS
    frames_per_chunk = CHUNK_SAMPLES // hop

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(self.n_fft))
        self.register_buffer("mel", melscale_fbanks(
            self.n_fft // 2 + 1, 0., SAMPLE_RATE / 2, self.n_mels, SAMPLE_RATE
        ))

    def initial_state(self):
        return self.window.new_zeros(self.n_fft - self.hop)

    def step(self, pcm, state):
        """Consume a hop-aligned PCM chunk and retain causal FFT history."""
        if pcm.ndim != 1 or pcm.numel() % self.hop:
            raise ValueError("expected mono PCM in whole Mel hops")
        if not pcm.numel():
            return self.mel.new_empty((0, self.n_mels)), state
        samples = torch.cat((state, pcm.to(self.window)))
        frames = samples.unfold(0, self.n_fft, self.hop)
        power = torch.fft.rfft(frames * self.window).abs().square()
        return (power @ self.mel).clamp_min(1e-6).log(), samples[-state.numel():]

    def forward(self, pcm):
        padded = F.pad(pcm, (0, -pcm.numel() % self.hop))
        return self.step(padded, self.initial_state())[0]

    def chunks(self, pcm):
        padded = F.pad(pcm, (0, -pcm.numel() % CHUNK_SAMPLES))
        return self(padded).reshape(-1, self.frames_per_chunk, self.n_mels)


class ToyRVQCodec(BaseAudioCodec):
    """Four parameters per UTF-8 byte: pitch, two formants, and envelope."""

    frame_samples = 320

    def __init__(self):
        self.time = torch.arange(self.frame_samples) / self.sample_rate
        self.window = torch.hann_window(self.frame_samples, periodic=False).sqrt()
        self.table = self.decode(self.codes_for_bytes(list(range(256)))).view(256, -1)

    @staticmethod
    def codes_for_bytes(values):
        byte = torch.as_tensor(values, dtype=torch.long)
        return (byte[:, None] * byte.new_tensor([1, 61, 109, 173])
                + byte.new_tensor([0, 13, 41, 97])) % AUDIO_VOCAB_SIZE

    def encode(self, source):
        if isinstance(source, str):
            return self.codes_for_bytes(list(source.encode("utf-8")))
        # Input fixtures are exact concatenations from this waveform table.
        frames = torch.as_tensor(source, dtype=torch.float32).cpu().reshape(-1, self.frame_samples)
        return self.codes_for_bytes(torch.cdist(frames, self.table).argmin(dim=-1))

    def synthesize(self, text):
        byte = list(text.encode("utf-8"))
        return self.table[byte].flatten()

    def decode(self, codes):
        if codes.ndim != 2 or codes.size(1) != K:
            raise ValueError(f"expected audio codes of shape (T, {K})")
        codes = codes.detach().cpu()
        active = ((codes >= 0) & (codes < AUDIO_VOCAB_SIZE)).all(-1, keepdim=True)
        pitch, f1, f2, envelope = codes.float().clamp(0, 255).unbind(-1)
        harmonics = (95 + 1.1 * pitch[:, None]) * torch.arange(1, 13)
        f1, f2 = 320 + 3 * f1[:, None], 1150 + 6 * f2[:, None]
        weights = (
            0.35 * torch.exp(-((harmonics - f1) / 240).square())
            + 0.25 * torch.exp(-((harmonics - f2) / 460).square())
        ) / torch.arange(1, 13).sqrt()
        phase = 2 * torch.pi * harmonics[..., None] * self.time
        audio = (weights[..., None] * phase.sin()).sum(1)
        gain = 0.22 + 0.33 * envelope[:, None] / 255
        return (audio * gain * self.window * active).flatten()
