"""Temporal Transformer with explicit KV state and a causal RVQ depth head."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .codec import AUDIO_DOWNSAMPLE, N_MELS
from .protocol import AUDIO_PAD, AUDIO_SILENCE, IGNORE, K, VOCAB_SIZE


@dataclass
class ModelConfig:
    dim: int = 384
    layers: int = 12
    heads: int = 6
    kv_heads: int = 3
    ff_dim: int = 1024
    depth_dim: int = 128
    audio_loss_weight: float = 1.0
    silence_loss_weight: float = 0.25

    @classmethod
    def preset(cls, name):
        return cls(*{
            "tiny": (192, 8, 6, 3, 512, 96),
            "small": (384, 12, 6, 3, 1024, 128),
            "medium": (640, 18, 10, 5, 1728, 192),
        }[name])


class KVCache:
    def __init__(self, layers):
        self.entries = [None] * layers

    @property
    def length(self):
        return 0 if self.entries[0] is None else self.entries[0][0].size(-2)

    def append(self, layer, key, value):
        previous = self.entries[layer]
        if previous is not None:
            key = torch.cat((previous[0], key), dim=-2)
            value = torch.cat((previous[1], value), dim=-2)
        self.entries[layer] = (key, value)
        return key, value


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)

    def forward(self, inputs):
        return F.rms_norm(inputs, self.normalized_shape, self.weight.to(inputs.dtype), self.eps)


class Attention(nn.Module):
    def __init__(self, dim, heads, kv_heads):
        super().__init__()
        self.heads, self.kv_heads, self.width = heads, kv_heads, dim // heads
        if dim % heads or heads % kv_heads or self.width % 2:
            raise ValueError("incompatible even RoPE head dimensions")
        self.qkv = nn.Linear(dim, (heads + 2 * kv_heads) * self.width, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, rope, mask, cache, layer):
        batch, steps, _ = x.shape
        q, k, v = self.qkv(x).view(batch, steps, -1, self.width).transpose(1, 2).split(
            (self.heads, self.kv_heads, self.kv_heads), dim=1
        )
        cos, sin = rope

        def rotate(tensor):
            a, b = tensor.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(tensor.dtype)

        q, k = rotate(q), rotate(k)
        if cache is not None:
            k, v = cache.append(layer, k, v)
        # The identical-length path can use the fused causal kernel. A cached
        # chunk needs a lower-right aligned mask; a single query sees every key.
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and steps > 1,
            enable_gqa=self.heads != self.kv_heads,
        )
        return self.out(x.transpose(1, 2).reshape(batch, steps, -1))


class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, ff_dim):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = Attention(dim, heads, kv_heads)
        self.ff_norm = RMSNorm(dim)
        self.up = nn.Linear(dim, 2 * ff_dim, bias=False)
        self.down = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x, rope, mask, cache, layer):
        x = x + self.attn(self.attn_norm(x), rope, mask, cache, layer)
        gate, value = self.up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class Transformer(nn.Module):
    def __init__(self, dim, layers, heads, kv_heads, ff_dim):
        super().__init__()
        self.blocks = nn.ModuleList(Block(dim, heads, kv_heads, ff_dim) for _ in range(layers))
        self.norm = RMSNorm(dim)
        width = dim // heads
        self.register_buffer("inv_freq", 10000 ** (-torch.arange(0, width, 2) / width),
                             persistent=False)

    def forward(self, x, cache=None):
        offset, steps = (cache.length if cache is not None else 0), x.size(1)
        pos = torch.arange(offset, offset + steps, device=x.device)
        theta = pos[:, None] * self.inv_freq.float()
        rope = theta.cos(), theta.sin()
        mask = torch.arange(offset + steps, device=x.device) <= pos[:, None] if offset and steps > 1 else None
        for layer, block in enumerate(self.blocks):
            x = block(x, rope, mask, cache, layer)
        return self.norm(x)


class AudioAdapter(nn.Module):
    downsample = AUDIO_DOWNSAMPLE

    def __init__(self, dim):
        super().__init__()
        # Non-overlapping Conv windows keep chunk boundaries identical to batch mode.
        self.conv = nn.Sequential(nn.Conv1d(N_MELS, dim, 2, stride=2), nn.GELU(),
                                  nn.Conv1d(dim, dim, 2, stride=2))
        self.project = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim),
                                     nn.GELU(), nn.Linear(dim, dim))

    def forward(self, mel):
        return self.project(self.conv(mel.transpose(1, 2)).transpose(1, 2))


class DepthAudioHead(nn.Module):
    vocab_size = AUDIO_SILENCE + 1

    def __init__(self, dim, depth_dim):
        super().__init__()
        self.condition = nn.Linear(2 * dim, depth_dim, bias=False)
        self.position = nn.Parameter(torch.empty(K, depth_dim))
        self.code_embed = nn.Embedding((K - 1) * self.vocab_size, depth_dim)
        self.transformer = Transformer(depth_dim, 2, 4, 4, 2 * depth_dim)
        self.readout = nn.Parameter(torch.empty(K, self.vocab_size, depth_dim))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.readout, std=0.02)

    def _decode(self, condition, previous):
        depth = previous.size(-1) + 1
        offsets = torch.arange(depth - 1, device=previous.device) * self.vocab_size
        feedback = F.pad(self.code_embed(previous + offsets), (0, 0, 1, 0))
        x = condition[:, None] + self.position[:depth] + feedback
        x = self.transformer(x)
        return torch.einsum("nkd,kvd->nkv", x, self.readout[:depth])

    def forward(self, hidden, text_embed, codes):
        condition = self.condition(torch.cat((hidden, text_embed), dim=-1)).flatten(0, 1)
        previous = codes[..., :-1].reshape(-1, K - 1)
        previous = previous.masked_fill(previous == IGNORE, AUDIO_PAD)
        return self._decode(condition, previous).view(*codes.shape, self.vocab_size)

    def generate(self, hidden, text_embed, active):
        """Sample by greedy depth order; only scheduled byte slots may sound."""
        condition = self.condition(torch.cat((hidden, text_embed), dim=-1))
        codes = torch.empty((1, 0), dtype=torch.long, device=hidden.device)
        for k, enabled in enumerate(active):
            if enabled:
                logits = self._decode(condition, codes)[:, k, :AUDIO_PAD]
                code = logits.argmax(-1, keepdim=True)
            else:
                code = codes.new_full((1, 1), AUDIO_SILENCE)
            codes = torch.cat((codes, code), dim=-1)
        return codes[0]


class NanoLiveModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.embedding = nn.Embedding(VOCAB_SIZE, c.dim)
        self.audio_adapter = AudioAdapter(c.dim)
        self.backbone = Transformer(c.dim, c.layers, c.heads, c.kv_heads, c.ff_dim)
        self.text_head = nn.Linear(c.dim, VOCAB_SIZE, bias=False)
        self.audio_head = DepthAudioHead(c.dim, c.depth_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def new_cache(self):
        return KVCache(self.config.layers)

    def forward(self, tokens=None, *, audio_embeds=None, mel=None, audio_positions=None,
                text_targets=None, audio_targets=None, cache=None):
        if tokens is None:
            x = audio_embeds
        else:
            x = self.embedding(tokens)
            if mel is not None:
                audio_embeds = self.audio_adapter(mel)
            if audio_embeds is not None:
                x = x.flatten(0, 1).index_copy(
                    0, audio_positions.flatten(), audio_embeds.flatten(0, 1).to(x.dtype)
                ).view_as(x)
        hidden = self.backbone(x, cache)
        logits_text = self.text_head(hidden)
        out = {"hidden": hidden, "logits_text": logits_text}
        if text_targets is not None and audio_targets is not None:
            text_embed = self.embedding(text_targets.masked_fill(text_targets == IGNORE, 0))
            logits_audio = self.audio_head(hidden, text_embed, audio_targets)
            text_loss = _average(F.cross_entropy(
                logits_text.flatten(0, 1), text_targets.flatten(), reduction="none"
            ), text_targets.flatten() != IGNORE)
            audio_ce = F.cross_entropy(logits_audio.flatten(0, 2), audio_targets.flatten(),
                                       reduction="none").view_as(audio_targets)
            audio_loss = _average(audio_ce, (audio_targets >= 0) & (audio_targets < AUDIO_PAD))
            silence_loss = _average(audio_ce, audio_targets == AUDIO_SILENCE)
            loss = (text_loss + self.config.audio_loss_weight * audio_loss
                    + self.config.silence_loss_weight * silence_loss)
            out.update(logits_audio=logits_audio, loss=loss, text_loss=text_loss,
                       audio_loss=audio_loss, silence_loss=silence_loss)
        return out


def _average(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)
