"""UTF-8 text, live control tokens, and the four-stream audio timeline."""

import re

import torch

K = 4
AUDIO_VOCAB_SIZE = 256
AUDIO_PAD, AUDIO_SILENCE = AUDIO_VOCAB_SIZE, AUDIO_VOCAB_SIZE + 1
IGNORE = -100

SPOKEN = ("ack", "speak")
SILENT = ("think", "async_call")
INPUT = ("user_audio", "tool_result", "user_interrupt")
SPECIAL = ("<pad>", "<bos>", "<eos>") + tuple(
    f"<{slash}{name}>" for name in INPUT + SPOKEN + SILENT for slash in ("", "/")
) + ("<idle>", "<audio_tail>")
CONTROL = {token: i for i, token in enumerate(SPECIAL, 256)}
PAD, BOS, EOS = (CONTROL[token] for token in SPECIAL[:3])
IDLE, AUDIO_TAIL = CONTROL["<idle>"], CONTROL["<audio_tail>"]
VOCAB_SIZE = 256 + len(SPECIAL)
CONTROL_METRIC = tuple(CONTROL[f"<{name}>"] for name in ("ack", *SILENT, "speak", "idle"))
_PATTERN = re.compile("(" + "|".join(map(re.escape, SPECIAL)) + ")")


def markers(name):
    return CONTROL[f"<{name}>"], CONTROL[f"</{name}>"]


class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    @staticmethod
    def encode(text, *, specials=True):
        """Use specials=False for literal text and externally supplied JSON."""
        if not specials:
            return list(text.encode("utf-8"))
        return [
            token for part in _PATTERN.split(text)
            for token in ([CONTROL[part]] if part in CONTROL else part.encode("utf-8"))
        ]

    @staticmethod
    def decode(tokens):
        parts, raw = [], bytearray()
        for token in tokens:
            if 0 <= token < 256:
                raw.append(token)
            else:
                parts.extend((raw.decode("utf-8", errors="replace"), SPECIAL[token - 256]))
                raw.clear()
        return "".join(parts) + raw.decode("utf-8", errors="replace")


def apply_delay_pattern(codes):
    """Map (..., T, K) to (..., T+K-1, K), with PAD at the ragged edges."""
    length, depth = codes.shape[-2:]
    if depth != K:
        raise ValueError(f"expected {K} codebooks")
    delayed = codes.new_full((*codes.shape[:-2], length + K - 1, K), AUDIO_PAD)
    for k in range(K):
        delayed[..., k:k + length, k] = codes[..., k]
    return delayed


def undo_delay_pattern(delayed):
    length, depth = delayed.shape[-2:]
    if depth != K or length < K - 1:
        raise ValueError("invalid delayed code shape")
    return torch.stack(
        [delayed[..., k:k + length - K + 1, k] for k in range(K)], dim=-1
    )


def segment_tokens(name, payload):
    opening, closing = markers(name)
    tail = [AUDIO_TAIL] * (K - 1) if name in SPOKEN and payload else []
    return [opening, *ByteTokenizer.encode(payload, specials=False), *tail, closing]
