"""Print next-token and delayed audio targets from a validation episode."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanolive.dataset import LiveDataset
from nanolive.protocol import (
    AUDIO_PAD, AUDIO_SILENCE, IDLE, IGNORE, INPUT, SILENT, SPOKEN, ByteTokenizer, markers,
)


def label(token):
    if token == IGNORE:
        return "MASK"
    if token >= 256:
        return ByteTokenizer.decode([token])
    return repr(chr(token)) if 32 <= token < 127 else f"0x{token:02X}"


def audio_label(code):
    return {IGNORE: "MASK", AUDIO_SILENCE: "SIL", AUDIO_PAD: "PAD"}.get(code, str(code))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("async", "interrupt"), default="async")
    args = parser.parse_args()
    index = {"async": 7, "interrupt": 17}[args.scenario]
    sample = LiveDataset(index + 1, split="val")[index]
    inputs = sample["tokens"].tolist()
    mel_slots = set(sample["audio_positions"].tolist())
    opens = {markers(name)[0]: name for name in (*INPUT, *SPOKEN, *SILENT)}
    closes = {markers(name)[1]: name for name in opens.values()}
    blocks = []

    print(f"val episode {index} ({args.scenario}) | state follows the next token")
    print("SIL = supervised silence; MASK = ignored; numbers = active code IDs")
    print(f"{'pos':>4}  {'input':<17} {'text target':<17} {'k0':>4} {'k1':>4} {'k2':>4} {'k3':>4}  state")
    rows = zip(inputs, inputs[1:] + [IDLE], sample["text_targets"].tolist(),
               sample["audio_targets"].tolist(), strict=True)
    for pos, (token, next_token, target, codes) in enumerate(rows):
        if next_token in opens:
            name = opens[next_token]
            if name == "user_interrupt":
                blocks.clear()  # Barge-in ends the abandoned thought without a close token.
            blocks.append(name)
        state = "/".join(blocks) if blocks else "idle"
        source = "<mel>" if pos in mel_slots else label(token)
        audio = " ".join(f"{audio_label(code):>4}" for code in codes)
        print(f"{pos:>4}  {source:<17} {label(target):<17} {audio}  {state}")
        if next_token in closes:
            blocks.pop()


if __name__ == "__main__":
    main()
