"""Train from scratch with CUDA BF16 and save the best held-out checkpoint."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "nanolive"

from .dataset import LiveDataset, collate
from .model import ModelConfig, NanoLiveModel
from .protocol import AUDIO_PAD, AUDIO_SILENCE, CONTROL_METRIC, IGNORE

DEFAULT_NUM_TRAIN = 2400
DEFAULT_NUM_VAL = 240


def _forward(model, batch, device):
    batch = {key: value.to(device) for key, value in batch.items()}
    think = batch.pop("think_mask")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(**batch)
    return out, batch, think


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros((6, 2), dtype=torch.float64, device=device)
    controls = torch.tensor(CONTROL_METRIC, device=device)
    for batch in loader:
        out, batch, think = _forward(model, batch, device)
        text, audio = batch["text_targets"], batch["audio_targets"]
        active = (audio >= 0) & (audio < AUDIO_PAD)
        count = torch.stack(((text != IGNORE).sum(), active.sum(), (audio == AUDIO_SILENCE).sum()))
        losses = torch.stack((out["text_loss"], out["audio_loss"], out["silence_loss"]))
        totals[:3, 0] += losses * count
        totals[:3, 1] += count
        pt, pa = out["logits_text"].argmax(-1), out["logits_audio"].argmax(-1)
        control = torch.isin(text, controls)
        quiet = think[..., None].expand_as(audio) & (audio != IGNORE)
        totals[3:, 0] += torch.stack(((control & (pt == text)).sum(),
                                      (quiet & (pa == AUDIO_SILENCE)).sum(),
                                      (active & (pa < AUDIO_PAD)).sum()))
        totals[3:, 1] += torch.stack((control.sum(), quiet.sum(), active.sum()))
    text, audio, silence, control, quiet, active = (totals[:, 0] / totals[:, 1].clamp_min(1)).tolist()
    return {
        "val_loss": text + model.config.audio_loss_weight * audio + model.config.silence_loss_weight * silence,
        "val_text_loss": text, "val_audio_loss": audio, "val_silence_loss": silence,
        "control_token_acc": control, "think_silence_acc": quiet, "speak_active_acc": active,
    }


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    config = ModelConfig.preset(args.preset)
    model = NanoLiveModel(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    train_data = LiveDataset(args.num_train, seed=args.seed, cache_size=DEFAULT_NUM_TRAIN)
    val_data = LiveDataset(args.num_val, "val", args.seed, cache_size=DEFAULT_NUM_VAL)
    training = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                          generator=torch.Generator().manual_seed(args.seed))
    validation = DataLoader(val_data, batch_size=args.batch_size, collate_fn=collate)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.preset} | {sum(p.numel() for p in model.parameters()):,} parameters | {device}",
          flush=True)
    history, best, loader = [], float("inf"), iter(training)
    warmup = max(1, min(100, args.steps // 10))
    log_every = min(10, args.steps)
    validate_every = min(100, args.steps)
    started, tokens = time.perf_counter(), 0
    model.train()
    for step in range(1, args.steps + 1):
        batch = next(loader, None)
        if batch is None:
            loader = iter(training)
            batch = next(loader)
        ratio = (step - warmup) / max(1, args.steps - warmup)
        multiplier = step / warmup if step <= warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * ratio))
        opt.param_groups[0]["lr"] = args.lr * multiplier
        opt.zero_grad(set_to_none=True)
        out, _, _ = _forward(model, batch, device)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        tokens += batch["tokens"].numel()
        evaluate = step % validate_every == 0 or step == args.steps
        if step % log_every and step != 1 and not evaluate:
            continue
        loss = float(out["loss"].detach())
        record = {"step": step, "train_loss": loss, "tok_per_sec": tokens / (time.perf_counter() - started),
                  "peak_cuda_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.}
        if evaluate:
            record.update(validate(model, validation, device))
            model.train()
            if record["val_loss"] < best:
                best = record["val_loss"]
                torch.save({"config": asdict(config), "model": model.state_dict(), "step": step,
                            "seed": args.seed, "val_loss": best}, args.save_dir / "best.pt")
        history.append(record)
        (args.save_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")
        print(" ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
                       for key, value in record.items()), flush=True)
        started, tokens = time.perf_counter(), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("tiny", "small", "medium"), default="small")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-train", type=int, default=DEFAULT_NUM_TRAIN)
    parser.add_argument("--num-val", type=int, default=DEFAULT_NUM_VAL)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.num_train, args.num_val, args.lr) <= 0:
        parser.error("steps, batch size, split sizes, and learning rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
