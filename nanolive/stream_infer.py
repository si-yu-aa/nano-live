"""Async streaming inference, mock tools, interruptible PCM, and WAV demos."""

import argparse
import asyncio
import json
from collections import deque
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "nanolive"

from .codec import CHUNK_SAMPLES, SAMPLE_RATE, AudioFrontend, ToyRVQCodec
from .dataset import KINDS, compact_json, make_scenario, mock_result, scenario_tokens
from .model import ModelConfig, NanoLiveModel
from .protocol import AUDIO_TAIL, BOS, IDLE, K, PAD, SPOKEN, ByteTokenizer, markers, segment_tokens

LABELS = {"ACK": "🔊", "ASYNC_CALL": "⚙️", "THINK": "🤫", "TOOL_RESULT": "📥",
          "INTERRUPT": "✋", "SPEAK": "🔊", "IDLE": "✅", "CANCEL": "✋"}
BYTES = tuple(range(256))
LIMITS = {"ack": 40, "speak": 128, "async_call": 160, "think": 96}
OPEN = {markers(name)[0]: name for name in LIMITS}


async def mock_tool(name, args):
    await asyncio.sleep(0.30 + 0.12 * KINDS.index(name))
    return mock_result(name, args)


async def _pcm_pieces(source):
    if isinstance(source, torch.Tensor):
        for chunk in source.split(CHUNK_SAMPLES):
            yield chunk
    else:
        async for chunk in source:
            yield chunk


class LiveSession:
    """One causal cache across turns. Give run() mono PCM or an async PCM iterator."""

    def __init__(self, model, *, codec=None, tool=mock_tool, tool_names=KINDS,
                 on_event=None, on_audio=None):
        """Use tool(name, args) to dispatch the registered tool_names asynchronously."""
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.frontend, self.codec = AudioFrontend(), codec or ToyRVQCodec()
        self.tool, self.on_event, self.on_audio = tool, on_event, on_audio
        self._tool_names = tuple(tool_names)
        self.cache = model.new_cache()
        self.interaction_status = "IDLE"
        self.history = []

    def _event(self, kind, message="", **details):
        event = {"kind": kind, "message": message, "ms": (perf_counter() - self._start) * 1000,
                 "position": self.cache.length, **details}
        self.timeline.append(event)
        if self.on_event is not None:
            self.on_event(event)

    @torch.inference_mode()
    def _prefill(self, tokens=None, mel=None):
        if mel is None:
            self.history.extend(tokens)
            x = torch.tensor([tokens], device=self.device)
            out = self.model(x, cache=self.cache)
        else:
            embeds = self.model.audio_adapter(mel[None].to(self.device))
            self.history.extend([PAD] * embeds.size(1))
            out = self.model(audio_embeds=embeds, cache=self.cache)
        self.hidden, self.logits = out["hidden"][:, -1], out["logits_text"][0, -1]

    async def _feed_audio(self, source):
        opening, closing = markers("user_audio")
        self._prefill([opening])
        state, remainder = self.frontend.initial_state(), torch.empty(0)
        async for piece in _pcm_pieces(source):
            if piece.ndim != 1:
                raise ValueError("expected mono PCM")
            remainder = torch.cat((remainder, piece.to(self.frontend.window)))
            while remainder.numel() >= CHUNK_SAMPLES:
                pcm, remainder = remainder[:CHUNK_SAMPLES], remainder[CHUNK_SAMPLES:]
                mel, state = self.frontend.step(pcm, state)
                self._prefill(mel=mel)
                await asyncio.sleep(0)
        if remainder.numel():
            pcm = F.pad(remainder, (0, CHUNK_SAMPLES - remainder.numel()))
            self._prefill(mel=self.frontend.step(pcm, state)[0])
        self._prefill([closing])

    def interrupt(self, source):
        """Queue new user PCM. The latest event supersedes any queued interrupt."""
        if self.interaction_status != "IN_PROGRESS":
            raise RuntimeError("an interrupt requires an active turn")
        self._interruption = source
        self._wake.set()

    async def _play(self):
        while True:
            pcm = await self._buffer.get()
            started = perf_counter()
            if self.ttfa_ms is None:
                self.ttfa_ms = (started - self._input_end) * 1000
            try:
                if self.on_audio is not None:
                    self.on_audio(pcm)
                await asyncio.sleep(pcm.numel() / SAMPLE_RATE)
                self._played.append(pcm)
            except asyncio.CancelledError:
                heard = min(pcm.numel(), int((perf_counter() - started) * SAMPLE_RATE))
                self._played.append(pcm[:heard])
                raise
            finally:
                if self._buffer.empty():
                    self._drained = True
                    self._wake.set()

    def _spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        wake = self._wake
        task.add_done_callback(lambda _: wake.set())
        return task

    async def _stop(self, tasks, *, restart=False):
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if restart:
            while not self._buffer.empty():
                self._buffer.get_nowait()
            self._drained = True
            self._player = self._spawn(self._play())

    async def _execute(self, payload):
        try:
            call = json.loads(payload)
            if call["name"] not in self._tool_names or not isinstance(call["args"], dict):
                raise ValueError("invalid tool or arguments")
            return await self.tool(call["name"], call["args"])
        except (KeyError, TypeError, ValueError, AttributeError, OSError, RuntimeError) as error:
            return {"error": str(error)}

    @torch.inference_mode()
    def _audio_step(self, token, step, count, rows):
        active = [0 <= step - k < count for k in range(K)]
        text = self.model.embedding(torch.tensor([token], device=self.device))
        rows.append(self.model.audio_head.generate(self.hidden, text, active).cpu())
        if len(rows) == K:
            frame = torch.stack([rows[k][k] for k in range(K)])[None]
            self._drained = False
            self._buffer.put_nowait(self.codec.decode(frame))

    def _choose(self, allowed, guide):
        if guide is not None:
            token = next(guide, None)
            if token not in allowed:
                raise ValueError(f"guided token {token!r} is out of protocol")
            return token
        if len(allowed) == 1:
            return allowed[0]
        return allowed[int(self.logits[list(allowed)].argmax())]

    async def run(self, source, *, guide=None):
        if self.interaction_status != "IDLE":
            raise RuntimeError("a turn is already running")
        guide = iter(guide) if guide is not None else None
        entries, history_length = self.cache.entries.copy(), len(self.history)
        self.interaction_status = "IN_PROGRESS"
        self._start, self.ttfa_ms, self.timeline, self._played = perf_counter(), None, [], []
        self._wake, self._buffer = asyncio.Event(), asyncio.Queue()
        self._drained, self._interruption = True, None
        self._player = self._spawn(self._play())
        pending = []
        try:
            if not self.cache.length:
                self._prefill([BOS])
            await self._feed_audio(source)
            self._input_end = perf_counter()
            await self._generate(pending, guide)
        except (Exception, asyncio.CancelledError):
            self.cache.entries = entries
            del self.history[history_length:]
            raise
        finally:
            await self._stop([*pending, self._player])
            self.pcm = torch.cat(self._played) if self._played else torch.empty(0)
            self.interaction_status = "IDLE"
        self._event("IDLE")
        return self.pcm

    async def _generate(self, pending, guide):
        block, calls, acked, final, idle = None, 0, False, False, False
        must_think = may_think = False
        while True:
            await asyncio.sleep(0)  # Let tools, playback and the interrupt producer run.
            self._wake.clear()
            if self._player.done():
                self._player.result()
            if self._interruption is not None:
                source, self._interruption = self._interruption, None
                self._event("INTERRUPT", "barge-in")
                cancelled = sum(not task.done() for task in pending)
                await self._stop([*pending, self._player], restart=True)
                pending.clear()
                self._event("CANCEL", f"{cancelled} pending tool(s); playback buffer cleared",
                            count=cancelled)
                opening, closing = markers("user_interrupt")
                self._prefill([opening])
                await self._feed_audio(source)
                self._prefill([closing])
                block, calls, acked, final, idle = None, 0, False, False, False
                must_think = may_think = False
                continue

            if idle:
                if self._drained:
                    return
                await self._wake.wait()
                continue

            if block is None:
                if must_think:
                    allowed = (markers("think")[0],)
                else:
                    for task in [task for task in pending if task.done()]:
                        pending.remove(task)
                        result = compact_json(task.result())
                        self._prefill(segment_tokens("tool_result", result))
                        self._event("TOOL_RESULT", result)
                        may_think = True
                    if pending:
                        await self._wake.wait()
                        continue
                    names = ["speak"]
                    if not acked:
                        names.append("ack")
                    if calls < 4:
                        names.append("async_call")
                    if may_think:
                        names.append("think")
                    allowed = (IDLE,) if final else tuple(markers(name)[0] for name in names)
                token = self._choose(allowed, guide)
                if token == IDLE:
                    idle = True
                else:
                    block, payload, tail, rows = OPEN[token], bytearray(), 0, deque(maxlen=K)
                    if block == "think":
                        must_think = may_think = False
                self._prefill([token])
                continue

            closing = markers(block)[1]
            end = AUDIO_TAIL if block in SPOKEN else closing
            if tail:
                allowed = (closing if tail == K - 1 else AUDIO_TAIL,)
            else:
                allowed = (end,) if len(payload) >= LIMITS[block] else BYTES + ((end,) if payload else ())
            token = self._choose(allowed, guide)
            if token == closing:
                message = payload.decode("utf-8", errors="replace")
                if block == "async_call":
                    calls += 1
                    must_think = True
                    pending.append(self._spawn(self._execute(message)))
                    self._event("ASYNC_CALL", message, behavior="NON_BLOCKING")
                if block in SPOKEN:
                    self._event(block.upper(), message)
                    acked |= block == "ack"
                    final |= block == "speak"
                block = None
            else:
                if token == AUDIO_TAIL:
                    tail += 1
                else:
                    payload.append(token)
                if block == "think" and len(payload) == 1:
                    self._event("THINK", "generating while tool runs" if pending else "reviewing context",
                                while_pending=any(not task.done() for task in pending))
                if block in SPOKEN:
                    self._audio_step(token, len(payload) + tail - 1, len(payload), rows)
            self._prefill([token])

    def save_wav(self, path):
        self.codec.save_wav(path, self.pcm)


def demo_guide(segments):
    tokens = []
    for name, payload in segments:
        if name == "idle":
            tokens.append(IDLE)
        elif name == "aborted_think" and isinstance(payload, str):
            # A text-only guide uses the original one-byte interruption.
            tokens.extend(segment_tokens("think", payload)[:2])
        elif name == "aborted_think" or name in LIMITS:
            tokens.extend(scenario_tokens(name, payload))
    return tokens


async def demo(model, output, seed, free=False):
    output.mkdir(parents=True, exist_ok=True)
    codec = ToyRVQCodec()
    print("Checkpoint-driven text" if free else "Guided protocol demo (fixture text, checkpoint audio)")
    for label, index in (("direct", 0), ("async", 7), ("interrupt", 17)):
        segments = make_scenario(index, "val", seed)
        think_start = asyncio.get_running_loop().create_future()

        def event(entry):
            kind = entry["kind"]
            print(f"  {entry['ms']:8.1f} ms [{LABELS[kind]} {kind}] {entry['message']}")
            if kind == "THINK" and not think_start.done():
                think_start.set_result(entry["position"])

        session = LiveSession(model, codec=codec, on_event=event)

        async def barge():
            start = await think_start
            fixture = dict(segments)
            # The THINK event's position is immediately before the first byte.
            byte_count = 1 if free else len(fixture["aborted_think"])
            while session.cache.length < start + byte_count:
                await asyncio.sleep(0)
            session.interrupt(codec.synthesize(fixture["user_interrupt"]))

        print(f"\n{label.upper()} | {segments[0][1]}")
        task = asyncio.create_task(barge()) if label == "interrupt" else None
        try:
            await session.run(codec.synthesize(segments[0][1]), guide=None if free else demo_guide(segments))
        finally:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        path = output / f"{label}.wav"
        session.save_wav(path)
        ttfa = f"{session.ttfa_ms:.1f} ms" if session.ttfa_ms is not None else "n/a"
        print(f"  TTFA {ttfa} | {session.interaction_status} | {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.add_argument("--free", action="store_true", help="use checkpoint text predictions")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NanoLiveModel(ModelConfig(**checkpoint["config"])).to(args.device)
    model.load_state_dict(checkpoint["model"])
    asyncio.run(demo(model, args.output_dir, checkpoint["seed"], args.free))


if __name__ == "__main__":
    main()
