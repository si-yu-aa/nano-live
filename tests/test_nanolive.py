import asyncio
import json
import re
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import torch

from nanolive.codec import CHUNK_SAMPLES, SAMPLE_RATE, AudioFrontend, ToyRVQCodec
from nanolive.dataset import SCENARIOS, LiveDataset, collate, compact_json, make_scenario
from nanolive.model import ModelConfig, NanoLiveModel
from nanolive.protocol import (
    AUDIO_PAD, AUDIO_SILENCE, AUDIO_TAIL, CONTROL, IDLE, IGNORE, INPUT, K, PAD, SPECIAL,
    SPOKEN, ByteTokenizer, apply_delay_pattern, markers, segment_tokens, undo_delay_pattern,
)
from nanolive.stream_infer import LiveSession, demo_guide


def setUpModule():
    torch.set_num_threads(2)


def small_model(device="cpu"):
    torch.manual_seed(19)
    return NanoLiveModel(ModelConfig(64, 3, 4, 2, 128, 48)).to(device)


class ProtocolAndDataTests(unittest.TestCase):
    def test_utf8_json_and_control_roundtrip(self):
        text = "Hello, 北京 🌦️ " + compact_json({"城市": "东京", "日期": "12-09"}) + "".join(SPECIAL)
        encoded = ByteTokenizer.encode(text)
        self.assertEqual(ByteTokenizer.decode(encoded), text)
        self.assertEqual(encoded[-len(SPECIAL):], [CONTROL[word] for word in SPECIAL])
        literal = ByteTokenizer.encode('{"city":"<idle>"}', specials=False)
        self.assertTrue(all(byte < 256 for byte in literal))
        self.assertEqual(ByteTokenizer.decode(literal), '{"city":"<idle>"}')

    def test_delay_roundtrip_and_offsets(self):
        codes = torch.arange(28).reshape(7, K)
        delayed = apply_delay_pattern(codes)
        self.assertEqual(delayed.shape, (7 + K - 1, K))
        for k in range(K):
            self.assertTrue(torch.equal(delayed[k:k + len(codes), k], codes[:, k]))
            self.assertTrue((delayed[:k, k] == AUDIO_PAD).all())
            self.assertTrue((delayed[k + len(codes):, k] == AUDIO_PAD).all())
        batched = torch.stack([codes, codes + 30])
        self.assertTrue(torch.equal(batched, undo_delay_pattern(apply_delay_pattern(batched))))

    def test_dataset_silence_mask_and_speech_alignment(self):
        data = LiveDataset(20)
        for i in range(20):
            sample = data[i]
            text, audio = sample["text_targets"], sample["audio_targets"]
            sequence = [*sample["tokens"][1:].tolist(), IDLE]
            block, interrupt, end = None, False, None
            for j, token in enumerate(sequence):
                if token == markers("user_interrupt")[0]:
                    interrupt, block = True, None
                for name in (*INPUT, *SPOKEN):
                    if token == markers(name)[0]:
                        block, end = name, None
                external = interrupt or block in INPUT
                self.assertEqual(text[j].item(), IGNORE if external else token)
                if external:
                    self.assertTrue((audio[j] == IGNORE).all())
                elif block in SPOKEN and (token < 256 or token == AUDIO_TAIL):
                    if end is None:
                        end = j
                else:
                    self.assertTrue((audio[j] == AUDIO_SILENCE).all())
                if block is not None and token == markers(block)[1]:
                    if block in SPOKEN:
                        payload = [value for value in sequence[end:j] if value < 256]
                        self.assertTrue(torch.equal(
                            undo_delay_pattern(audio[end:j]), data.codec.codes_for_bytes(payload)
                        ))
                    block = None
                if token == markers("user_interrupt")[1]:
                    interrupt = False
            self.assertGreater(float(sample["mel"].std()), 0.)
            self.assertTrue((sample["tokens"][sample["audio_positions"]] == PAD).all())

    def test_holdout_pairs_disjoint_with_entity_reuse(self):
        def signatures(split, size):
            queries, calls = set(), set()
            for i in range(size):
                episode = make_scenario(i, split)
                queries.update(payload for kind, payload in episode if kind in ("user_audio", "user_interrupt"))
                tool_calls = [json.loads(payload) for kind, payload in episode if kind == "async_call"]
                if SCENARIOS[i % len(SCENARIOS)] == "chain":
                    tool_calls.pop()  # The arithmetic here is derived from the first result.
                calls.update((item["name"], compact_json(item["args"])) for item in tool_calls)
            return queries, calls

        train_queries, train_calls = signatures("train", 2400)
        val_queries, val_calls = signatures("val", 240)
        self.assertTrue(train_queries.isdisjoint(val_queries))
        self.assertTrue(train_calls.isdisjoint(val_calls))
        self.assertEqual({name for name, _ in train_calls}, {name for name, _ in val_calls})
        for name, key in (("get_weather", "city"), ("calculate", "a")):
            tr = {json.loads(args)[key] for kind, args in train_calls if kind == name}
            va = {json.loads(args)[key] for kind, args in val_calls if kind == name}
            self.assertEqual(tr, va)

    def test_direct_and_tool_prompts_are_disjoint(self):
        direct, tool = set(), set()
        for split, size in (("train", 2400), ("val", 240)):
            for index in range(size):
                episode = make_scenario(index, split)
                if SCENARIOS[index % len(SCENARIOS)] == "direct":
                    query = episode[0][1]
                    self.assertEqual([name for name, _ in episode], ["user_audio", "speak", "idle"])
                    self.assertNotRegex(query, r"\btimes\b|乘")
                    direct.add(query)
                    continue
                for position, (name, query) in enumerate(episode):
                    if name not in ("user_audio", "user_interrupt"):
                        continue
                    tool.add(query.removeprefix("Actually, ").removeprefix("改问："))
                    ack, call = episode[position + 1:position + 3]
                    self.assertEqual((ack[0], call[0]), ("ack", "async_call"))
                    if re.search(r"\d+(?: times |乘)\d+", query):
                        self.assertEqual(json.loads(call[1])["name"], "calculate")
        self.assertTrue(direct and tool)
        self.assertEqual(direct & tool, set())

    def test_aborted_think_has_varied_raw_byte_prefixes(self):
        data = LiveDataset(1600)
        lengths = {}
        think_open, think_close = markers("think")
        interrupt_open = markers("user_interrupt")[0]
        for index in range(len(data)):
            if SCENARIOS[index % len(SCENARIOS)] != "interrupt":
                continue
            episode = make_scenario(index)
            prefix = dict(episode)["aborted_think"]
            full = next(payload for name, payload in episode if name == "think")
            encoded = full.encode("utf-8")
            self.assertEqual(prefix, encoded[:len(prefix)])
            self.assertGreaterEqual(len(prefix), 1)
            self.assertLessEqual(len(prefix), len(encoded))
            self.assertEqual(make_scenario(index), episode)
            lengths.setdefault(full, set()).add(len(prefix))

            sample = data[index]
            tokens = sample["tokens"].tolist()
            start, end = tokens.index(think_open), tokens.index(interrupt_open)
            self.assertEqual(tokens[start + 1:end], list(prefix))
            self.assertNotIn(think_close, tokens[start:end])
            self.assertTrue(sample["think_mask"][start - 1:end - 1].all())
            self.assertEqual(sample["text_targets"][end - 1].item(), IGNORE)
        self.assertEqual({full.isascii() for full in lengths}, {True, False})
        for full, observed in lengths.items():
            with self.subTest(think=full):
                self.assertEqual(observed, set(range(1, len(full.encode("utf-8")) + 1)))

    def test_episode_cache_reuses_audio_without_changing_batches(self):
        data = LiveDataset(20, cache_size=1)
        uncached = LiveDataset(20)
        first = data[17]
        with patch.object(data.frontend, "chunks", wraps=data.frontend.chunks) as chunks:
            second = data[17]
            chunks.assert_not_called()
            direct = data[0]
            data[0]
            self.assertEqual(chunks.call_count, 2)
        torch.testing.assert_close(collate([first, second, direct]),
                                   collate([uncached[17], uncached[17], uncached[0]]),
                                   atol=0, rtol=0)


class AudioAndModelTests(unittest.TestCase):
    def test_codec_wav_and_streaming_mel(self):
        codec, frontend = ToyRVQCodec(), AudioFrontend()
        text = "Hello 北京!"
        codes = codec.encode(text)
        pcm = codec.synthesize(text)
        torch.testing.assert_close(codec.decode(codes), pcm)
        torch.testing.assert_close(codec.encode(pcm), codes)
        self.assertEqual(codec.decode(torch.full((2, K), AUDIO_SILENCE)).count_nonzero().item(), 0)
        x = torch.nn.functional.pad(pcm, (0, -len(pcm) % CHUNK_SAMPLES))
        offline = frontend(x)
        state, chunks = frontend.initial_state(), []
        for piece in x.split(CHUNK_SAMPLES):
            mel, state = frontend.step(piece, state)
            chunks.append(mel)
        self.assertEqual(chunks[0].shape, (16, 64))
        torch.testing.assert_close(offline, torch.cat(chunks), atol=1e-5, rtol=1e-5)
        adapter = small_model().audio_adapter
        torch.testing.assert_close(adapter(offline[None]), adapter(torch.stack(chunks)).flatten(0, 1)[None])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.wav"
            codec.save_wav(path, pcm)
            with wave.open(str(path), "rb") as out:
                self.assertEqual((out.getframerate(), out.getnchannels(), out.getsampwidth()), (SAMPLE_RATE, 1, 2))
                self.assertEqual(out.getnframes(), len(pcm))

    @torch.no_grad()
    def test_fp32_cache_equivalence_with_audio_and_tool_chunk(self):
        torch.manual_seed(29)
        codec, frontend = ToyRVQCodec(), AudioFrontend()
        mel = frontend.chunks(codec.synthesize("Oslo?"))
        prefix = [CONTROL["<bos>"], markers("user_audio")[0]]
        mixed = segment_tokens("async_call", '{"a":2}')
        external = segment_tokens("tool_result", '{"value":6}')
        audio_count = mel.size(0) * mel.size(1) // 4
        ids = [*prefix, *([PAD] * audio_count), markers("user_audio")[1],
               *mixed, *external, *segment_tokens("speak", "Six."), IDLE]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                model = small_model(device).eval()
                ids_t = torch.tensor([ids], device=device)
                features = mel.to(device)
                positions = torch.arange(len(prefix), len(prefix) + audio_count, device=device)
                text = ids_t.roll(-1, 1)
                codes = torch.randint(0, AUDIO_PAD, (1, len(ids), K), device=device)
                full = model(ids_t, mel=features, audio_positions=positions,
                             text_targets=text, audio_targets=codes)
                cache, offset, pieces = model.new_cache(), 0, []

                def prefill(count, embed=None):
                    nonlocal offset
                    end = offset + count
                    tokens = ids_t[:, offset:end] if embed is None else None
                    pieces.append(model(tokens, audio_embeds=embed, text_targets=text[:, offset:end],
                                        audio_targets=codes[:, offset:end], cache=cache))
                    offset = end

                prefill(len(prefix))
                for chunk in features:
                    audio = model.audio_adapter(chunk[None])
                    prefill(audio.size(1), audio)
                prefill(len(mixed) + 1)
                prefill(len(external))
                while offset < len(ids):
                    prefill(1)
                for key in ("hidden", "logits_text", "logits_audio"):
                    joined = torch.cat([piece[key] for piece in pieces], dim=1)
                    torch.testing.assert_close(full[key], joined, atol=1e-4, rtol=0.)
                self.assertEqual(cache.length, len(ids))
                self.assertEqual(cache.entries[0][0].size(1), model.config.kv_heads)

    def test_gradient_flow_and_causal_depth(self):
        data = LiveDataset(20)
        batch = collate([data[i] for i in (0, 5, 12, 17)])
        batch.pop("think_mask")
        model = small_model()
        out = model(**batch)
        self.assertEqual(out["logits_audio"].shape, (*batch["audio_targets"].shape, AUDIO_SILENCE + 1))
        out["loss"].backward()
        for module in (model.audio_adapter, model.backbone, model.text_head, model.audio_head):
            gradient = sum(parameter.grad.abs().sum().item() for parameter in module.parameters())
            self.assertGreater(gradient, 0)
        head = model.audio_head
        hidden = torch.randn(1, 3, model.config.dim)
        text = torch.randn_like(hidden)
        codes = torch.zeros((1, 3, K), dtype=torch.long)
        before = head(hidden, text, codes)
        codes[..., 2] = 82
        after = head(hidden, text, codes)
        torch.testing.assert_close(before[..., :3, :], after[..., :3, :])
        self.assertGreater(float((before[..., 3, :] - after[..., 3, :]).abs().max().detach()), 1e-4)

    def test_tiny_overfits_a_small_batch(self):
        torch.manual_seed(31)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = NanoLiveModel(ModelConfig.preset("tiny")).to(device)
        data = LiveDataset(20)
        batch = {k: v.to(device) for k, v in collate([data[0], data[1]]).items() if k != "think_mask"}
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        first = model(**batch)["loss"].item()
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            loss = model(**batch)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        self.assertLess(model(**batch)["loss"].item(), first * 0.25)


class LiveSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model, self.codec = small_model(), ToyRVQCodec()
        self.call = lambda a: ("async_call", compact_json({"name": "calculate", "args": {"a": a, "b": 3}}))

    async def test_direct_stream_and_reuse_cache(self):
        pcm = self.codec.synthesize("你好?")
        events = []
        session = LiveSession(self.model, codec=self.codec,
                              on_event=lambda event: events.append((event["kind"], session.interaction_status)))

        async def mic():
            for chunk in pcm.split(177):
                await asyncio.sleep(0)
                yield chunk

        self.assertEqual(session.interaction_status, "IDLE")
        guide = demo_guide([("speak", "Hi!"), ("idle", "")])
        out = await asyncio.wait_for(session.run(mic(), guide=guide), 5.)
        self.assertEqual(len(out), 3 * self.codec.frame_samples)
        self.assertGreater(float(out.abs().max()), 0.)
        self.assertGreater(session.ttfa_ms, 0.)
        self.assertEqual(events, [("SPEAK", "IN_PROGRESS"), ("IDLE", "IDLE")])
        previous = session.cache.length
        await asyncio.wait_for(session.run(pcm, guide=guide), 5.)
        self.assertGreater(session.cache.length, previous)
        self.assertEqual(session.history.count(CONTROL["<bos>"]), 1)

    async def test_tool_thinking_overlaps_network_and_chains(self):
        release, started = asyncio.Event(), asyncio.Event()

        async def tool(name, args):
            started.set()
            await release.wait()
            release.clear()
            return {"value": args["a"] * args["b"]}

        def observe(entry):
            if entry["kind"] == "THINK" and entry["while_pending"]:
                self.assertTrue(started.is_set())
                release.set()

        session = LiveSession(self.model, codec=self.codec, tool=tool, on_event=observe)
        guide = demo_guide([("ack", "Checking"), self.call(2), ("think", "one"),
                            self.call(6), ("think", "two"), ("speak", "18"), ("idle", "")])
        await asyncio.wait_for(session.run(self.codec.synthesize("Two calls"), guide=guide), 5.)
        kinds = [entry["kind"] for entry in session.timeline]
        self.assertEqual(kinds, ["ACK", "ASYNC_CALL", "THINK", "TOOL_RESULT",
                                 "ASYNC_CALL", "THINK", "TOOL_RESULT", "SPEAK", "IDLE"])
        self.assertTrue(all(e["while_pending"] for e in session.timeline if e["kind"] == "THINK"))
        self.assertEqual(session.history.count(markers("tool_result")[0]), 2)

    async def test_barge_in_cancels_tool_and_injects_new_audio(self):
        for free, byte_count in ((False, 2), (True, 1)):
            with self.subTest(free=free):
                await self._check_barge_in(free, "核对".encode("utf-8")[:byte_count])

    async def _check_barge_in(self, free, prefix):
        cancelled = asyncio.Event()
        think_start = asyncio.get_running_loop().create_future()

        async def tool(name, args):
            if args["a"] == 2:
                try:
                    await asyncio.sleep(10)
                finally:
                    cancelled.set()
            await asyncio.sleep(0.01)
            return {"value": args["a"] * args["b"]}

        def observe(entry):
            if entry["kind"] == "THINK" and not think_start.done():
                think_start.set_result(entry["position"])

        session = LiveSession(self.model, codec=self.codec, tool=tool, on_event=observe)

        async def interrupt():
            start = await think_start
            while session.cache.length < start + len(prefix):
                await asyncio.sleep(0)
            session.interrupt(self.codec.synthesize("改算五乘三"))

        tokens = demo_guide([("ack", "OK"), self.call(2), ("aborted_think", prefix),
                             ("ack", "OK"), self.call(5), ("think", "new"),
                             ("speak", "15"), ("idle", "")])
        pcm = self.codec.synthesize("Two times three")
        task = asyncio.create_task(interrupt())
        try:
            if free:
                predictions, choose = iter(tokens), session._choose

                def choose_from_logits(allowed, guide):
                    self.assertIsNone(guide)
                    expected = next(predictions)
                    self.assertIn(expected, allowed)
                    session.logits = torch.full_like(session.logits, -1.)
                    session.logits[expected] = 1.
                    return choose(allowed, guide)

                with patch.object(session, "_choose", side_effect=choose_from_logits):
                    await asyncio.wait_for(session.run(pcm), 5.)
                self.assertIsNone(next(predictions, None))
            else:
                await asyncio.wait_for(session.run(pcm, guide=tokens), 5.)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(cancelled.is_set())
        self.assertEqual([e["message"] for e in session.timeline if e["kind"] == "TOOL_RESULT"],
                         ['{"value":15}'])
        think = session.history.index(markers("think")[0])
        start = session.history.index(markers("user_interrupt")[0])
        end = session.history.index(markers("user_interrupt")[1])
        self.assertEqual(session.history[think + 1:start], list(prefix))
        self.assertEqual(session.history[start + 1], markers("user_audio")[0])
        self.assertEqual(session.history[end - 1], markers("user_audio")[1])
        self.assertGreater(session.history[start:end].count(PAD), 0)

    async def test_barge_in_while_playing_discards_pending_speech(self):
        interrupted = False

        def play(_):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                session.interrupt(self.codec.synthesize("stop"))

        session = LiveSession(self.model, codec=self.codec, on_audio=play)
        # The fourth byte completes the first delayed frame and triggers playback.
        guide = segment_tokens("speak", "ABCD")[:5] + demo_guide([("speak", "Yes"), ("idle", "")])
        out = await asyncio.wait_for(session.run(self.codec.synthesize("speak"), guide=guide), 5.)
        self.assertLessEqual(len(out), 4 * self.codec.frame_samples)
        self.assertGreaterEqual(len(out), 3 * self.codec.frame_samples)
        self.assertEqual([e["message"] for e in session.timeline if e["kind"] == "SPEAK"], ["Yes"])

    async def test_playback_failure_restores_prior_cache(self):
        session = LiveSession(self.model, codec=self.codec)
        pcm = self.codec.synthesize("hello")
        guide = demo_guide([("speak", "Hi"), ("idle", "")])
        await asyncio.wait_for(session.run(pcm, guide=guide), 5.)
        previous = session.history.copy()

        def fail(_):
            raise RuntimeError("PCM consumer failed")

        session.on_audio = fail
        with self.assertRaisesRegex(RuntimeError, "PCM consumer failed"):
            await asyncio.wait_for(session.run(pcm, guide=guide), 5.)
        self.assertEqual(session.interaction_status, "IDLE")
        self.assertEqual(session.history, previous)
        self.assertEqual(session.cache.length, len(previous))


if __name__ == "__main__":
    unittest.main()
