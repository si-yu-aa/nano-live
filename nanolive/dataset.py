"""Bilingual synthetic episodes, with a split by semantic query arguments."""

import json
import random

import torch
from torch.utils.data import Dataset

from .codec import AUDIO_DOWNSAMPLE, AudioFrontend, ToyRVQCodec
from .protocol import (
    AUDIO_PAD, AUDIO_SILENCE, BOS, IDLE, IGNORE, K, PAD, SILENT, SPOKEN,
    apply_delay_pattern, markers, segment_tokens,
)

KINDS = ("get_weather", "search_flights", "check_calendar", "calculate", "get_stock_price")
CITIES = ("Oslo", "Paris", "Rome", "Lima", "Seoul", "Tokyo", "Beijing", "Cairo")
CITIES_ZH = ("奥斯陆", "巴黎", "罗马", "利马", "首尔", "东京", "北京", "开罗")
EVENTS = ("dentist", "standup", "lunch", "review", "class", "flight", "yoga", "interview")
EVENTS_ZH = ("牙医", "晨会", "午餐", "评审", "上课", "航班", "瑜伽", "面试")
TICKERS = ("AMD", "AAPL", "MSFT", "NVDA", "TSLA", "GOOG", "AMZN", "META")
SCENARIOS = ("direct",) * 5 + ("async",) * 7 + ("chain",) * 4 + ("interrupt",) * 4


def compact_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def mock_result(name, args):
    """Pure fixture used by the generator and by the simulated network tools."""
    if name == "calculate":
        a, b = args["a"], args["b"]
        if not all(type(n) is int and abs(n) <= 1_000_000 for n in (a, b)):
            raise ValueError("calculator expects two bounded integers")
        return {"value": a * b}
    entity_key, unit = {
        "get_weather": ("city", "C"), "search_flights": ("flight", "min"),
        "check_calendar": ("event", "hour"), "get_stock_price": ("ticker", "USD"),
    }[name]
    entity, date = args[entity_key], args["date"]
    index = sum(entity.encode("utf-8")) + 13 * int(date.split("-")[-1])
    value = {
        "get_weather": 5 + index % 28, "search_flights": 60 + index % 250,
        "check_calendar": 8 + index % 12, "get_stock_price": 30 + index % 300,
    }[name]
    return {"value": value, "unit": unit}


def _query(kind, entity, slot, zh):
    date = f"12-{slot + 1:02d}"
    city = (CITIES_ZH if zh else CITIES)[entity]
    event = (EVENTS_ZH if zh else EVENTS)[entity]
    flight, ticker = f"CA{101 + entity}", TICKERS[entity]
    a, b = entity + 3, slot + 2
    query, english, chinese = {
        "get_weather": ({"city": CITIES[entity], "date": date},
                        f"Temperature in {city} on {date}?", f"{city}{date}多少度？"),
        "search_flights": ({"flight": flight, "date": date},
                           f"How long is {flight} on {date}?", f"{date}的{flight}飞多久？"),
        "check_calendar": ({"event": EVENTS[entity], "date": date},
                           f"When is {event} on {date}?", f"{date}的{event}几点？"),
        "calculate": ({"a": a, "b": b}, f"What is {a} times {b}?", f"{a}乘{b}是多少？"),
        "get_stock_price": ({"ticker": ticker, "date": date},
                            f"{ticker} closing price on {date}?", f"{ticker}在{date}的收盘价？"),
    }[kind]
    return (chinese if zh else english), query


def _answer(kind, args, result, zh):
    value = result["value"]
    if kind == "calculate":
        return f"结果是{value}。" if zh else f"The result is {value}."
    if kind == "get_weather":
        city = CITIES_ZH[CITIES.index(args["city"])] if zh else args["city"]
        return f"{city}{value}度。" if zh else f"{city} is {value} C."
    if kind == "search_flights":
        flight = args["flight"]
        return f"{flight}飞{value}分钟。" if zh else f"{flight} takes {value} minutes."
    if kind == "check_calendar":
        event = EVENTS_ZH[EVENTS.index(args["event"])] if zh else args["event"]
        return f"{event}在{value}点。" if zh else f"{event} is at {value}:00."
    ticker = args["ticker"]
    return f"{ticker}收盘{value}美元。" if zh else f"{ticker} closed at ${value}."


def _call(name, args):
    return "async_call", compact_json({"name": name, "args": args})


def scenario_tokens(name, payload):
    if name == "aborted_think":
        return [markers("think")[0], *payload]
    return segment_tokens(name, payload)


def make_scenario(index, split="train", seed=0):
    """Return segment/text pairs, with raw bytes for an aborted thought.

    Each split sees disjoint (entity, slot) pairs.
    """
    if split not in ("train", "val"):
        raise ValueError("split must be train or val")
    rng = random.Random(seed + index * 100003 + (split == "val") * 6637)
    pairs = [(e, s) for e in range(8) for s in range(24)
             if ((7 * e + 3 * s) % 5 == 0) == (split == "val")]
    scenario = SCENARIOS[index % len(SCENARIOS)]
    zh = bool((index + index // len(SCENARIOS)) % 2)
    kind = rng.choice(KINDS)
    entity, slot = rng.choice(pairs)
    if scenario == "direct":
        if slot % 3:
            a, b = entity + 3, slot + 2
            query = f"{a}加{b}是多少？" if zh else f"What is {a} plus {b}?"
            answer = f"结果是{a + b}。" if zh else f"The result is {a + b}."
        else:
            city = (CITIES_ZH if zh else CITIES)[entity]
            hour = slot + 1
            query = f"向{city}问好，现在{hour}点。" if zh else f"Say hi to {city} at {hour}:00."
            greeting = ("早上好" if hour < 12 else "你好") if zh else ("Good morning" if hour < 12 else "Hello")
            answer = f"{city}，{greeting}！" if zh else f"{greeting}, {city}!"
        return [("user_audio", query), ("speak", answer), ("idle", "")]

    query, args = _query(kind, entity, slot, zh)
    ack = "我来查一下。" if zh else "I'll check."
    think = "核对查询条件。" if zh else "Check the request details."
    review = "把结果说清楚。" if zh else "Summarize the result."
    before = [("user_audio", query)]
    if scenario == "chain":
        copies = 2 + slot % 4
        extra = f"再把结果乘{copies}。" if zh else f" Then multiply by {copies}."
        before[0] = ("user_audio", query + extra)
    if scenario == "interrupt":
        original_call = _call(kind, args)
        entity, slot = rng.choice([pair for pair in pairs if pair[0] != entity])
        encoded_think = think.encode("utf-8")
        prefix = encoded_think[:rng.randint(1, len(encoded_think))]
        before += [("ack", ack), original_call, ("aborted_think", prefix)]
        query, args = _query(kind, entity, slot, zh)
        before.append(("user_interrupt", ("改问：" if zh else "Actually, ") + query))
    result = mock_result(kind, args)
    before += [("ack", ack), _call(kind, args), ("think", think),
               ("tool_result", compact_json(result))]
    if scenario == "chain":
        args = {"a": result["value"], "b": copies}
        kind = "calculate"
        result = mock_result(kind, args)
        before += [("think", "计算倍数。" if zh else "Now multiply the result."),
                   _call(kind, args), ("think", think), ("tool_result", compact_json(result))]
    return [*before, ("think", review), ("speak", _answer(kind, args, result, zh)), ("idle", "")]


class LiveDataset(Dataset):
    def __init__(self, size, split="train", seed=0, *, cache_size=0):
        self.size, self.split, self.seed = size, split, seed
        self.frontend, self.codec = AudioFrontend(), ToyRVQCodec()
        self.cache_size = cache_size
        self._episodes = {}

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index in self._episodes:
            return self._episodes[index]
        episode = self._make_episode(index)
        # Training's collate function reads these tensors and builds fresh batches.
        if len(self._episodes) < self.cache_size:
            self._episodes[index] = episode
        return episode

    def _make_episode(self, index):
        tokens, inputs, thinking = [BOS], [True], [False]
        spoken, mel, positions = [], [], []

        def extend(ids, external=False, quiet=False):
            tokens.extend(ids)
            inputs.extend([external] * len(ids))
            thinking.extend([quiet] * len(ids))

        for name, payload in make_scenario(index, self.split, self.seed):
            if name in ("user_audio", "user_interrupt"):
                chunks = self.frontend.chunks(self.codec.synthesize(payload))
                count = chunks.size(0) * chunks.size(1) // AUDIO_DOWNSAMPLE
                begin, end = markers("user_audio")
                interrupt = name == "user_interrupt"
                opening, closing = markers("user_interrupt")
                if interrupt:
                    extend([opening], external=True)
                extend([begin], external=True)
                positions.append(torch.arange(len(tokens), len(tokens) + count))
                mel.append(chunks)
                extend([PAD] * count + [end], external=True)
                if interrupt:
                    extend([closing], external=True)
            elif name == "idle":
                extend([IDLE])
            else:
                kind = "think" if name == "aborted_think" else name
                ids = scenario_tokens(name, payload)
                if kind in SPOKEN:
                    codes = self.codec.encode(payload)
                    spoken.append((len(tokens) + 1, codes))
                extend(ids, external=kind == "tool_result", quiet=kind in SILENT)

        raw = torch.full((len(tokens), K), AUDIO_SILENCE, dtype=torch.long)
        for offset, codes in spoken:
            raw[offset:offset + len(codes)] = codes
        delayed = apply_delay_pattern(raw)[:len(tokens)]
        delayed.masked_fill_(delayed == AUDIO_PAD, AUDIO_SILENCE)
        inputs = torch.tensor(inputs)
        text_targets = torch.tensor(tokens).masked_fill(inputs, IGNORE)
        delayed.masked_fill_(inputs[:, None], IGNORE)
        return {
            "tokens": torch.tensor(tokens[:-1]), "text_targets": text_targets[1:],
            "audio_targets": delayed[1:], "think_mask": torch.tensor(thinking[1:]),
            "mel": torch.cat(mel), "audio_positions": torch.cat(positions),
        }


def collate(episodes):
    width = max(len(item["tokens"]) for item in episodes)
    batch = {}
    for key, pad in (("tokens", PAD), ("text_targets", IGNORE),
                     ("audio_targets", IGNORE), ("think_mask", False)):
        batch[key] = torch.stack([
            torch.nn.functional.pad(item[key], (0, width - len(item[key])) if item[key].ndim == 1
                                    else (0, 0, 0, width - len(item[key])), value=pad)
            for item in episodes
        ])
    batch["mel"] = torch.cat([item["mel"] for item in episodes])
    batch["audio_positions"] = torch.cat([
        item["audio_positions"] + i * width for i, item in enumerate(episodes)
    ])
    return batch
