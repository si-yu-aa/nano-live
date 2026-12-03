"""Run a guided custom tool session and interrupt its first background thought."""

import asyncio
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanolive.codec import ToyRVQCodec
from nanolive.dataset import compact_json
from nanolive.model import ModelConfig, NanoLiveModel
from nanolive.stream_infer import LiveSession, demo_guide


def lookup_call(shelf):
    return "async_call", compact_json({"name": "lookup_shelf", "args": {"shelf": shelf}})


async def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    codec = ToyRVQCodec()
    model = NanoLiveModel(ModelConfig(dim=64, layers=2, heads=4, kv_heads=2,
                                      ff_dim=128, depth_dim=32))
    revised = codec.synthesize("Actually, check shelf B.")
    release = asyncio.Event()
    interrupted = False

    async def lookup_shelf(name, args):
        shelf = args["shelf"]
        print(f"  TOOL START {name}({shelf})")
        try:
            await release.wait()
        except asyncio.CancelledError:
            print(f"  TOOL CANCELLED {name}({shelf})")
            raise
        return {"shelf": shelf, "books": 3}

    def observe(event):
        nonlocal interrupted
        kind = event["kind"]
        if kind == "IDLE":
            print(f"{session.interaction_status} after playback")
            return
        behavior = f" {event['behavior']}" if "behavior" in event else ""
        print(f"{session.interaction_status:11} {kind}{behavior} {event['message']}".rstrip())
        if kind == "THINK" and event["while_pending"]:
            if interrupted:
                release.set()
            else:
                interrupted = True
                session.interrupt(revised)

    session = LiveSession(model, codec=codec, tool=lookup_shelf,
                          tool_names=("lookup_shelf",), on_event=observe)
    guide = demo_guide([
        ("ack", "One moment."), lookup_call("A"), ("aborted_think", b"C"),
        ("ack", "Checking B."), lookup_call("B"), ("think", "Check the shelf."),
        ("speak", "Shelf B has three books."), ("idle", ""),
    ])
    print(f"{session.interaction_status} before input")
    await asyncio.wait_for(session.run(codec.synthesize("Check shelf A."), guide=guide), timeout=10)


if __name__ == "__main__":
    asyncio.run(main())
