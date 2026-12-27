"""Generate normalized keyboard intents. They can be fed into different host controllers."""

from argparse import ArgumentParser
from pathlib import Path

from sim2hand.devices import Keyboard, PandaOSC, record, replay


def keys():
    kb = Keyboard("cobot")
    changes = {
        0: "space",
        1: "w",
        9: "-w",
        14: "d",
        30: "-d",
        36: "e",
        49: "-e",
        53: "h",
        65: "q",
        84: "-q",
        89: "g",
        96: "tab",
        104: "a",
        111: "-a",
        118: "-space",
        119: "space",
    }
    for k in range(120):
        if k in changes:
            key = changes[k]
            kb.key(key.lstrip("-"), not key.startswith("-"))
        yield kb.sample(now=round(k * 1e9 / 60), forward=(0, 1, -0.4), up=(0, 0.4, 1))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    record(path, keys())
    osc = PandaOSC()
    events = []
    for intent in replay(path):
        # Only inspect the mapping. No simulator or device is connected here.
        command = osc(intent)
        if intent.edges:
            events.append([intent.seq, intent.edges, command.tolist()])
    print(path, events)
