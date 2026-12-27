"""A host with one slider, one tracked payload and a 2:1 simulation/control ratio."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sim2hand import Config, Stamp, attach
from sim2hand.inspect import inspect


class Slider:
    def __init__(self):
        self.step_id = 0
        self.x = 0.025

    def describe(self):
        return dict(
            backend="custom",
            profile="slider_v1",
            synthetic=True,
            task="Move the payload",
            joints=["slide"],
            action_names=["target"],
            units=["m"],
            objects=["load"],
            controller="position servo, absolute target m",
            frame="world xyz (m) + wxyz",
            clock=dict(hz=60, source="servo", quality="step counter"),
            capabilities=dict(read=True, restore=False, render=False),
        )

    def stamp(self):
        return Stamp(self.step_id // 2, self.step_id / 120, self.step_id)

    def snapshot(self):
        return dict(
            q=np.array([self.x]),
            objects=np.array([[self.x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
        )

    def host_tick(self, target):
        self.x += 0.2 * (target - self.x)
        self.step_id += 1


def run(out):
    host = Slider()
    with attach(host, config=Config(record_hz=20), output=out) as rec:
        for k in range(180):
            target = 0.1 * np.sin(k / 30)
            rec.before_step(host.snapshot(), [target], control_id=k)
            for _ in range(2):
                host.host_tick(target)
            rec.after_step(control_id=k)
    info = inspect(out)
    assert info["controls"] == 180 and info["frames"] == 60 and host.step_id == 360
    print("Complete", out)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
