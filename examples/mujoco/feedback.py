"""Run a feedback controller in a host-owned MuJoCo loop and check its replay."""

import argparse
import json
from pathlib import Path

import mujoco

import sim2hand as s2h
from sim2hand.adapters.mujoco import MuJoCoAdapter
from sim2hand.mj import load_model, replay
from sim2hand.mj.feedback import POLICIES, Trial
from sim2hand.mj.models import table_xml
from sim2hand.tasks import FEEDBACK, FEEDBACK_HZ as HZ, FEEDBACK_STEPS


def run(task, out, width=640, *, policy=None):
    """Pass a function of (qpos, qvel, time) returning one value per actuator."""
    control = POLICIES[task] if policy is None else policy
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    xml = out / "model.xml"
    xml.write_bytes(table_xml(task).encode())
    model = load_model(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    host = MuJoCoAdapter(
        model, data, control_hz=HZ, replay=True, width=width, task=FEEDBACK[task]
    )
    trial = Trial(task, model, data)
    config = s2h.Config(record_hz=25, preset="minimal")
    with s2h.attach(host, output=out / "state", config=config) as log:
        for k in range(FEEDBACK_STEPS):
            data.ctrl[:] = control(data.qpos.copy(), data.qvel.copy(), k / HZ)
            log.before_step(host.q(), data.ctrl, control_id=k)
            trial.advance(host.stride)
            log.after_step(control_id=k)

    comparison = replay(out / "state", out / "replayed", model=xml, mode="action")[
        "result"
    ]
    score = trial.score()
    result = dict(
        task=task,
        version=mujoco.__version__,
        controls=log.controls,
        samples=log.samples,
        record_hz=25,
        width=width,
        max_abs_qpos_error=comparison["max_abs_qpos_error"],
        **score,
    )
    if not comparison["passed"]:
        raise RuntimeError(
            f"Replay diverged at control {comparison['first_divergent_row']}"
        )
    (out / "result.json").write_bytes(
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=FEEDBACK, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(run(args.task, args.out, args.width), indent=2))


if __name__ == "__main__":
    main()
