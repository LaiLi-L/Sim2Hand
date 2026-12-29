"""Record goal-conditioned Gymnasium-Robotics tasks and check a fresh rollout.

Run from the repository root with Python 3.11+:
    python -m pip install ".[mujoco]" "gymnasium-robotics==1.4.3"
    python examples/mujoco/robotics.py --task FetchPickAndPlace-v4 --out runs/fetch
"""

import argparse
import json
from pathlib import Path

from sim2hand.suites.robotics import TASKS, GOALS, PICK, cameras, run

__all__ = ["TASKS", "GOALS", "PICK", "cameras", "run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default=PICK)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    result = run(
        args.task,
        args.out,
        seed=args.seed,
        episodes=args.episodes,
        width=args.width,
        images=not args.no_images,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
