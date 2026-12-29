"""Capture Gymnasium observations, rewards and replayable MuJoCo state together."""

import argparse
import json
from pathlib import Path

from sim2hand.suites.gym_tasks import TASKS, cameras, policy, rollout, run

__all__ = ["TASKS", "cameras", "policy", "rollout", "run"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="Reacher-v5")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()
    result = run(
        args.task, args.out, seed=args.seed, width=args.width, images=not args.no_images
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
