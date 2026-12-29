"""Make a dual-Panda stacking trajectory or check a recorded stack."""

import argparse
import json
from pathlib import Path

from sim2hand.hosts.tower import check
from sim2hand.controls import isaac_table, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="New controls CSV")
    group.add_argument("--check", type=Path, help="Recorded episode directory")
    args = parser.parse_args()
    if args.check:
        result = check(args.check)
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
    else:
        names, _, targets, count = isaac_table("tower")
        args.out.parent.mkdir(exist_ok=True, parents=True)
        write_csv(args.out, names, (targets(i) for i in range(count)))
        print(f"Wrote {count} controls to {args.out}")


if __name__ == "__main__":
    main()
