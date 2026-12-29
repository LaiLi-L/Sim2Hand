"""Generate a contact viewer from the same states as the gallery.

Run in each environment with the same inputs used by film_paths.py. A frame
must have an identical trajectory sample and a contact reading at that time.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from film_paths import build, payload, ROOT
from film_series import PREFIX, write_charts
from sim2hand.contacts import contact_page, save_contacts

TASKS = ROOT / "docs/media/tasks"


def match_frames(task, reference, actual, data):
    if (
        actual["segments"] != reference["segments"]
        or actual["target"] != reference["target"]
    ):
        raise ValueError(f"Use the exact recording for {task}")
    if len(data["segments"]) != len(reference["segments"]):
        raise ValueError(f"Missing contact episodes for {task}")
    for part, path in zip(data["segments"], reference["segments"]):
        if (
            part["id"] != path["id"]
            or part["width"] != 1
            or len(part["lanes"]) != part["channels"]
        ):
            raise ValueError(f"Need a full resolution timeline for {task}")
        indices = {
            (t, source): k for k, (t, _, source, _, _) in enumerate(part["bins"])
        }
        part["frames"] = [[row[0], indices[row[3], row[2]]] for row in path["rows"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "gym", "robotics", "control", "handover", "desk", "tower"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--gallery", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, default=TASKS)
    args = p.parse_args()
    out = args.out / "contacts.html"
    args.out.mkdir(exist_ok=True, parents=True)
    paths = payload((TASKS / "paths.html").read_text(encoding="utf-8"))["paths"]
    contacts = (
        payload(out.read_text(encoding="utf-8"))["contacts"] if out.is_file() else {}
    )
    with TemporaryDirectory(dir=args.out) as folder:
        work = Path(folder)

        def record(task, path, model, actual):
            info, page = save_contacts(path, work / (task + "-contacts"), model=model)
            data = payload(page)
            match_frames(task, paths[task], actual, data)
            # A gallery button opens a measurable event, not an empty diagram.
            if info["windows"]:
                contacts[task] = data
            else:
                contacts.pop(task, None)

        build(args, work, {}, visit=record)
    if not contacts:
        p.error("Choose recordings that include contact")
    ordered = sorted(contacts, key=lambda k: (k != "tower", k.casefold()))
    out.write_bytes(
        contact_page({"contacts": {k: contacts[k] for k in ordered}}).encode()
    )
    source = (TASKS / "series.js").read_text(encoding="utf-8")
    charts = json.loads(source.removeprefix(PREFIX).strip().removesuffix(";"))
    for task, chart in charts.items():
        if task in contacts:
            chart["contacts"] = True
        else:
            chart.pop("contacts", None)
    write_charts(args.out / "series.js", charts)
    print(len(contacts), "contact timelines saved")


if __name__ == "__main__":
    main()
