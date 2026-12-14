"""Attribute an already certified bottle's slip to parts of the motion, without stepping."""

from pathlib import Path
import sys, json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.contact_quality import measure, inspect, require, read, HERE, issues
from sonic_transfer.source import model
from sonic_transfer.common import now


def phases(meta, lift, last):
    bounds = [0, meta["closure"] + 65, meta["release"] + 65, last]
    names = ["approach", "manipulation_without_confirmed_lift", "opening_and_withdrawal"]
    if lift is not None:
        bounds.insert(2, lift)
        names[1:2] = ["closing_to_lift", "carry_and_lower"]
    require(all(a < b for a, b in zip(bounds, bounds[1:])), "event order")
    return list(zip(names, bounds, bounds[1:]))


def decompose(r):
    start = now()
    total = inspect(r)
    case = Path(r["path"]).parent
    meta = read(case / "profile.json")
    require(meta["task"] == "soap", "soap task")
    m = model(case)
    with np.load(case / Path(r["path"]).name / "frames.npz") as z:
        x = z["qpos"]
    sections = []
    for name, a, b in phases(meta, total["lift"], len(x) - 1):
        sections.append(dict(name=name, begin=a, end=b, **measure(m, meta, x[a : b + 1])["pickup"]))
    require(
        abs(sum(s["tangent_m"] for s in sections) - total["pickup"]["tangent_m"]) < 1e-10,
        "path discrepancy",
    )
    return dict(
        experiment=case.parents[1].name,
        trial=r["path"],
        integration=r["integration"],
        start=start,
        end=now(),
        physics_steps=0,
        total=total,
        issues=issues("soap", total),
        sections=sections,
    )


if __name__ == "__main__":
    rows = read(HERE / "training.json")["train"]
    print(
        json.dumps([decompose(r) for r in rows if r["task"] == "soap"], allow_nan=False, indent=1)
    )
