"""Summarize carry and contact for the nominal and non-early-contact pickup placements."""

import sys, json
from pathlib import Path

for arg in sys.argv[1:]:
    for p in sorted(Path(arg).glob("cases/*/try*/result.json")):
        d = json.loads(p.read_text())
        if p.parent.name != "try00" and (
            d.get("held_frames", 0) < 15 or d.get("first_touch", 0) < 65
        ):
            continue
        print(p.parent.parent.name, p.parent.name, d["status"], d.get("flags"))
        if "deformation" not in d:
            continue
        print(
            {k: round(v["p95"], 3) for k, v in d["deformation"].items()},
            "over",
            d.get("above_bin"),
            "inside",
            d.get("contained"),
            "physical",
            d["physical"],
        )
        print(
            "hits",
            [
                (k, r["first"], r["last"], round(r["peak_N"], 1))
                for k, r in d["environmental"].items()
                if r["peak_N"] > 1
            ],
        )
        print(
            "release",
            [
                (k, [round(x, 3) for x in d["grip_review"]["events"][-2][k]])
                for k in ("root", "object")
            ],
        )
