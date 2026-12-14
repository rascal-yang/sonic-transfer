"""Attempt-level metrics for complete and truncated event-aligned replays."""

from pathlib import Path
import sys
from report import read
import numpy as np

for arg in sys.argv[1:]:
    for case in sorted(Path(arg).glob("cases/bag_*")):
        profile = read(case / "profile.json")
        t = profile["events"]
        print(case.name, profile["episode"], t["close"], t["release"], "V2", t["start"], t["stop"])
        for f in sorted(case.glob("try*/result.json")):
            a = read(f)
            if a["status"] != "complete":
                print(f.parent.name, a["status"], a["frames"])
                continue
            r = a["grip_review"]
            if f.parent.name == "try00":
                print(
                    "direct",
                    a["flags"],
                    [(k, round(v["p95"], 3)) for k, v in a["deformation"].items()],
                )
                for k, v in a["phase_peaks"].items():
                    for c in ["self", "external"]:
                        if c in v and v[c]["N"] > 10:
                            z = v[c]
                            print(c, z["tick"], round(z["N"]), z["pairs"][0][:2])
                for e in r["stages"]:
                    if e["tick"] in [t["close"] - 1, t["close"] + 8, t["release"]]:
                        print(
                            e["tick"],
                            "finger avg",
                            np.round(np.mean(e["digits"], axis=0), 3),
                            "object start",
                            np.round(profile["object_start"], 3),
                            "bin",
                            np.round(profile["bin_xy"], 3),
                        )
            print(
                f.parent.name,
                a["first_touch"],
                a["held_frames"],
                r["last_opposed"],
                a.get("carried"),
                r["opposed_over_bin"],
                round(a["metrics"]["grip_peak"], 1),
                a["physical"],
                a["quality"],
            )
