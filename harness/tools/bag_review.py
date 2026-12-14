"""Measured phase dynamics from compact bag results, no physics."""

from pathlib import Path
import sys, json
import numpy as np

for arg in sys.argv[1:]:
    for case in sorted(Path(arg).glob("cases/bag_*")):
        print(case.name)
        for p in sorted(case.glob("try*/result.json")):
            a = json.loads(p.read_text())
            k = p.parent.name
            if a["status"] != "complete":
                print(k, a["status"], a["frames"])
                continue
            print(
                k,
                a["first_touch"],
                a["opposed_frames"],
                a["held_frames"],
                round(a["max_lift"], 3),
                round(a["metrics"]["grip_peak"], 1),
                a.get("carried"),
                a.get("above_bin"),
                a["physical"],
                a["flags"],
            )
            if k in ("try00", *sys.argv[2:]):
                print({k: round(t["p95"], 3) for k, t in a["deformation"].items()})
                print(
                    [
                        (k, r["tick"], round(r["N"], 1), r["pairs"][0][:2])
                        for k, r in a["peak_impacts"].items()
                    ]
                )
                print(
                    [
                        (k, round(r["bias_rad"], 3), round(r["rms_rad"], 3))
                        for k, r in sorted(a["by_joint"].items(), key=lambda x: -x[1]["rms_rad"])[
                            :6
                        ]
                    ]
                )
                for r in a["grip_review"]["stages"]:
                    if r["tick"] not in (555, 566, 575, 590, 625, 700, 1090, 1456):
                        continue
                    print(
                        r["tick"],
                        np.round(r["root"], 2),
                        np.round(np.mean(r["digits"], axis=0), 3),
                        np.round(r["knee"], 2),
                        np.round(r["digit_N"], 2),
                        np.round(r["object"], 3),
                    )
