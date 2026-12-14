"""Compact, offline view of approach, wrist transport and release failures."""

import sys, json
from pathlib import Path

for root in sys.argv[1:]:
    for case in sorted((Path(root) / "cases").glob("*")):
        print(
            case.name,
            "trial peakN handN held carried endTiltDeg XYZatRelease_cm tiltDeg over supported reason",
        )
        for p in sorted(case.glob("try*/result.json")):
            a = json.loads(p.read_text())
            if "redcan" not in a:
                print(p.parent.name, a["status"], a["frames"])
                continue
            q = a["redcan"]
            z = a.get("can_diagnostics")
            v = (
                [*[round(k * 100) for k in z[6]["can"]], round(z[6]["tilt"] * 57.296)]
                if z
                else ["-"]
            )
            print(
                p.parent.name,
                round(a["metrics"]["external_peak"]),
                round(a["metrics"]["grip_peak"]),
                q["held"],
                q["carried"],
                round(q["final_tilt"] * 57.296),
                *v,
                q["over"],
                q["support"],
                ",".join(a["flags"]) or ("pass" if a["physical"] else ",".join(q["warnings"])),
            )
