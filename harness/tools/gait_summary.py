"""Read compact pre-tick measured stance diagnostics. No simulation."""

import json, sys
from pathlib import Path

for batch in sys.argv[1:]:
    for p in sorted(Path(batch).glob("cases/*/try*/result.json")):
        if p.parent.name not in ("try00", "try10"):
            continue
        d = json.loads(p.read_text())
        g = d.get("gait")
        print(p.parent.parent.name, p.parent.name, d["status"], d.get("flags"))
        if not g:
            continue
        print(
            g["ten_ticks_over_10cm"],
            g["ten_ticks_over_20cm"],
            d["peak_impacts"].get("external", {}).get("tick"),
        )
        for r in g["sections"]:
            print(
                r["end"],
                *[
                    tuple(round(i, 3) for i in r[k])
                    for k in ("root", "target", "foot_height_peak_m")
                ],
                r["foot_clear_ticks"],
                round(r["leg_rms_rad"], 3),
            )
