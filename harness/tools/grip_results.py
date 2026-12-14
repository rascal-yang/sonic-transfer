import json, sys
from pathlib import Path

for p in sorted(Path(sys.argv[1]).glob("cases/*")):
    trials = [
        (i.parent.name, json.loads(i.read_text())) for i in sorted(p.glob("try*/result.json"))
    ]
    print(p.name, len(trials))
    for name, d in sorted(trials, key=lambda t: -t[1].get("max_lift", 0))[:3]:
        print(
            name,
            *[d.get(k) for k in ["physical", "quality", "flags", "final_opposed"]],
            *[
                round(x, 3)
                for x in [
                    d.get("max_lift", 0),
                    d.get("metrics", {}).get("grip_peak", 0),
                    d.get("axis_error_rad", {}).get("maximum", -1),
                ]
            ],
            d.get("deformation", {}).get("flags"),
        )
