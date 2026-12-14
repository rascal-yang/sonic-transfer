import sys, json
import numpy as np
from pathlib import Path

for case in sorted(Path(sys.argv[1]).glob("cases/*")):
    rows = [
        (f.parent.name, json.loads(f.read_text())) for f in sorted(case.glob("try*/result.json"))
    ]
    print(case.name, len(rows))
    for name, a in rows:
        d = a.get("deformation", {})
        print(
            name,
            a["status"],
            a.get("first_touch"),
            a.get("held_frames"),
            round(a.get("max_lift", 0), 3),
            a.get("opposed_frames"),
            a.get("flags"),
            {k: round(v["p95"], 3) for k, v in d.items()} if name == "try00" else "",
        )
        if name == "try00":
            print(a.get("peak_impacts"))
            for e in a.get("grip_review", {}).get("events", []):
                print(
                    e["tick"],
                    "w",
                    np.round(e["wrist"], 3),
                    "p",
                    np.round(np.mean(e["digits"], axis=0), 3),
                    "o",
                    np.round(e["object"], 3),
                    "F",
                    np.round(e["digit_N"], 2),
                )
