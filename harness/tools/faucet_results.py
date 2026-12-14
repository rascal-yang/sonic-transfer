from pathlib import Path
import json, sys

for folder in sys.argv[1:]:
    for p in sorted(Path(folder).glob("cases/*")):
        print(p.name)
        for f in sorted(p.glob("try*/result.json")):
            r = json.loads(f.read_text())
            q = json.loads((f.parent / "plan.json").read_text())["offset"]
            if "lever" not in r:
                print(f.parent.name, r["status"])
                continue
            g = r["lever"]
            print(
                f.parent.name,
                *[round(v * 100, 1) for v in q],
                *(round(r[k], 2) for k in ["minimum", "maximum", "end"]),
                g["first"],
                g["lever_ticks"],
                *[round(r["metrics"][k], 2) for k in ["grip_peak", "external_peak", "self_peak"]],
                *[round(r["deformation"][k]["p95"], 3) for k in ["joints_rad", "hand_rad"]],
                r["flags"],
            )
