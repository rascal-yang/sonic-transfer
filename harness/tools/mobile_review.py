import sys, json
from pathlib import Path

for batch in sys.argv[1:]:
    for p in sorted(Path(batch).glob("cases/*/try*/result.json")):
        d = json.loads(p.read_text())
        if p.parent.name != "try00" and d.get("held_frames", 0) < 15:
            continue
        print(
            p.parent.parent.name,
            p.parent.name,
            d["status"],
            d.get("flags"),
            d["peak_impacts"].get("external", {}),
        )
        if "deformation" not in d:
            continue
        print(
            "p95",
            {k: round(v["p95"], 4) for k, v in d["deformation"].items()},
            "held",
            d["held_frames"],
            "over",
            d.get("above_bin"),
            "end",
            d.get("bin_error_end"),
            "inside",
            d.get("contained"),
            "physical",
            d["physical"],
        )
        for e in d["grip_review"]["events"][-3:]:
            print(
                e["tick"],
                *[tuple(round(a, 3) for a in e[k]) for k in ["root", "wrist", "object", "digit_N"]],
            )
