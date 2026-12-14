import sys, json
from pathlib import Path

for batch in sys.argv[1:]:
    for p in sorted(Path(batch).glob("cases/*/try*/result.json")):
        d = json.loads(p.read_text())
        if p.parent.name not in ("try00", "try10"):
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
        if "by_joint" in d:
            print(
                [
                    (k.replace("_joint", ""), round(v["bias_rad"], 2), round(v["rms_rad"], 2))
                    for k, v in sorted(d["by_joint"].items(), key=lambda item: -item[1]["rms_rad"])[
                        :6
                    ]
                ]
            )
