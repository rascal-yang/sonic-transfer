"""Compact H01 diagnostic. Only counts *observed* post-tick contacts if audited."""

import sys, json
from pathlib import Path


def records(c):
    for p in sorted(c.glob("try*/result.json")):
        a = json.loads(p.read_text())
        xy = json.loads((p.parent / "plan.json").read_text())["offset"]
        b = a.get("carton_support", {})
        yield [
            c.name,
            p.parent.name,
            *[round(v * 100, 2) for v in xy],
            int(a["physical"]),
            int(a["quality"]),
            round(a.get("end", 0) * 100, 1),
            round(a.get("metrics", {}).get("external_peak", 0), 1),
            round(a.get("carton_review", {}).get("peak_deg", 0), 1),
            b.get("other_ticks", "?"),
            " ".join(f"{k}={v}" for k, v in b.get("links", {}).items() if "_hand_" not in k),
            ",".join(a.get("flags", [])),
        ]


if __name__ == "__main__":
    print(
        "case trial x_cm y_cm physical quality end_cm external_N tilt_deg other_ticks non_digit_links flags"
    )
    for case in sys.argv[1:]:
        for row in records(Path(case)):
            print(*row)
