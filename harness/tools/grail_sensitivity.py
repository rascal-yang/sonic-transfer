"""Recount observed attempts at alternate bottle tolerances without changing any admission."""

import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BOTTLE = {"bottle.max_height_error_m", "bottle.max_axis_error_rad"}


def read(path):
    return json.loads(path.read_text())


def matching(trial):
    if not trial["physical"]:
        return
    yield "physical"
    if not trial["accepted"]:
        return
    yield "basic"
    if set(trial["strict_precheck"]["issues"]) - BOTTLE:
        return
    for deg in (15, 20, 25, 30, math.degrees(0.65)):
        for cm in (5, 7.5, 10, 15):
            if (trial["axis_error_rad"]["maximum"] <= math.radians(deg)
                    and trial["height_error_m"]["maximum"] <= cm / 100):
                yield f"{deg:g}deg_{cm:g}cm"


def review(folder):
    counts, blocked, cases = Counter(), Counter(), []
    for f in sorted(folder.glob("extra_additional/*/result.json")):
        job = read(f)
        if not job["selector"].startswith("grail:"):
            continue
        root = Path(job["root"])
        case, = (root / "cases").iterdir()
        trials = {p.parent.name: read(p) for p in sorted(case.glob("try*/result.json"))}
        if not read(root / "execution_audit.json")["passed"] or len(trials) != job["done"]["attempts"]:
            raise ValueError(case)
        hits = {}
        for name, trial in trials.items():
            for gate in matching(trial):
                hits.setdefault(gate, name)
        if job["status"] == "verified":
            hits["verified"] = job["done"]["selected"]
        counts.update(hits.keys())
        common = []
        if "physical" in hits and "basic" not in hits:
            common = sorted(set.intersection(*[set(x["flags"]) for x in trials.values() if x["physical"]]))
            blocked.update(common)
        examples = {}
        for name in sorted(set(hits.values())):
            trial = trials[name]
            examples[name] = dict(
                sha256=hashlib.sha256((case / name / "result.json").read_bytes()).hexdigest(),
                lift_end_cm=trial["end"] * 100,
                final_opposed=trial["final_opposed"],
                max_axis_deg=math.degrees(trial["axis_error_rad"]["maximum"]),
                max_height_cm=trial["height_error_m"]["maximum"] * 100,
                flags=trial["flags"],
                issues=trial.get("strict_precheck", {}).get("issues"),
            )
        cases.append(dict(selector=job["selector"], root=str(root), first_matching_trial=hits,
                          examples=examples, common_quality_flags=common))
    result = dict(
        as_of=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        sources=len(cases), hits=counts, common_quality_flags=blocked,
        scope="Post hoc source-level upper bounds on recorded trials. No changed acceptance, replay or training admission.",
        cases=cases,
    )
    (folder / "grail_sensitivity.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    print(len(cases), dict(counts), dict(blocked))


if __name__ == "__main__":
    review(Path(sys.argv[1]))
