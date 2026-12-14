"""Compare original simulator hashes with the matched terminal geometry audit."""

from pathlib import Path
from report import root, read
import sys


def compare(e):
    case = Path(e) / "cases/bag_audit80"
    parent = case.parents[2] / read(case / "profile.json")["treatment"]["parent"]
    fields = [
        "initial_sha",
        "motor_sha",
        "integration_sha",
        "token_sha",
        "hand_sha",
        "force_sha",
        "trace_sha",
        "velocity_sha",
        "wbc_sha",
        "steps",
        "physical",
        "quality",
        "accepted",
    ]
    files = sorted(parent.glob("try*/result.json"))
    assert files
    for p in files:
        old = read(p)
        q = case / p.relative_to(parent)
        new = read(q)
        for k in fields:
            if new[k] != old[k]:
                raise ValueError((k, q))
        if new.get("above_bin"):
            print(q.parent.name, new["grip_review"]["geometry"])
    print(len(files), "matched", ", ".join(fields))


if __name__ == "__main__":
    compare(sys.argv[1])
