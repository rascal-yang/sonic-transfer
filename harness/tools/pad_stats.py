"""Read-only, no simulator. One line per case. Never treat G retries as new sources."""

import sys, json, hashlib
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def report(folder):
    for key, digest in read(folder / "contract.sha256").items():
        if hashlib.sha256((folder / key).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen contract drift")
    audit = read(folder / "execution_audit.json")
    if not audit["passed"]:
        raise ValueError("audit")
    for name, done in audit["cases"].items():
        case = folder / "cases" / name
        meta = read(case / "profile.json")
        if "pad_gain" not in meta:
            continue
        paths = sorted(case.glob("try*/result.json"))
        attempts = [read(p) for p in paths]
        direct = attempts[0]
        if (
            len(paths) != done["attempts"]
            or done != read(case / "done.json")
            or not all(
                a["token_sha"] == direct["token_sha"] and a["hand_sha"] == direct["hand_sha"]
                for a in attempts
            )
        ):
            raise ValueError("G controls")
        result = dict(
            experiment=folder.name,
            variant=name,
            attempts=len(paths),
            physical=sum(a["physical"] for a in attempts),
            accepted=sum(a["accepted"] for a in attempts),
            collision_flags=sum("external_peak" in a["flags"] for a in attempts),
            selected=done["selected"],
        )
        for k, t in [("direct", "try00"), ("certificate", done["selected"])]:
            if not t:
                continue
            p = case / t
            a = read(p / ("replay.json" if k == "certificate" else "result.json"))
            if k == "certificate" and not (
                a["certified"]
                and a["exact"]
                and all(a["matched"].values())
                and a["matched"]["pad_fidelity"]
            ):
                raise ValueError("replay mismatch")
            z = a["redcan"]
            j = meta["release"] + 65
            within = j - 35 <= z["last"] <= j + 20
            late = z.get("release_check", {}).get("late_right_ticks")
            if late is None and within and z["over"] >= 5:
                late = ">=1" if "not_released_over_pad" in z["warnings"] else 0
            scores = a["pad_fidelity"]
            if scores["training_allowed"] or not {"review_only", "hand_rad.unavailable"}.issubset(
                scores["flags"]
            ):
                raise ValueError("proxy")
            result[k] = dict(
                wrist_cm=round(scores["metrics"]["wrist_m"]["right"]["p95"] * 100, 3),
                arm_rad=round(scores["metrics"]["arm_rad"]["right"]["p95"], 4),
                margin_cm=round(z["pad_margin_m"] * 100, 2),
                over=z["over"],
                last_in_window=within,
                late_right_ticks=late,
                stable="not_stable_on_pad" not in z["warnings"],
                over_threshold=scores["violations"],
                external_N=round(a["metrics"]["external_peak"], 1),
                speed=round(a["end_speed"], 3),
            )
        yield result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for row in report(Path(arg)):
            print(json.dumps(row, ensure_ascii=False))
