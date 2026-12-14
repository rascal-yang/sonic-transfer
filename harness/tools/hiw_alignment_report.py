"""Recheck paired HIW release and hip experiments without advancing physics."""

import json, sys
from hashlib import sha256
from pathlib import Path
from proxy_variants import DAY, ROOT, frozen, check, read


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def report():
    review = read(ROOT / "review_catalog.json")
    grip = read(ROOT / "gripper_audit.json")
    check(all(sha(ROOT / k) == v for k, v in grip["sha256"].items()), "rerun flywheel grippers")

    def index(items):
        rows = {r["integration"]: r for r in items}
        check(len(rows) == len(items), "ambiguous integration")
        return rows

    items = index(review["new"] + review["duplicates"])
    hands = index(grip["rows"])
    contacts = index(read(ROOT / "contact_quality.json")["rows"])
    motion = index(read(ROOT / "motion_audit.json")["review"])
    base = DAY / "20261214_0640_humano_replay/cases/hiw_8-11-b22-late8-g78"
    ref = read(base / "try02/result.json")
    rows = []
    times = {}
    videos = []
    for t in ("0640", "0814", "0817", "0820", "0821"):
        p = DAY / ("20261214_" + t + "_humano_replay" + ("_02" if t == "0814" else ""))
        times[p.name] = read(p / "timing.json")
        audit = frozen(p)
        pins = read(p / "hashes.json")
        if t in ("0814", "0821"):
            (v,) = read(p / "comparison_video_sources.json")
            check(
                sha(v["path"]) == sha(v["shallow"]) == v["sha256"]
                and Path(v["shallow"]).parent == p,
                p,
            )
            videos.append(
                {
                    k: v[k]
                    for k in (
                        "experiment",
                        "start",
                        "end",
                        "bytes",
                        "sha256",
                        "render_and_verify_s",
                        "shallow",
                    )
                }
            )
        for name, done in audit["cases"].items():
            c = p / "cases" / name
            if t == "0640" and c != base:
                continue
            check(
                read(c / "done.json") == done and sha(c / "scene.xml") == sha(base / "scene.xml"), c
            )
            for k in ("input.npz", "reference.npz", "scene.xml", "profile.json"):
                check(sha(c / k) == pins[str(c / k)], c / k)
            results = [read(c / f"try{i:02d}" / "result.json") for i in range(done["attempts"])]
            a = results[2]
            check(a["initial_sha"] == ref["initial_sha"], c)
            check(
                all(
                    r["status"] == "complete"
                    and r["steps"] == 4092
                    and r["mixed"] == r["copied"] == 0
                    and r["hand_sha"] == ref["hand_sha"]
                    and r["token_sha"] == a["token_sha"]
                    for r in results
                ),
                c,
            )
            row = dict(
                experiment=p.name,
                variant=name,
                attempts=len(results),
                selected=done["selected"],
                task=sum(r["physical"] for r in results),
                quality=sum(r["quality"] for r in results),
                steps=sum(r["steps"] for r in results),
                try02=dict(
                    initial=a["initial_sha"],
                    task=a["physical"],
                    flags=a["flags"],
                    hip=a["environmental"].get("left_hip_roll_link/payload"),
                    external=a["peak_impacts"]["external"],
                ),
            )
            rows.append(row)
            if not done["selected"]:
                continue
            folder = c / done["selected"]
            r = read(folder / "result.json")
            key = r["integration_sha"]
            i = items[key]
            q = contacts[key]
            g = hands[key]
            check(
                Path(i["path"]) == folder
                and r["accepted"]
                and not q["keep"]
                and not g["training_allowed"]
                and g["variant"] == name,
                name,
            )
            proof = Path(i["verification"])
            frozen(proof)
            times[proof.name] = read(proof / "timing.json")
            row.update(
                paired=r["initial_sha"] == ref["initial_sha"],
                integration=key,
                verification=proof.name,
                carry=i["review"]["carry"],
                geometry=g["geometry"],
                motion_flags=q["motion_flags"],
                contact_flags=q["flags"],
                wrist_m=motion[key]["metrics"]["wrist_m"],
                bin=r["bin_audit"],
            )
    check(
        len(rows) == 9
        and len({items[r["integration"]]["sha"] for r in rows if r["selected"]}) == 1,
        "HIW source count",
    )
    return dict(baseline=base.name, timing=times, videos=videos, rows=rows, training_allowed=False)


if __name__ == "__main__":
    path = ROOT / "hiw_alignment.json"
    data = report()
    if sys.argv[1:] == ["--check"]:
        check(read(path) == data, "stale alignment report")
    else:
        check(len(sys.argv) == 1, "arguments")
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for r in data["rows"]:
        print(
            r["variant"],
            r["attempts"],
            r["task"],
            r["quality"],
            r["selected"],
            r.get("motion_flags"),
        )
