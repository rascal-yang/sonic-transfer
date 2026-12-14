"""Materialize R02 ranked candidates without stepping or accessing source actions as tokens."""

from pathlib import Path
import json, tempfile
from sonic_transfer.common import digest, read, require, sha, now
from retail_transfer import CASE, BASE, HERE, SCREEN, build, ranked_sources

INDEX = HERE / "manifests" / "retail_ranked.json"


def provenance():
    for name, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / name) == h, "basket contract")
    require(sha(SCREEN) == read(BASE / "hashes.json")[str(SCREEN)], "basket screen")
    return dict(
        seed=str(CASE),
        seed_sha=read(CASE / "profile.json")["raw_sha"],
        screen=sha(SCREEN),
        anchor=sha(BASE / "contract.sha256"),
        implementation=sha(Path(__file__)),
        recipe=sha(HERE / "retail_transfer.py"),
    )


def fields(item):
    return dict(
        status="eligible",
        episode=item["episode"],
        selector=f"dojo:R02-{item['episode']}-transfer",
        raw_sha=item["sha256"],
        distance=item["peak_lateral_speed"],
        cue=item["closure"],
    )


def validate(data):
    require(data["provenance"] == provenance() and data["physics_steps"] == 0, "basket manifest")
    c = data["cohorts"]["R02"]
    seed = read(CASE / "profile.json")
    rows = c["rows"]
    require(
        len(set(r["raw_sha"] for r in rows)) == len(rows)
        and seed["raw_sha"] not in {r["raw_sha"] for r in rows},
        "duplicate raw basket",
    )
    for r, original in zip(rows, ranked_sources(), strict=True):
        require(
            all(r[k] == v for k, v in fields(original).items())
            and r["scene_sha"] == sha(CASE / "scene.xml")
            and r["initial_sha"] == seed["initial_sha"],
            "basket order or scene drift",
        )
    return c


def create():
    start = now()
    pins = provenance()
    rows = []
    for item in ranked_sources():
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            row, q, b, h = build(dest, item["episode"])
            rows.append(
                dict(
                    **fields(item),
                    initial_sha=digest(q),
                    body_sha=digest(b),
                    hand_sha=digest(h),
                    scene_sha=sha(dest / "scene.xml"),
                )
            )
            require(row["transfer_rank"] == len(rows), "rank")
    data = dict(
        start=start,
        end=now(),
        physics_steps=0,
        provenance=pins,
        cohorts={"R02": dict(seed=str(CASE), seed_sha=pins["seed_sha"], rows=rows)},
    )
    validate(data)
    with INDEX.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=1)
    print(INDEX, len(rows), start, data["end"])


if __name__ == "__main__":
    create()
