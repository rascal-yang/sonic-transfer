"""New GRAIL meshes, one certified shoulder recipe, and the same right-hand ranking used for SIMPLE."""

import numpy as np
import tempfile, sys, json, traceback
from pathlib import Path
from simple_screen import CLOSURE_WINDOW
from dojo_screen import signature, score
from tools.grail_shoulder import build
from grail_batch import HERE, model, require, read, sha, now, ROOT, preflight, fingerprint
from sonic_transfer.common import BODY

PARENT = ROOT / "experiments/2026-12/14/20261214_0353_humano_replay"
SEED = PARENT / "cases/grail_alcohol_7__005-out24"
GEOMETRY = HERE / "manifests/grail_geometry20.json"
MANIFEST = HERE / "manifests/grail_ranked.json"
CODE = "grail:bottle"


def sources():
    g = read(GEOMETRY)
    require(
        g["normalizer"] == sha(HERE / "tools/normalize_pickup.py")
        and g["revision"] == read(SEED / "profile.json")["revision"],
        "geometry source",
    )
    return g["cases"]


def transfer(out, key):
    src = sources()[key]
    require(src["status"] == "ready", "table support")
    r, q, b, h = build(out, key, 24)
    require(
        sha(r["raw"]) == src["raw_sha"]
        and sha(r["grail_data"]) == src["source_sha"]
        and sha(Path(r["raw"]).parent / "lineage.json") == src["lineage_sha"],
        "GRAIL input",
    )
    r.update(
        grail_ranked=True,
        prediction="Use the same closure, shoulder and elbow references across different bottle meshes with each recording's own source timing and targets.",
    )
    m = model(out)
    j = BODY.index("right_shoulder_roll_joint")
    lo, hi = m.joint(BODY[j]).range
    require(np.all((b[:, 7 + j] >= lo) & (b[:, 7 + j] <= hi)), "shoulder range")
    return r, q, b, h


def pins():
    return {
        f.name: sha(f)
        for f in (
            GEOMETRY,
            HERE / "grail_screen.py",
            HERE / "tools/grail_shoulder.py",
            HERE / "tools/grail_clearance.py",
            HERE / "tools/grail_geometry.py",
            HERE / "grail_batch.py",
            HERE / "external.py",
            HERE / "dojo_screen.py",
            HERE / "simple_screen.py",
        )
    }


def validate_manifest(data):
    require(pins() == data["fingerprints"], "GRAIL screen changed")
    c = data["cohorts"][CODE]
    require(
        c["seed"] == str(SEED) and c["seed_sha"] == read(SEED / "profile.json")["raw_sha"],
        "GRAIL seed",
    )
    src = sources()
    require(
        list(src) == [v["key"] for v in c["rows"]]
        and len({r["raw_sha"] for r in c["rows"]}) == len(src),
        "GRAIL source list",
    )
    for r in c["rows"]:
        k = r["key"]
        require(
            r["raw_sha"] == src[k]["raw_sha"]
            and r["selector"] == f"grail:{k}-transfer"
            and r["episode"] == int(k.split("__")[1]),
            "GRAIL selector",
        )
        if r["status"] == "eligible":
            require(
                src[k]["status"] == "ready" and np.isfinite(r["distance"]) and r["distance"] >= 0,
                "GRAIL candidate",
            )
    return c


def prepare(path):
    c = dict(
        started=now(), seed=str(SEED), seed_sha=read(SEED / "profile.json")["raw_sha"], rows=[]
    )
    with np.load(SEED / "input.npz") as z:
        c["seed_cue"], ref = signature(
            model(SEED), CLOSURE_WINDOW, read(SEED / "profile.json"), SEED, z["hands"]
        )
    for key, src in sources().items():
        v = dict(
            key=key,
            episode=int(key.split("__")[1]),
            selector=f"grail:{key}-transfer",
            raw_sha=src["raw_sha"],
        )
        c["rows"].append(v)
        if src["status"] == "excluded":
            v.update(status="excluded", reason=src["reason"])
            continue
        try:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                row, q, b, h = transfer(p, key)
                m = model(p)
                preflight(m, row, q, b, h)
                t, val = signature(m, CLOSURE_WINDOW, row, p, h)
                v.update(
                    status="eligible", cue=t, **fingerprint(p, row, q, b, h), **score(val, ref)
                )
        except Exception as e:
            v.update(status="technical", reason=str(e), error=traceback.format_exc())
            if isinstance(e, ValueError) and str(e) in (
                "GRAIL initial",
                "shoulder range",
                "elbow range",
                "single close required",
                "move away from table",
            ):
                v.update(status="excluded")
                del v["error"]
        print(key, v["status"], v.get("reason", v.get("distance")), flush=True)
    c["ended"] = now()
    data = dict(cohorts={CODE: c}, fingerprints=pins())
    validate_manifest(data)
    with path.open("x") as fp:
        json.dump(data, fp, indent=1, allow_nan=False)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else MANIFEST)
