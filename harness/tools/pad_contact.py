"""Geometric contact, not a force or rolling estimate. No physics integration."""

import json
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import read, require, digest, sha, now
from sonic_transfer.source import model


def audit(item):
    path = Path(item["path"])
    case = path.parent
    r = read(case / "profile.json")
    a = read(path / "replay.json")
    hashes = read(case.parents[1] / "hashes.json")
    require(
        r["proxy"]
        and item["split"] == "review"
        and a["certified"]
        and a["exact"]
        and item["integration"] == a["integration_sha"],
        "review only",
    )
    for p in [case / "profile.json", case / "scene.xml"]:
        require(sha(p) == hashes[str(p)], "input")
    with np.load(path / "frames.npz") as z:
        x = z["qpos"]
    require(digest(x) == a["trace_sha"], "trace")
    m = model(case)
    d = mj.MjData(m)
    i = m.joint("payload_free").qposadr[0]
    xy = x[:, i : i + 2]
    pair = {m.geom(k).id for k in ("can", "orange_pad")}
    active = np.zeros(len(x), bool)
    for t, state in enumerate(x):
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        active[t] = any(c.dist <= c.includemargin and set(c.geom) == pair for c in d.contact)
    j = r["release"] + 65
    first = int(np.flatnonzero(active)[0])
    require(first == item["review"]["geometry"]["first_pad_contact"] and first <= j, "pad onset")
    before = np.flatnonzero(active[: j + 1])
    contact = active[:-1] & active[1:]
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return dict(
        experiment=item["experiment_id"],
        case=case.name,
        training_allowed=False,
        first_pad=first,
        release=j,
        pad_ticks_through_release=len(before),
        span=j - first + 1,
        center_net_m=float(np.linalg.norm(xy[j] - xy[first])),
        center_path_in_contact_m=float(length[:j][contact[:j]].sum()),
        center_net_after_open_m=float(np.linalg.norm(xy[j + 45] - xy[j])),
        peak_center_shift_in_contact_m=float(np.linalg.norm(xy[before] - xy[first], axis=1).max()),
    )


if __name__ == "__main__":
    start = now()
    index = read(Path(__file__).resolve().parents[1] / "review_catalog.json")
    data = [
        audit(item) for item in index["new"] + index["duplicates"] if item["source"] == "OpenHLM"
    ]
    print(
        json.dumps(
            dict(start=start, end=now(), physics_steps=0, script=sha(__file__), reviews=data)
        )
    )
