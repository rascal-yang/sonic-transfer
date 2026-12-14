"""Audit the exported rigid handle orientation over the commanded grasp, without simulation."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from sonic_transfer.common import digest, read, rot, require, sha
from sonic_transfer.source import model
from delivery.placement_review import released_on_cue


def review(p, parquet):
    case = p.parent
    meta = read(case / "profile.json")
    hashes = read(case.parents[1] / "hashes.json")
    for file in (case / "profile.json", case / "scene.xml"):
        require(sha(file) == hashes[str(file)], "input drift")
    a = read(p / "replay.json")
    require(
        meta["proxy"]
        and meta["lane"] == "trash"
        and a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and released_on_cue(meta, a),
        "missing controlled release",
    )
    m = model(case)
    j = m.joint("payload_free").qposadr[0]
    tab = pq.read_table(parquet, columns=["sim.qpos"])
    q = np.stack(tab["sim.qpos"].to_numpy())[:, : m.nq]
    with np.load(p / "frames.npz") as frames:
        x = frames["qpos"]
        require(digest(x) == a["trace_sha"] and np.array_equal(q, x[:-1]), "state mismatch")
    first, last = (
        (meta["events"][k] for k in ("close", "release")) if meta.get("events") else (567, 1456)
    )
    z = rot(q[first:last, j + 3 : j + 7]).as_matrix()[:, 2, 2]
    tilt = np.degrees(np.arccos(np.clip(z, -1, 1)))
    spans = (np.flatnonzero(np.diff(np.r_[False, z < 0, False])) + first).reshape(-1, 2)
    return dict(
        integration=a["integration_sha"],
        window=[first, last],
        max_tilt_deg=float(tilt.max()),
        p95_tilt_deg=float(np.percentile(tilt, 95)),
        below_horizontal_frames=int((z < 0).sum()),
        below_horizontal_intervals=spans.tolist(),
        below_horizontal_s=float((z < 0).sum() / 50),
        warning="Rigid tie below horizontal during grasp; not a measured real bag orientation."
        if len(spans)
        else None,
        opposed_before_open=a["grip_review"]["opposed_over_bin_before_open"],
        last_opposed=a["grip_review"]["last_opposed"],
        geometry=a["grip_review"]["geometry"],
    )


if __name__ == "__main__":
    print(json.dumps(review(*map(Path, sys.argv[1:]))))
