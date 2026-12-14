"""Stratify exact I04 exports by handle, base and panel contact, without stepping or changing admission."""

import json, sys, os, tempfile
from pathlib import Path
from collections import Counter
import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.strict_index import HERE, proof, read, require, sha
from sonic_transfer.common import digest
from sonic_transfer.source import model
from warehouse import JOINT, HANDLE, LEAF
from tools.review_warehouse import review

OUT = HERE / "door_contact_audit.json"


def describe(row):
    p = Path(row["path"])
    a = read(p / "replay.json")
    hashes = read(p.parents[2] / "hashes.json")
    for f in (p.parent / "scene.xml", p.parent / "profile.json", p.parent / "reference.npz"):
        require(sha(f) == hashes[str(f)], "case input changed")
    require(
        a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and a["integration_sha"] == row["integration"]
        and proof(row) == row["verification_audit_sha256"],
        "certification",
    )
    m = model(p.parent)
    with np.load(p / "frames.npz") as z, np.load(p.parent / "reference.npz") as ref:
        x = z["qpos"]
        require(digest(x) == a["trace_sha"] and len(x) == row["frames"] + 1, "trajectory")
        w = review(p, m, x, ref["measured"], a)
    require(w == row["warehouse"] and not w["warnings"], "phase proof")
    aligned = set(w["aligned_indices"])
    d = mj.MjData(m)
    leaf = m.body(LEAF).id
    robot = m.body("pelvis").id
    j = m.joint(JOINT).qposadr[0]
    stop = w["proof"]["opened"] + 1
    require(x[stop, j] >= 0.65 and np.max(x[:stop, j]) < 0.65, "opening clock")
    by_geom = {m.geom(HANDLE).id: "handle", m.geom("I06_handle_base_contact").id: "base"}
    phase = Counter()
    early = Counter()
    touched = set()
    onset = None
    for i in range(len(x) - 1):
        if i > stop and i not in aligned:
            continue
        d.qpos[:] = x[i]
        mj.mj_fwdPosition(m, d)
        contact = set()
        for c in d.contact:
            if c.dist > c.includemargin:
                continue
            u, v = c.geom
            if m.geom_bodyid[u] == leaf:
                u, v = v, u
            if m.geom_bodyid[v] != leaf or m.body_rootid[m.geom_bodyid[u]] != robot:
                continue
            contact.add((by_geom.get(v, "panel"), m.body(m.geom_bodyid[u]).name))
        if i <= stop and contact:
            if onset is None:
                onset = i
            early.update({g for g, _ in contact})
            early.update({b for _, b in contact})
        if i in aligned:
            kinds = set()
            for g, b in contact:
                if b.startswith("right_hand_") and g != "panel":
                    kinds.add(g)
                    if g == "handle":
                        kinds.add(b.split("_")[2])
            require(kinds, "missing hand contact")
            phase.update(kinds)
            if "handle" in kinds and "thumb" in kinds and kinds & {"index", "middle"}:
                touched.add(i)
    return dict(
        source_id=row["source_id"],
        experiment=row["experiment_id"],
        integration=row["integration"],
        proof=row["verification_audit_sha256"],
        first_sample=onset,
        opened_sample=stop,
        through_opening=early,
        aligned_handle_and_base=phase,
        aligned_ticks=len(aligned),
        thumb_and_finger_handle_ticks=len(touched),
        force_ticks=w["proof"]["handle_ticks"],
        early_force_run=w["proof"]["early_handle_run"],
        tail_plane_min_m=w["proof"]["tail_plane_min_m"],
        tail_speed_peak=w["proof"]["tail_speed_peak"],
    )


def summary():
    rows = [r for r in read(HERE / "strict.json")["train"] if r["task"] == "warehouse"]
    require(rows, "no certified I04")
    return dict(
        physics_steps=0,
        control_hz=50,
        probe_sha=sha(__file__),
        scope="Geometric contact at pre-control qpos. Thumb and finger on handle does not establish force closure. Through-opening counts overlap and include panel. Force evidence combines base and handle at 200 Hz aggregated to control ticks.",
        rows=[describe(r) for r in rows],
    )


if __name__ == "__main__":
    data = summary()
    if sys.argv[1:] == ["--check"]:
        require(read(OUT) == data, "stale door audit")
    else:
        require(len(sys.argv) == 1, "arguments")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            f = Path(tmp) / OUT.name
            f.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            os.replace(f, OUT)
    for r in data["rows"]:
        print(
            r["source_id"],
            r["aligned_handle_and_base"],
            r["thumb_and_finger_handle_ticks"],
            r["through_opening"],
        )
