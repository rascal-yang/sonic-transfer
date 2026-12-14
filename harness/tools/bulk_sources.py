"""New trajectory adapters. No dynamics or latent reuse during source preview."""

import ast
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from sonic_transfer.common import BODY, HAND, ROOT, read, save, sha, digest, require, indices, rot
from sonic_transfer.source import prepare, model
from sonic_transfer.planning import close_hand, tighten, extend, placements
from sonic_transfer.simulation import robot_overlap
from sources import E, HINGE, padded
from autoqueue import HERE
from tools.fetch_loco_more import TASK, REV as LOCO_REV

D = ROOT / "experiments/2026-12/14"
ASSETS = HERE / "assets"
BASES = {
    "mp": D / "20261214_0457_humano_replay",
    "grail": D / "20261214_0425_humano_replay",
    "loco": D / "20261214_0217_humano_replay",
}
SEEDS = [
    BASES["mp"] / "cases/mp_can-215-roll11-p10",
    D / "20261214_0457_humano_replay_02/cases/mp_can-217-roll11-p15",
]


def mp_build(out, ep):
    from mp_can import REV

    src = ASSETS / "mp98"
    raw = src / f"episode_{ep:06}.parquet"
    require(
        sha(raw) == read(src / f"{ep}.origin")["sha256"]
        and REV in read(src / f"{ep}.origin")["url"],
        "MP provenance",
    )
    require(
        read(src / f"{ep}.json")
        == json.loads((src / "episodes.jsonl").read_text().splitlines()[ep]),
        "metadata drift",
    )
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "mp"
        info = prepare(src, ep, folder)
        shutil.copyfile(folder / "scene.xml", out / "scene.xml")
        z = dict(np.load(folder / "input.npz"))
    cl = info["close"]
    require(cl >= 13, "insufficient close window")
    initial = z["initial"]
    b = extend(z["body"])
    h = tighten(close_hand(z["hands"], cl), cl)
    np.savez_compressed(out / "reference.npz", pose=z["source"], measured=z["source_hand"])

    # Nearest source by closure-relative joint window, no access to seed latent or controller state.
    def distance(seed):
        k = read(seed / "profile.json")["closure"]
        with np.load(seed / "reference.npz") as f:
            return float(
                np.mean(
                    (z["source"][cl - 10 : cl + 10, -7:] - f["pose"][k - 10 : k + 10, -7:]) ** 2
                )
            )

    c = min(SEEDS, key=distance)
    parent = c.parents[1]
    sr = read(c / "profile.json")
    k = sr["closure"]
    p = c / read(c / "done.json")["selected"]
    original = Path(sr["mp_seed"]).parent
    files = [
        src / "info.json",
        src / "manifest.json",
        src / "episodes.jsonl",
        src / f"{ep}.origin",
        src / f"{ep}.json",
        c / "input.npz",
        original / "input.npz",
        p / "replay.json",
        p / "plan.json",
        p / "frames.npz",
        c / "done.json",
    ]
    for seed in SEEDS:
        frozen = seed.parents[1]
        cert = read(frozen / "contract.sha256")
        require(all(sha(frozen / n) == v for n, v in cert.items()), "MP contract")
        hashes = read(frozen / "hashes.json")
        for f in [
            seed / "reference.npz",
            seed / "profile.json",
            seed / "input.npz",
            Path(read(seed / "profile.json")["mp_seed"]).parent / "input.npz",
        ]:
            require(sha(f) == hashes[str(f)], "MP parent drift")
            files.append(f)
        files.extend(
            [
                frozen / x
                for x in (
                    "experiment.json",
                    "execution_audit.json",
                    "hashes.json",
                    "contract.sha256",
                )
            ]
        )
    require(
        read(parent / "execution_audit.json")["cases"][c.name]["selected"] == p.name
        and read(p / "replay.json")["certified"],
        "MP certificate",
    )
    with np.load(c / "input.npz") as saved, np.load(original / "input.npz") as src0:
        delta = saved["body"][:, -14:] - extend(src0["body"])[:, -14:]
        t = np.arange(len(b))
        aligned = np.interp(
            t,
            [0, 65, 65 + cl, len(b) - 151, len(b) - 1],
            [0, 65, 65 + k, len(delta) - 151, len(delta) - 1],
        )
        b[:, -14:] += np.stack(
            [np.interp(aligned, np.arange(len(delta)), d) for d in delta.T], axis=1
        )
    m = model(out)
    for j, name in enumerate(BODY[-14:]):
        b[:, 22 + j] = np.clip(b[:, 22 + j], *m.joint(name).range)
    row = dict(
        source="SIMPLE-MP",
        task="can",
        lane="mp_can",
        bulk="mp",
        episode=ep,
        side=1,
        revision=REV,
        instruction="pick up and hold the chips can with the right hand",
        raw=str(raw),
        inputs=list(map(str, files)),
        mp_seed=str(p),
        closure=cl,
        object_start=initial[50:53],
        reference="Own 50 Hz joint pose, foot odometry and source reset. Phase-align the closest certified arm reference corrections (215 or 217), same close_hand and tighten primitive. Transport certified wrist-object geometry for G; no source latent.",
    )
    return row, initial, b, h


def mp_center(m, row, x):
    from mp_can import wrist_trace

    p = Path(row["mp_seed"])
    old = read(p.parent / "profile.json")
    k = old["closure"]
    cl = row["closure"]
    with np.load(p / "frames.npz") as z:
        states = z["qpos"]
    require(digest(states) == read(p / "replay.json")["trace_sha"], "can contact template")
    # Only the 12 states used by placements need to correspond.
    idx = np.clip(np.arange(len(x) - 1) + k - cl, 0, len(states) - 2)
    ref = wrist_trace(m, states[1:][idx])
    q = np.array(row["initial"])
    return placements(states[0], q, cl, ref, wrist_trace(m, x[1:]))[0] - q[50:52]


def loco_build(out, lane, ep):
    from cycle_fixture import configured, spec, cycles
    from sources import initial

    root = ASSETS / "loco_more"
    path = root / "dataset/multi_controller" / lane / "composite" / TASK
    raw = path / f"data/chunk-000/episode_{ep:06}.parquet"
    info = path / "meta/info.json"
    meta = path / "meta/episodes.jsonl"
    origin = {r["name"]: r for r in read(root / "lineage.json")}
    require(
        all(
            sha(f) == origin[str(f.relative_to(root))]["sha256"]
            and LOCO_REV in origin[str(f.relative_to(root))]["url"]
            for f in (raw, info, meta)
        ),
        "Loco provenance",
    )
    src = E / "g1_backend/g1_bridge/recording"
    files = [
        src / "g1_fk.py",
        src / "features.py",
        spec,
        cycles,
        E / "target.xml",
        info,
        meta,
        root / "lineage.json",
        HERE / "tools/fetch_loco_more.py",
    ]
    from tools.training import frozen, check

    pins = frozen(E)
    for f in (files[0], files[1], E / "target.xml"):
        check(f, pins)
    (names,) = [
        ast.literal_eval(a.value)
        for a in ast.parse(files[0].read_text()).body
        if isinstance(a, ast.Assign)
        and any(isinstance(u, ast.Name) and u.id == "STATE43_JOINT_NAMES" for u in a.targets)
    ]
    require(
        set(names) == set(BODY + HAND)
        and read(info)["fps"] == 50
        and read(info)["collection_info"]["schema_version"] in [7, 8, 9],
        "joint order",
    )
    t = pq.read_table(raw)

    def col(key):
        return np.stack(t[key].to_numpy())

    entry = json.loads(meta.read_text().splitlines()[ep])
    require(
        entry["episode_index"] == ep
        and entry["length"] == len(t)
        and entry["tasks"] == ["close the toilet lid, then open it"]
        and np.allclose(col("timestamp"), np.arange(len(t)) / 50),
        "episode alignment",
    )
    state = col("observation.state")
    j = state[:, [names.index(k) for k in BODY]]
    fingers = state[:, [names.index(k) for k in HAND]]
    orient = col("observation.root_orientation")
    orient = orient / np.linalg.norm(orient, axis=1)[:, None]
    require(
        np.max(abs(rot(orient).inv().apply([0, 0, -1]) - col("observation.projected_gravity")))
        < 1e-4,
        "gravity",
    )
    h = (
        col("action.hands")
        if lane != "sonic"
        else np.c_[col("teleop.left_hand_joints"), col("teleop.right_hand_joints")]
    )
    (out / "scene.xml").write_bytes(configured(E / "target.xml"))
    m = model(out)
    q = initial(m, [0.063, 2.56], [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    q[m.joint(HINGE).qposadr[0]] = -1.51844
    pose = np.c_[np.tile(q[:3], (len(t), 1)), orient, j]
    np.savez_compressed(out / "reference.npz", pose=pose, measured=fingers)
    r = np.vstack([pose, pose[-1]])
    r[:, 7:] = gaussian_filter1d(r[:, 7:], 1.6, axis=0)
    b, h = padded(q, r, h)
    return (
        dict(
            source="LocoManiLab",
            task="cycle",
            bulk="loco",
            lane=lane,
            episode=ep,
            revision=LOCO_REV,
            instruction=entry["tasks"][0],
            raw=str(raw),
            inputs=list(map(str, files)),
            side=1,
            reference="Source joint posture, quaternion, recorded hands, stationary root estimate and stable-close hinge. No source latents. G aligns the measured hand to the closest lid surface.",
        ),
        q,
        b,
        h,
    )


def loco_center(m, row, x):
    from sources import LID

    d = mj.MjData(m)
    geoms = np.where(m.geom_bodyid == m.body(LID).id)[0]
    hand = [
        i
        for i in range(m.ngeom)
        if m.body(m.geom_bodyid[i]).name.startswith("right_hand_")
        and (m.geom_contype[i] or m.geom_conaffinity[i])
    ]
    i = m.joint(HINGE).qposadr[0]
    hits = []
    for q in x[65:-35:3]:
        if q[i] > -1.35:
            break
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        for g in hand:
            for h in geoms:
                points = np.zeros(6)
                dist = mj.mj_geomDistance(m, d, g, h, 3.0, points)
                if -0.08 < dist < 2:
                    hits.append((abs(dist), points[3:5] - points[:2]))
    require(hits, "lid projection unavailable")
    return np.median([x[1] for x in sorted(hits, key=lambda x: x[0])[:10]], axis=0)


def build(out, selector):
    code, key = selector.split(":")
    if code == "mp":
        return mp_build(out, int(key.removeprefix("can-")))
    if code == "loco":
        lane, ep = key.split("-")
        return loco_build(out, lane, int(ep))
    require(code == "grail", "unknown adapter")
    from tools.grail_shoulder import build as shoulder

    row, q, b, h = shoulder(out, key, 24)
    row.update(bulk="grail")
    row["inputs"].extend(
        [
            str(HERE / "tools/normalize_campaign.py"),
            str(ASSETS / "bottle_dims.json"),
            str(ASSETS / "bottle_screen.json"),
        ]
    )
    proof = read(ASSETS / "bottle_screen.json")[key]
    require(
        proof["status"] == "ready"
        and proof["source_sha"] == sha(row["grail_data"])
        and proof["raw_sha"] == sha(row["raw"]),
        "normalized geometry",
    )
    return row, q, b, h


def signature(out, row, q, b, h):
    return dict(
        raw_sha=sha(row["raw"]),
        scene_sha=sha(out / "scene.xml"),
        initial_sha=digest(q),
        hand_sha=digest(h),
        body_sha=digest(b),
        adapter_sha=sha(Path(__file__)),
        inputs={str(f): sha(f) for f in row["inputs"]},
    )


def bind(folder, record, files):
    from efficiency import clock
    from tools.expand import history
    from tools import training

    (r,) = record["cases"]
    code = r["bulk"]
    case = folder / "cases" / r["name"]
    job = read(clock()["queue"])["jobs"][clock()["job"]]
    require(
        code == job["code"] and not history(ROOT, {r["raw_sha"]}, ignore=folder),
        "bulk historical duplicate",
    )
    with np.load(case / "input.npz") as z:
        require(
            signature(case, r, z["initial"], z["body"], z["hands"]) == job["signature"],
            "preflight drift",
        )
    dest = folder / "snapshot/sonic-transfer/harness/tools/bulk_sources.py"
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(__file__, dest)
    files.extend([dest, Path(__file__), Path(training.__file__), HERE / "tools/fetch_loco_more.py"])
    baseline = BASES[code]
    require(
        all(sha(baseline / n) == v for n, v in read(baseline / "contract.sha256").items()),
        "bulk parent",
    )
    old = read(baseline / "experiment.json")
    require(
        old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())),
        "bulk runtime or PD",
    )
    files.extend(
        baseline / f
        for f in ("experiment.json", "hashes.json", "contract.sha256", "execution_audit.json")
    )
    record["first_exposure"] = dict(
        scope="local raw SHA256, all historical humano_replay contracts", selected=job["row"]
    )
    record["purpose"].update(
        baseline_paths=[str(baseline)],
        hypothesis="Measure strict conversion yield on new sources via trajectory retargeting.",
        planned_changes=[
            r["reference"],
            "New source and reconstructed reset; use the campaign's common search and time limits.",
        ],
    )
    record["physics"]["acceptance_thresholds"] = old["physics"]["acceptance_thresholds"]
    if code == "mp":
        from sonic_transfer import quality

        require(
            all(
                record["physics"]["acceptance_thresholds"]["can"][k] == v
                for k, v in quality.LIMITS.items()
            ),
            "can limits",
        )
        record["physics"]["acceptance_source_and_hash"][str(HERE / "mp_can.py")] = sha(
            HERE / "mp_can.py"
        )
    if code == "loco":
        anchor = baseline / "cases/loco_sonic-stable"
        require(
            sha(case / "scene.xml")
            == sha(anchor / "scene.xml")
            == read(baseline / "hashes.json")[str(anchor / "scene.xml")],
            "hinge reset",
        )
        r.update(hinge_profile="stable_close", cycle_fine=True)
        save(case / "profile.json", r)
        files.append(anchor / "scene.xml")
