"""Align GRAIL bottle XY using the same per-link contact registration as Dojo O03."""

from marker_contact import DAY, fit, sites
from pathlib import Path
import numpy as np
import mujoco as mj
from sonic_transfer.common import read, require, digest, sha, save
from sonic_transfer.source import model
import json, shutil

ROOT = DAY / "20261214_0425_humano_replay"
SEEDS = {
    "beer_9": ROOT / "cases/grail_beer_9__002-transfer/try03",
    "bottled_water_2": DAY
    / "20261214_0436_humano_replay/cases/grail_bottled_water_2__003-edge/try01",
}


def seed(key):
    family, ep = key.split("__")
    require(len(ep) == 3 and ep.isdecimal() and family in SEEDS, "unverified bottle family")
    return SEEDS[family]


def build(out, key):
    template_path = seed(key)
    p = ROOT / "cases" / f"grail_{key}-transfer"
    old = read(p / "profile.json")
    require(
        old["source_key"] == key
        and old["task"] == "bottle"
        and read(p / "done.json")["reason"] == "exhausted",
        "failed bottle only",
    )
    for f in ("scene.xml", "reference.npz"):
        shutil.copyfile(p / f, out / f)
    old.update(
        surface_parent=str(p),
        surface_seed=str(template_path),
        prediction="Actual opposing finger contact points from the same bottle mesh may predict a stable grasp at a new XY.",
    )
    old["reference"] += (
        " Same offline GRAIL pose and hand commands. Replay from scratch, register local finger surface points and search only XY."
    )
    with np.load(p / "input.npz") as z:
        return old, z["initial"], z["body"], z["hands"]


def template(path):
    c = path.parent
    m = model(c)
    d = mj.MjData(m)
    start = read(c / "profile.json")["closure"] + 65
    with np.load(path / "frames.npz") as z:
        x = z["qpos"]
    cert = read(path / "replay.json")
    require(
        cert["certified"]
        and cert["exact"]
        and all(cert["matched"].values())
        and digest(x) == cert["trace_sha"],
        "bottle template trace",
    )
    i = m.joint("payload_free").qposadr[0]
    xy = x[0, i : i + 2]
    rows = []
    counts = {}
    for t in range(-8, 56):
        d.qpos[:] = x[start + t]
        mj.mj_fwdPosition(m, d)
        by = {}
        for ct in d.contact:
            if ct.dist > 0:
                continue
            u, v = m.geom_bodyid[ct.geom]
            if m.body(v).name == "payload":
                u, v = v, u
            name = m.body(v).name
            if m.body(u).name == "payload" and name.startswith("right_hand_"):
                by.setdefault(name, []).append(ct.pos.copy())
        for name, pts in by.items():
            if counts.get(name, 0) >= 12:
                continue
            counts[name] = counts.get(name, 0) + 1
            pos = np.mean(pts, axis=0)
            j = m.body(name).id
            local = d.xmat[j].reshape(3, 3).T @ (pos - d.xpos[j])
            rows.append(dict(tick=t, link=name, local=local, point=pos))
    require(
        any("thumb" in k for k in counts) and any("index" in k or "middle" in k for k in counts),
        "no opposed digits",
    )
    return dict(seed=c.name, initial_xy=xy, points=rows)


def project(case, m, row, x, result):
    p = Path(row["surface_parent"])
    direct = read(p / "try00/result.json")
    require(
        all(
            result[k] == direct[k]
            for k in (
                "initial_sha",
                "integration_sha",
                "trace_sha",
                "token_sha",
                "hand_sha",
                "motor_sha",
                "force_sha",
                "steps",
            )
        ),
        "different direct tape",
    )

    tmpl = template(seed(row["source_key"]))
    fits = [fit(m, x, 65 + row["closure"], tmpl)]
    offsets = sites(fits, np.array(row["object_start"][:2]))
    save(
        case / "contact_fit.json",
        dict(template=tmpl, fits=fits, offsets=offsets, trace=result["trace_sha"]),
    )
    return offsets


def freeze(folder, record, files):
    rows = record["cases"]
    root = ROOT
    seeds = {seed(r["source_key"]) for r in rows}
    old = read(root / "experiment.json")
    require(
        old["runtime"] == record["runtime"]
        and old["control"]["stage_interfaces"][1:] == record["control"]["stage_interfaces"][1:]
        and old["budget"] == record["budget"]
        and old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and old["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())),
        "setup drift",
    )
    for b in [root, *(t.parents[2] for t in seeds)]:
        require(
            read(b / "execution_audit.json")["passed"]
            and all(sha(b / k) == v for k, v in read(b / "contract.sha256").items()),
            "prior contract",
        )
        files.extend(
            b / k
            for k in ("experiment.json", "contract.sha256", "execution_audit.json", "hashes.json")
        )
    for t in seeds:
        template(t)
        require(
            read(t.parent / "done.json")["selected"] == t.name
            and read(t / "result.json")["integration_sha"]
            == read(t / "replay.json")["integration_sha"],
            "unverified template",
        )
        files.extend([t.parent / "done.json", t / "result.json"])
        pins = read(t.parents[2] / "hashes.json")
        for f in [t.parent / "scene.xml", t.parent / "profile.json"]:
            require(sha(f) == pins[str(f)], "template input drift")
            files.append(f)
        files.extend([t / "replay.json", t / "frames.npz"])
    pins = read(root / "hashes.json")
    for r in rows:
        p = Path(r["surface_parent"])
        c = folder / "cases" / r["name"]
        for f in [
            root / "physics.json",
            *(p / k for k in ("scene.xml", "reference.npz", "profile.json", "input.npz")),
        ]:
            require(sha(f) == pins[str(f)], "prior input drift")
            files.append(f)
        t = seed(r["source_key"])
        require(
            str(t) == r["surface_seed"]
            and p == root / "cases" / ("grail_" + r["source_key"] + "-transfer"),
            "parent mismatch",
        )
        src = Path(read(t.parent / "profile.json")["grail_data"])
        require(sha(src) == read(t.parents[2] / "hashes.json")[str(src)], "seed mesh drift")
        files.append(src)
        with np.load(src) as a, np.load(r["grail_data"]) as b:
            require(
                a["vertices"].shape == b["vertices"].shape
                and np.allclose(a["vertices"], b["vertices"], rtol=0, atol=1e-12),
                "different local bottle meshes",
            )
        previous = read(p / "profile.json")
        actual = read(c / "profile.json")
        require(
            all(
                v == actual[k]
                for k, v in previous.items()
                if k not in ("reference", "prediction", "name", "planning_s", "surface_parent")
            )
            and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name]
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz"))
            and read(root / "execution_audit.json")["cases"][p.name] == read(p / "done.json"),
            "not paired",
        )
        files.extend([p / "done.json", p / "placement.json", p / "try00/result.json"])
    record["control"] = old["control"]
    record["metrics"] = old["metrics"]

    record["purpose"].update(
        baseline_paths=[str(root)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            "Only G XY prediction changes. Recreate each failed direct mode0 tape and check hashes. Transfer first 12 contacts per right finger link within closure [-8,55] from surface_seed. Same bottle vertices, mean of per-link median shifts from seed grasp. Try center and twelve 1cm lattice neighbors, unchanged Z, orientation, commands, timing and acceptance. Extra search budget, no sample efficiency comparison."
        ],
    )
    record["purpose"]["known_confounders"].append(
        "Water template provides early contact geometry only. Its final angle and height are not strict training evidence. Differences in initial heading and table height remain."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "grail_contact.py with marker_contact.fit and sites. Offline pose reference, no source tokens."
    )
