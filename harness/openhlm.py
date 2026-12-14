"""OpenHLM HLM-12 full teleop. Opt-in proxy only, no observed Dex3 joints."""

from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq

from adapters import F, feet, landmarks, prepare, initial, scene, model, padded, vec
from sonic_transfer.common import ROOT, R, HAND, BODY, sha, read, require, norm, rot, yaw, indices

STORE = F / "openhlm"
SPEC = (
    ROOT
    / "experiments/2026-12/13/20261213_1158_external_sonic10_transfer/adapters/convert_g1_data_to_lerobot.py"
)
REV = "fe7f13138d0a22a2a2b06b775e4effef9eb54903"
TASK = "Walk forward to the table, put the red can on the orange mouse pad with the right hand, turn around and walk back."
DIGESTS = {
    1: "386eceacc0afb4aa7f930b3419e86600e5d63457ea70cfd1be261a6b9a10264d",
    32: "c2c0dfd93ced38d8949d7670fffef88553563998f268b549f99125cb4f9226ed",
    36: "4526cb3e1e0c9edf1c404135b814e0a6bb6e060d577eb94885b24785fe1ecee4",
}


def source(ep):
    raw = STORE / f"episode_{ep:06}.parquet"
    repo = read(STORE / "info.json")
    key = f"g1_HLM-12_full_teleop/data/chunk-000/{raw.name}"
    files = [STORE / f"full_{k}" for k in ["info.json", "tasks.jsonl", "episodes.jsonl"]] + [
        STORE / "info.json",
        SPEC,
    ]
    require(
        repo["sha"] == REV
        and repo["id"] == "OpenHLM/OpenHLM-data"
        and key in [r["rfilename"] for r in repo["siblings"]]
        and sha(raw) == DIGESTS[ep]
        and sha(SPEC) == "ec1aa5909afc0ee7833ba97b471f20b1439aa5bf50dbe16a7a5125bddf521648",
        "input drift",
    )
    meta = read(files[0])
    info = json.loads(files[2].read_text().splitlines()[ep])
    task = json.loads(files[1].read_text().splitlines()[0])
    tab = pq.read_table(
        raw, columns=["frame_index", "episode_index", "timestamp", "task_index", "state", "actions"]
    )
    col = lambda k: np.stack(tab[k].to_numpy())
    n = len(tab)
    require(
        meta["fps"] == 30
        and info == {"episode_index": ep, "tasks": [TASK], "length": n}
        and task == {"task_index": 0, "task": TASK}
        and (col("task_index") == 0).all()
        and np.array_equal(col("frame_index"), np.arange(n))
        and (col("episode_index") == ep).all()
        and np.max(abs(col("timestamp") - np.arange(n) / 30)) < 1e-5,
        "HLM-12 task and clock",
    )
    s = col("state").astype(float)
    a = col("actions")
    require(
        s.shape == a.shape == (n, 34)
        and np.isfinite(s).all()
        and np.isfinite(a).all()
        and np.all(a[:, 7] == 1)
        and np.isin(a[:, 15], [0, 1]).all(),
        "shape or task",
    )
    grid = np.arange((n - 1) * 5 // 3 + 1) * 0.6
    # Published nominal time base. Roll / pitch / filtered yaw velocity followed by reordered G1 joints.
    y = np.r_[0, np.cumsum(s[1:, 33]) / 30]
    x = np.c_[s[:, 31:33], y, s[:, 16:31], s[:, :7], s[:, 8:15]]
    interp = lambda vals: np.interp(grid, np.arange(n), vals)
    z = np.array([interp(v) for v in x.T]).T
    m = mj.MjModel.from_xml_path(str(R))
    pose = feet(m, z[:, 3:], z[:, :3])
    issue = a[np.floor(grid).astype(int), 15]
    gap = interp(s[:, 15])
    close, release = np.flatnonzero(np.diff(issue)) + 1
    mid = np.median(gap[close + 40 : release - 30])
    require(
        0.35 < mid < 0.7
        and np.min(gap[: close - 10]) > 0.95
        and np.min(gap[release + 35 :]) > 0.95
        and np.max(abs(gap[close + 40 : release - 30] - mid)) < 0.05,
        "aperture plateau",
    )
    wrap = np.clip((1 - gap) / (1 - mid), 0, 1)
    edges = np.flatnonzero(np.diff((wrap > 0.5).astype(int))) + 1
    require(len(edges) == 2 and np.max(abs(edges - [close, release])) < 30, "action timing")
    return (
        dict(
            raw=str(raw),
            inputs=list(map(str, files)),
            source_key=key,
            episode=ep,
            closure=int(edges[0]),
            release=int(edges[1]),
            command_edges=[int(close), int(release)],
            closed_width_normalized=float(mid),
        ),
        pose,
        wrap,
    )


def grasp(m, r, wrap, gain=0.78):
    h = np.zeros((len(r), 14))
    h[:, 7:] = wrap[:, None] * np.array([0, -0.7, -0.7, 1, 1.5, 1, 1.5]) * gain
    lo, hi = np.array([m.joint(k).range for k in HAND]).T
    require((h >= lo).all() and (h <= hi).all(), "Dex3 bounds")
    pts = landmarks(m, r, h)[:, 1]
    center = (pts[:, 1:3].mean(1) + pts[:, 3]) * 0.5
    return h, center, pts


if __name__ == "__main__":
    for ep in DIGESTS:
        row, r, w = source(ep)
        h, p, d = grasp(mj.MjModel.from_xml_path(str(R)), r, w)
        print(ep, row["closure"], row["release"], row["command_edges"])
        j = np.unique(
            np.r_[
                np.arange(0, len(r), 150),
                row["closure"] + np.arange(-20, 31, 10),
                row["release"] + np.arange(-20, 21, 10),
                len(r) - 1,
            ]
        )
        print(np.round(np.c_[j, r[j, :3], yaw(r[j, 3:7]), p[j], w[j]], 3))

RADIUS = 0.027
HALF = 0.072
TOP = 0.746
PAD = np.array([0.125, 0.105])
HEIGHT = 0.004


def layout(m, r, wrap, row):
    h, p, d = grasp(m, r, wrap)
    k, j = row["closure"], row["release"]
    # Source grippers reach farther than Dex3. Locate two separate support surfaces by reach, in the two local facing directions.
    pickup = np.median(p[k - 4 : k + 10, :2], axis=0)
    release = np.median(p[j - 10 : j, :2], axis=0)
    pickup[0] = max(pickup[0], r[k, 0] + 0.34)
    release[1] = max(release[1], r[j, 1] + 0.345)
    require(np.linalg.norm(pickup - release) > 0.22, "overlapping transfer")
    return h, pickup, release


def build(out, ep, registered=False):
    row, r, w = source(ep)
    h, pos, pad = layout(scene(out, {}), r, w, row)
    if registered:
        shift = register(ep)
        pos += shift
        pad += shift
        row.update(registered=True, registration=shift)
    xml = ET.parse(out / "scene.xml")
    root = xml.findall("worldbody")[-1]

    def box(name, xy, z, sz, color):
        node = ET.SubElement(root, "body", name=name, pos=vec(np.r_[xy, z]))
        ET.SubElement(
            node, "geom", name=name, type="box", size=vec(sz), rgba=color, friction="1 .005 .0001"
        )

    # End the white table just before the second table's near edge.
    high = pad[1] - 0.13
    low = pos[1] - 0.56
    require(high - pos[1] > 0.09, "table extents")
    box(
        "white_table",
        [pos[0] + 0.18, (low + high) / 2],
        TOP - 0.02,
        [0.30, (high - low) / 2, 0.02],
        ".88 .88 .87 1",
    )
    box("black_table", pad + [0, 0.15], TOP - 0.02, [0.45, 0.28, 0.02], ".16 .17 .17 1")
    box("orange_pad", pad, TOP + HEIGHT / 2, [*PAD, HEIGHT / 2], "1 .34 .05 1")
    xyz = np.r_[pos, TOP + HALF + 0.0002]
    obj = ET.SubElement(root, "body", name="payload", pos=vec(xyz))
    ET.SubElement(obj, "freejoint", name="payload_free")
    ET.SubElement(
        obj,
        "geom",
        name="can",
        type="cylinder",
        size=vec([RADIUS, HALF]),
        mass=".08",
        friction=".8 .05 .005",
        condim="4",
        rgba=".87 .06 .04 1",
    )
    xml.write(out / "scene.xml")
    m = model(out)
    q = initial(m, [0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    ref, h = prepare(out, r, h, np.empty((0, 14)), {})
    body, h = padded(q, ref, h)
    row.update(
        source="OpenHLM",
        task="redcan",
        lane="openhlm",
        instruction=TASK,
        revision=REV,
        proxy=True,
        side=1,
        target="payload",
        object_start=xyz,
        pad_xy=pad,
        pad_half=PAD,
        closure_gain=0.78,
        hand_interface="Normalize measured right CTAG2F90-D opening between 1 and observed closed plateau, map to right Dex3 mirror of HIW wrap. Left remains open. No measured Dex3 joints.",
        reference="Full HLM-12 measured 29 joints + roll, pitch, filtered yaw rate at nominal 30Hz, interpolate states to 50 Hz, stance foot odometry. Two proxy tabletops based on event poses and RGB, no depth calibration. No source latents.",
        prediction="Test whether a real right-gripper transfer survives a Dex3 wrap, intervening turn and walking return. Check unintended tabletop strike, can tilt, carried opposition, release and path.",
    )
    return row, q, body, h


def score(row, x, q, opp, right, left, support):
    c, j = [65 + row[k] for k in ("closure", "release")]
    angle = np.arccos(np.clip(rot(q[:, 3:7]).as_matrix()[:, 2, 2], -1, 1))
    v = q[:, :3]
    t = np.arange(len(x))
    err = abs(v[:, :2] - row["pad_xy"])
    lift = v[:, 2] - TOP - HALF
    travel = norm(v[:, :2] - v[0, :2])
    # Require full footprint of the tilted can to lie within the orange pad.
    margin = np.min(PAD - err, axis=1) - RADIUS - HALF * np.sin(angle)
    contact = np.flatnonzero(opp)
    over = opp & (margin > 0) & (t >= j - 40) & (t <= j + 15)
    held = opp & (lift > 0.045) & (t >= c - 30) & (t < j + 15)
    carried = held & (travel > 0.12)
    start = x[0, :2]
    reach = norm(x[:, :2] - start)
    home = reach[-1]
    walkback = norm(x[-1, :2] - x[j, :2])
    turn = abs(np.angle(np.exp(1j * (yaw(x[-1, 3:7]) - yaw(x[c, 3:7])))))
    warnings = []
    first = int(contact[0]) if len(contact) else -1
    last = int(contact[-1]) if len(contact) else -1
    if (
        max(margin[:65]) >= 0
        or abs(lift[:65]).max() > 0.003
        or travel[:65].max() > 0.003
        or right[:65].any()
        or left.any()
    ):
        warnings.append("unintended_contact_or_reset")
    if not (c - 35 <= first <= c + 55 and held.sum() >= 25 and carried.sum() >= 8):
        warnings.append("no_timed_right_grasp_and_transport")
    if not (j - 35 <= last <= j + 20 and over.sum() >= 5 and not right[j + 45 :].any()):
        warnings.append("not_released_over_pad")
    if not (
        margin[-50:].min() > 0
        and support[-50:].sum() >= 45
        and support[-1]
        and abs(lift[-50:] - HEIGHT).max() < 0.005
        and angle[-50:].max() < 0.15
        and np.ptp(v[-50:], axis=0).max() < 0.01
    ):
        warnings.append("not_stable_on_pad")
    if not (
        reach[c] > 0.72
        and walkback > 0.6
        and home < 0.6
        and turn > 2.35
        and np.dot(x[c, :2] - start, x[-1, :2] - x[j, :2]) < 0
    ):
        warnings.append("approach_turn_or_return")
    return dict(
        warnings=warnings,
        first=first,
        last=last,
        opposed=int(opp.sum()),
        left_ticks=int(left.sum()),
        held=int(held.sum()),
        carried=int(carried.sum()),
        over=int(over.sum()),
        support=int(support[-50:].sum()),
        pad_margin_m=float(margin[-50:].min()),
        max_lift_m=float(max(lift)),
        final_tilt=float(angle[-1]),
        peak_tilt=float(max(angle)),
        approach=float(reach[c]),
        turn=float(turn),
        return_distance=float(walkback),
        home_error=float(home),
        end_xy=v[-1, :2].tolist(),
    )


def evaluate(m, row, a, x, sides):
    i = m.joint("payload_free").qposadr[0]
    f = np.array(sides).reshape(-1, 4, 6) > 0.1
    opposed = (f[:, :, 2] & f[:, :, 3:5].any(2)).any(1)
    audit = score(
        row, x, x[:, i : i + 7], opposed, f[:, :, 1].any(1), f[:, :, 0].any(1), f[:, :, 5].any(1)
    )
    c, j = row["closure"] + 65, row["release"] + 65
    route = [
        c,
        c + 50,
        (c + j) // 2,
        j - 100,
        j - 40,
        j - 10,
        j,
        j + 10,
        j + 40,
        len(x) - 150,
        len(x) - 1,
    ]
    a["can_diagnostics"] = [
        dict(
            tick=int(t),
            root=x[t, :3].tolist(),
            can=x[t, i : i + 3].tolist(),
            axis=rot(x[t, i + 3 : i + 7]).as_matrix()[:, 2].tolist(),
            tilt=float(np.arccos(np.clip(rot(x[t, i + 3 : i + 7]).as_matrix()[2, 2], -1, 1))),
            pad=bool(f[t, :, 5].any()),
        )
        for t in route
    ]
    if "pad_gain" in row:
        # Split the existing combined release gate for diagnosis only.
        late = np.flatnonzero(f[j + 45 :, :, 1].any(1)) + j + 45
        audit["release_check"] = dict(
            last_opposition_in_window=j - 35 <= audit["last"] <= j + 20,
            sustained_over_pad=audit["over"] >= 5,
            late_right_ticks=len(late),
            first_late_tick=int(late[0]) if len(late) else None,
        )
    a.update(redcan=audit, max_lift=audit["max_lift_m"], end=audit["pad_margin_m"])
    return bool(not audit["warnings"] and a["end_speed"] <= 0.25)


def freeze(folder, record, files):
    base = ROOT / "experiments/2026-12/14/20261214_0246_humano_replay"
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "Dojo interface baseline")
    old = read(base / "experiment.json")
    require(
        all(row.get("lane") == "openhlm" and row["proxy"] for row in record["cases"])
        and old["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"]
        and old["control"] == record["control"]
        and old["budget"] == record["budget"],
        "proxy pairing",
    )
    files.extend(base / k for k in ("experiment.json", "contract.sha256", "hashes.json"))
    record["purpose"].update(
        baseline_paths=[str(base)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            "New task and source coverage only. Reconstruct local tables and red can, map right gripper aperture, check transport, deposit and return. Same mode0 and controller, no planner or source latent. Only can XY on retries."
        ],
        known_confounders=[
            "Estimated source odometry and table locations, can size and dynamics, no source Dex3 measurements, different gripper and palm reach. Review only regardless of physical outcome."
        ],
    )
    record["physics"]["acceptance_source_and_hash"][str(Path(__file__).resolve())] = sha(__file__)
    record["physics"]["acceptance_thresholds"]["redcan"] = (
        "openhlm.score. Right thumb with index or middle >.1N same substep, first -35..55 ticks from closure, lift >.045 for >=25 ticks including 8 displaced >.12 m, over pad for >=5 ticks at release, last opposition -35..20, no left hand or late right contacts. Stable upright on pad last 50 ticks, >=45 supported including final, tilt <.15 rad, footprint inside, height error <.005 and drift per axis <.01. Approach >.72, turn >2.35 rad from pickup to end, return >.6 toward start, home <.6 m. Standard motion and speed gates, no Dex3 reference. Review only."
    )
    record["metrics"].update(
        endpoint_error_definition="Minimum signed footprint margin on pad and pelvis return error in m, support, tilt, carry and phase evidence. Reference 30 to 50 Hz from nominal frames."
    )


INTERRUPTED = ROOT / "experiments/2026-12/14/20261214_0255_humano_replay"


def recover(folder, record, files):
    prior = INTERRUPTED
    meta = read(prior / "experiment.json")
    hashes = read(prior / "hashes.json")
    for k, h in read(prior / "contract.sha256").items():
        require(sha(prior / k) == h, "parent drift")
    files.extend(
        prior / k
        for k in [
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "technical_error.json",
            "physics.json",
        ]
    )
    require(
        sha(prior / "physics.json") == hashes[str(prior / "physics.json")]
        and meta["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(meta[k] == record[k] for k in ("control", "budget"))
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
        "HLM pairing",
    )
    for r in record["cases"]:
        case = folder / "cases" / r["name"]
        old = prior / "cases" / case.name
        for k in ["reference.npz", "input.npz", "scene.xml", "profile.json"]:
            require(sha(old / k) == hashes[str(old / k)], "frozen parent " + k)
            if k != "profile.json":
                require(sha(case / k) == sha(old / k), "same inputs " + k)
            files.append(old / k)
        require(
            read(folder / "physics.json")[case.name] == read(prior / "physics.json")[case.name],
            "physics drift",
        )
        files.extend(old.glob("try*/result.json"))
    files.append(STORE / "chunk.json")
    record["purpose"].update(
        baseline_paths=[str(prior)],
        planned_changes=[
            "Recovery from terminated parent under identical controls, scene, acceptance and budget per source. Include compact release, pelvis and table contact diagnostics. Require integration, command and force hash match for every completed overlapping attempt. Cases scheduled separately."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = "openhlm.py and runner.proposals"


def verify_resume(row, a, k):
    prev = INTERRUPTED / "cases" / row["name"] / f"try{k:02}" / "result.json"
    if prev.exists():
        prior = read(prev)
        keys = [
            "motor_sha",
            "initial_sha",
            "trace_sha",
            "token_sha",
            "hand_sha",
            "force_sha",
            "integration_sha",
            "redcan",
            "physical",
            "quality",
            "metrics",
            "flags",
        ]
        require(all(a[n] == prior[n] for n in keys), "HLM changed on resumed case")


BASE = ROOT / "experiments/2026-12/14/20261214_0257_humano_replay"


def register(ep):
    case = BASE / "cases" / f"openhlm_redcan-{ep}"
    shift = read(case / "placement.json")["offsets"][1]
    return np.array(shift)


def match(folder, record, files):
    base = BASE
    meta = read(base / "experiment.json")
    hashes = read(base / "hashes.json")
    for k, h in read(base / "contract.sha256").items():
        require(sha(base / k) == h, "registration baseline")
    files.extend(
        base / k
        for k in [
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        ]
    )
    require(
        sha(base / "physics.json") == hashes[str(base / "physics.json")]
        and read(base / "execution_audit.json")["passed"]
        and meta["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"]
        and all(meta[k] == record[k] for k in ("control", "budget"))
        and meta["runtime"]["model_hashes"] == record["runtime"]["model_hashes"],
        "paired registration",
    )
    for row in record["cases"]:
        ep = row["episode"]
        c = folder / "cases" / row["name"]
        old = base / "cases" / f"openhlm_redcan-{ep}"
        files.extend(old / k for k in ("placement.json", "try00/result.json", "done.json"))
        for k in ["reference.npz", "input.npz", "scene.xml", "profile.json"]:
            require(sha(old / k) == hashes[str(old / k)], "frozen parent " + k)
            files.append(old / k)
        x, y = model(old), model(c)
        shift = register(ep)
        require(
            sha(c / "reference.npz") == sha(old / "reference.npz")
            and read(folder / "physics.json")[c.name] == read(base / "physics.json")[old.name],
            "scene physics",
        )
        with np.load(c / "input.npz") as a, np.load(old / "input.npz") as b:
            q = b["initial"]
            q[x.joint("payload_free").qposadr[0] :][:2] += shift
            require(
                np.array_equal(q, a["initial"])
                and np.array_equal(a["hands"], b["hands"])
                and np.array_equal(a["body"], b["body"]),
                "initial and teleop inputs",
            )
        for name in ("payload", "white_table", "black_table", "orange_pad"):
            require(
                np.allclose(y.body(name).pos - x.body(name).pos, np.r_[shift, 0], atol=1e-12),
                "rigid reset",
            )
    record["purpose"].update(
        baseline_paths=[str(base)],
        planned_changes=[
            "Only initial XY registration of the whole rigid setup. Translate both tables, orange pad and can together by the direct measured hand projection from prior trial. G still only moves can in each replay. Record release axes and environment strikes. Same acceptance, observed posture, aperture and controls."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = "openhlm.register and runner.proposals"
