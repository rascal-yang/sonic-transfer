"""Cross-gripper timing diagnostics on certified proxies only. Never grants admission."""

import sys, json, tempfile, os
from pathlib import Path
import numpy as np
import mujoco as mj
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.strict_index import proof, HERE, require, sha, read
from sonic_transfer.common import HAND, indices, digest
from sonic_transfer.source import model
from hiw_intake import measured
from openhlm import source

OUT = HERE / "gripper_audit.json"


def edges(signal):
    a = np.asarray(signal)
    require(a.ndim == 1 and a.size >= 3 and np.isfinite(a).all(), "invalid signal")
    mask = a > 0.5
    t = np.flatnonzero(np.diff(mask)) + 1
    require(not mask[0] and not mask[-1] and len(t) == 2, "ambiguous aperture events")
    return t


def signals(hand, actual, phase, side, gain, delay):
    require(
        side in (0, 1) and gain > 0 and hand.shape == actual.shape == (len(phase), 7), "hand span"
    )
    # Use the prescribed primitive, not an extremum fitted to this rollout.
    direction = np.array([0, 0.7, 0.7, -1, -1.5, -1, -1.5]) * gain * (1 if side == 0 else -1)
    s, e = edges(phase)
    expected = phase.copy()
    require(delay >= 0 and e + 12 + delay < len(phase) and e - s > 60, "opening schedule")
    if delay:
        start = e - 14
        expected[start : start + delay] = phase[start]
        expected[start + delay : e + 12 + delay] = phase[start : e + 12]
    require(
        np.allclose(hand, expected[:, None] * direction, atol=1e-9, rtol=0),
        "unexplained command change",
    )
    command = hand @ direction / (direction @ direction)
    value = actual @ direction / (direction @ direction)
    ce = edges(command)
    ae = edges(value)
    require(np.array_equal(ce, [s, e + delay]), "wrong hand edges")
    return dict(
        measured_source=(np.array([s, e]) + 65).tolist(),
        command=(ce + 65).tolist(),
        executed=(ae + 65).tolist(),
        execution_minus_source_ms=((ae - [s, e]) * 20).tolist(),
        execution_minus_command_ms=((ae - ce) * 20).tolist(),
        closure_fraction_steady_median=float(np.median(value[s + 30 : e - 30])),
        normalized_absolute_error_p95=float(np.percentile(abs(value - phase), 95)),
    )


def geometry(m, x, r, events):
    side = ("left", "right")[r["side"]]
    d = mj.MjData(m)

    def tip(link):
        body = m.body(f"{side}_hand_{link}_link").id
        g = np.flatnonzero(
            (m.geom_bodyid == body) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        require(len(g) == 1, "ambiguous fingertip")
        return int(g[0])

    t = tip("thumb_2")
    tips = [tip("index_1"), tip("middle_1")]
    obj = m.body("payload").id
    track = []
    contact = []
    for i, state in enumerate(x):
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        track.append([mj.mj_geomDistance(m, d, t, k, 0.4, None) for k in tips])
        names = set()
        for ct in d.contact:
            if ct.dist > 0:
                continue
            a, b = m.geom_bodyid[ct.geom]
            if b == obj:
                a, b = b, a
            if a == obj:
                name = m.body(int(b)).name
                if name.startswith(side + "_hand_"):
                    names.add(name.split("_")[2])
        if "thumb" in names and names & {"index", "middle"}:
            contact.append(i)
    gaps = 1000 * np.array(track)
    require(contact and np.isfinite(gaps).all() and gaps.max() < 400, "geometry")
    s, e = events["measured_source"]
    a, b = events["executed"]
    held = np.isin(np.arange(len(x)), contact)
    release = contact[-1]
    report = dict(
        opposed_first_last=[contact[0], release],
        opposed_minus_source_ms=[(contact[0] - s) * 20, (release - e) * 20],
        opposed_steady_ticks=int(held[s + 30 : e - 30].sum()),
        steady_ticks=e - s - 60,
        late_opposed_ticks=int(held[b + 10 :].sum()),
        distal_gap_mm_thumb_to_index_middle={
            key: np.median(gaps[l:h], axis=0).tolist()
            for key, l, h in (
                ("open", s - 60, s - 25),
                ("steady", s + 30, e - 30),
                ("released", b + 30, b + 65),
            )
        },
    )
    if r["lane"] == "hiw_stereo":
        j = m.joint("payload_free").qposadr[0]
        v = x[e - 19 : e + 1, j : j + 3]
        margin = r["bin_radius"] - np.linalg.norm(v[:, :2] - r["bin_xy"], axis=1)
        report.update(
            min_center_margin_m=float(margin.min()),
            opposed_over_bin=int(
                (held[e - 19 : e + 1] & (margin > 0) & (v[:, 2] > r["bin_height"])).sum()
            ),
        )
    return report


def audit(item):
    p = Path(item["path"])
    c = p.parent
    r = read(c / "profile.json")
    verify = proof(item)
    pins = read(c.parents[1] / "hashes.json")
    for f in (c / "profile.json", c / "scene.xml", c / "input.npz", Path(r["raw"])):
        require(sha(f) == pins[str(f)], "record drift " + str(f))
    cert = read(p / "replay.json")
    require(
        r["proxy"]
        and item["proxy"]
        and item["split"] == "review"
        and item["review"]["training_allowed"] is False
        and item["sha"] == sha(r["raw"])
        and cert["certified"]
        and cert["exact"]
        and all(cert["matched"].values())
        and cert["integration_sha"] == item["integration"],
        "proxy certification",
    )
    if r["lane"] == "hiw_stereo":
        _, _, phase, _, cal, _, _, files = measured()
        require(
            r["aperture_calibration"] == cal and all(sha(f) == pins[str(f)] for f in files),
            "HIW calibration",
        )
    else:
        src, _, phase = source(r["episode"])
        require(
            r["lane"] == "openhlm"
            and src["raw"] == r["raw"]
            and src["closed_width_normalized"] == r["closed_width_normalized"],
            "HLM identity",
        )
    with np.load(p / "frames.npz") as z, np.load(p / "commands.npz") as cmd:
        x = z["qpos"]
        h = cmd["hands"]
    root = Path(item["root"])
    parquet = root / item["dataset"] / f"data/chunk-000/episode_{item['episode']:06}.parquet"
    require(
        sha(parquet) == read(root / "verification.json")["files"][str(parquet.relative_to(root))],
        "parquet pin",
    )
    state = np.stack(pq.read_table(parquet, columns=["sim.qpos"])["sim.qpos"].to_numpy())
    require(
        len(x) == len(phase) + 101
        and np.array_equal(x[:-1], state[:, : x.shape[1]])
        and digest(x) == cert["trace_sha"]
        and digest(h) == cert["hand_sha"] == r["hand_sha"],
        "replay trace",
    )
    m = model(c)
    n = slice(65, 65 + len(phase))
    k = slice(r["side"] * 7, r["side"] * 7 + 7)
    e = signals(
        h[n, k],
        x[n, indices(m, HAND)[k]],
        phase,
        r["side"],
        r["closure_gain"],
        r.get("release_delay", 0),
    )
    require(e["measured_source"] == [65 + r["closure"], 65 + r["release"]], "source clock")
    g = geometry(m, x, r, e)
    if r["lane"] == "hiw_stereo":
        carry = item["review"]["carry"]
        require(
            carry["opposed_over_bin_final_20"] == g["opposed_over_bin"]
            and carry["last_opposed"] == g["opposed_first_last"][1],
            "carry disagreement",
        )
    return dict(
        source=item["source"],
        variant=item["source_id"],
        integration=item["integration"],
        experiment=item["experiment_id"],
        trial=p.name,
        proof=verify,
        signals=e,
        geometry=g,
        training_allowed=False,
    )


def summary():
    paths = [
        "review_catalog.json",
        "tools/gripper_audit.py",
        "openhlm.py",
        "hiw_intake.py",
        "tools/hiw_pose.py",
    ]
    signatures = lambda: {k: sha(HERE / k) for k in paths}
    sig = signatures()
    catalog = read(HERE / "review_catalog.json")
    rows = [
        audit(i)
        for i in catalog["new"] + catalog["duplicates"]
        if i["source_lane"] in ("hiw_stereo", "openhlm")
    ]
    require(
        {v["source"] for v in rows} == {"HIW-500", "OpenHLM"} and sig == signatures(),
        "review changes",
    )
    return dict(sha256=sig, control_hz=50, physics_steps=0, training_allowed=False, rows=rows)


if __name__ == "__main__":
    data = summary()
    if sys.argv[1:] == ["--check"]:
        require(read(OUT) == data, "stale report")
    else:
        require(len(sys.argv) == 1, "unexpected arguments")
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            p = Path(temp) / OUT.name
            p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            os.replace(p, OUT)
    for a in data["rows"]:
        print(
            a["variant"],
            a["signals"]["execution_minus_source_ms"],
            a["geometry"]["opposed_minus_source_ms"],
            a["geometry"].get("opposed_over_bin"),
        )
