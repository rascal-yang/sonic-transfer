"""Reconstruct the episode-0 curl80 policy from measured, timestamped task events."""

from pathlib import Path
import tempfile
import numpy as np
import pyarrow.parquet as pq
from external import transfer, trash_path
from sonic_transfer.common import require, sha, save, read, digest
from sonic_transfer.source import model
from mobile import targets, config

BASE = "20261213_2255_humano_replay/cases/bag_curl80"
HERE = Path(__file__).resolve().parent


def source_change(ep):
    return dict(
        parent=BASE,
        factor="source",
        value=ep,
        description="New source episode and its inferred scene. Repeat curl80 anchored to source events. Squat 0.4 and late 0.12 by teleop closure, V2 gain 1.15 from 24 frames before turn to start of deposit, left index and middle 80% over actual WBC grip. Same G, proxy geometry, PD and gates. Not paired across demos.",
        prediction="Single left grasp and clear terminal knee FK may improve bin alignment. Check starting hand/hip collision and wrist-relative slippage; unmeasured bag compliance.",
    )


def schedule(row, h):
    table = pq.read_table(
        row["raw"], columns=["task_index", "frame_index", "episode_index", "timestamp"]
    )
    phases = np.array(table["task_index"])
    change = np.flatnonzero(np.diff(phases)) + 1
    require(
        phases[np.r_[0, change]].tolist() == list(range(5))
        and (np.array(table["episode_index"]) == row["episode"]).all()
        and np.array_equal(table["frame_index"], np.arange(len(table)))
        and np.allclose(table["timestamp"], np.arange(len(table)) / 50),
        "source phase or clock",
    )
    edges = np.flatnonzero(np.diff(abs(h[65:-35, 3]) > 0.4)) + 66
    require(
        len(edges) == 4 and np.max(abs(edges[1:3] - 66 - np.array(row["teleop_edges"]))) < 20,
        "ambiguous WBC transition",
    )
    opening, close, release, end = map(int, edges)
    k = row["closure"] + 65
    start, stop = int(change[1]) + 65 - 24, int(change[3]) + 65
    require(
        65 < opening < k - 111 < close < start < stop < release < end < len(h) - 35
        and phases[close - 65] == 1
        and phases[release - 65] == 4,
        "phase order",
    )
    return dict(
        phase_starts=(change + 65).tolist(),
        opening=opening,
        close=close,
        release=release,
        final_close=end,
        anchor=k,
        start=start,
        stop=stop,
    )


def recipe(out, ep):
    from bag import transform

    row, q, b, h = transfer(out, "trash_wbc", episode=ep)
    timing = schedule(row, h)
    m = model(out)
    x, _ = transform(m, b, h, row, dict(factor="squat", value=0.4))
    x, _ = transform(m, x, h, row, dict(factor="dip", value=0.12))
    u = h.copy()
    l, r = timing["close"], timing["release"]
    u[l:r, 3:7] *= 0.8
    cfg = dict(config(1.15), start=timing["start"], stop=timing["stop"], full=True, bend=0.18)
    row.update(
        events=timing,
        mobile=cfg,
        local_sha=digest(targets(m, x)),
        hand_interface=row["hand_interface"]
        + f"; left index and middle only ticks {l}..{r - 1} scaled by 0.8",
    )
    row["reference_change"] = dict(
        max_abs_rad=np.max(abs(x[:, 7:] - b[:, 7:]), axis=0), hand_delta_peak_rad=abs(u - h).max()
    )
    return row, q, x, u


def build(out, ep):
    from bag import probe

    p = trash_path(ep)
    manifest = p.with_suffix(".json")
    src = read(manifest)
    screen = HERE / "trash_screen.json"
    pick = next(s for s in read(screen) if s["ep"] == ep)
    require(
        pick["status"] == "ready" and sha(p) == pick["sha"] == src["sha256"], "source screening"
    )
    row, q, x, u = recipe(out, ep)
    require(
        src["url"]
        == f"https://huggingface.co/datasets/mncai/G1_Dex3_Trash_LocoManipulation/resolve/{row['revision']}/data/chunk-000/{p.name}",
        "revision",
    )
    c = source_change(ep)
    row["inputs"] += list(
        map(str, [manifest, screen, HERE / "tools/trash_fetch.py", HERE / "tools/trash_screen.py"])
    )
    row.update(
        treatment=c,
        prediction=c["prediction"],
        source_screen=pick,
        approach=f"episode{ep}",
        reference=row["reference"] + " Scene proxy only. No measured mass or depth, no training.",
    )
    save(
        out / "static_contact.json",
        probe(model(out), x, u, q, row["events"]["anchor"], row["events"]["release"]),
    )
    return row, q, x, u


def compare(case, row):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        info, q, b, h = recipe(path, row["episode"])
        with np.load(case / "input.npz") as data:
            require(
                all(
                    np.array_equal(data[k], a)
                    for k, a in [("initial", q), ("body", b), ("hands", h)]
                ),
                "source event alignment",
            )
        require(
            info["mobile"] == row["mobile"]
            and all(sha(path / k) == sha(case / k) for k in ["scene.xml", "reference.npz"]),
            "reference, scene or planner drift",
        )
        if row["episode"]:
            require(
                info["events"] == row["events"]
                and row["treatment"] == source_change(row["episode"]),
                "event mapping",
            )


def updated(out, key, c):
    from sources import DAY
    from bag import probe, transform, planner, parent_case

    parent = parent_case(c)
    prior = read(parent / "profile.json")
    row, q, b, h = build(out, prior["episode"])
    base = np.load(parent / "input.npz")
    require(
        row["events"] == prior["events"]
        and all(prior["mobile"][k] == v for k, v in row["mobile"].items() if k != "gain")
        and (
            prior["mobile"]["gain"] == row["mobile"]["gain"]
            or prior["treatment"]["factor"] in ("gain", "lateral", "center", "land", "hang")
            and prior["mobile"]["gain"]
            == (prior["treatment"]["value"] if prior["treatment"]["factor"] == "gain" else 1.85)
        )
        and all(sha(parent / k) == sha(out / k) for k in ["scene.xml", "reference.npz"])
        and np.array_equal(base["initial"], q),
        "matched source controls",
    )
    m = model(out)
    if c["factor"] in ("center", "land"):
        x, plan = center(m, base["body"], row, c)
        u = base["hands"].copy()
        row["inputs"].append(str(parent / "try11/result.json"))
        row["ik_plan"] = plan
        row["release_review_required"] = True
    else:
        x, u = transform(m, base["body"], base["hands"], row, c)
    if "ik_plan" in prior and "ik_plan" not in row:
        row["ik_plan"] = prior["ik_plan"]
        row["release_review_required"] = True
    row.update(
        mobile=planner(c, prior),
        approach=key,
        treatment=c,
        prediction=c["prediction"],
        local_sha=digest(targets(m, x)),
        hand_interface=prior["hand_interface"]
        + (
            f"; open left hand smoothly for {c['value']} ticks starting at WBC release"
            if c["factor"] == "ease"
            else f"; smooth left grasp over {c['value']} ticks centered on WBC close"
            if c["factor"] == "soft"
            else "; stagger left WBC opening by three ticks, "
            + ("thumb first" if c["value"] == 1 else "index and middle first")
            if c["factor"] == "separate"
            else ""
        ),
        reference_change=dict(
            max_abs_rad_vs_parent=abs(x[:, 7:] - base["body"][:, 7:]).max(0),
            hand_max_vs_parent=abs(u - base["hands"]).max(),
        ),
    )
    save(
        out / "static_contact.json",
        probe(
            m, x, u, q, row["events"]["anchor"], row["events"]["release"], row["events"]["opening"]
        ),
    )
    return row, q, x, u


def center(m, b, row, c):
    """Offset the reference in scene coordinates using a measured prior miss."""
    from sources import DAY
    from clearance import vertical

    from bag import parent_case

    p = parent_case(c) / "try11/result.json"
    result = read(p)
    t = row["events"]["release"]
    prior = result["grip_review"]
    require(
        result["quality"]
        and prior["opposed_over_bin_before_open"] == 20
        and not result["physical"],
        "parent evidence",
    )
    sample = next(v for v in prior["stages"] if v["tick"] == t)
    xy = result["final_object"][:2] if c["factor"] == "land" else sample["object"][:2]
    delta = np.r_[np.array(row["bin_xy"]) - xy, 0.0]
    require(
        0.01 < np.linalg.norm(delta) < 0.15 and t - 130 > row["mobile"]["stop"] + 45, "IK input"
    )
    knots = dict(
        left=[
            (0, 0),
            (t - 130, 0),
            (t - 40, c["value"]),
            (t + 18, c["value"]),
            (t + 95, 0),
            (len(b) - 1, 0),
        ],
        right=[(0, 0), (len(b) - 1, 0)],
    )
    x, log = vertical(m, b, knots, direction=delta)
    log.update(
        shift_m=delta * c["value"],
        source_sha=sha(p),
        source_tick=result["frames"] - 1 if c["factor"] == "land" else t,
        frame="world",
        orientation_target="preserve each original wrist rotation",
    )
    return x, log
