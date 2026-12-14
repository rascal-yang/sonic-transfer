"""Offline paired held-object diagnostics. No integration or re-encoding."""

from pathlib import Path
import sys, json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grail_summary import video
from tools.precision import wrists, angle_deg, here
from sonic_transfer.common import ROOT, BODY, indices, read, sha, require, rot, digest, now
from sonic_transfer.source import model
from grail_pose import parent
from grail_rescue import prev

D = ROOT / "experiments/2026-12/14"


def batch(minute):
    return D / f"20261214_{minute}_humano_replay"


def load(p, m):
    proof = read(p / "replay.json")
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    require(
        proof["certified"] and all(proof["matched"].values()) and digest(x) == proof["trace_sha"],
        "recording",
    )
    v = np.c_[x[:, :7], x[:, indices(m, BODY)]]
    y, w = wrists(m, v)
    R = rot(v[:, 3:7]).as_matrix()
    W = R @ w[:, 1]
    wr = x[:, :3] + np.einsum("nij,nj->ni", R, y[:, 1])
    j = m.joint("payload_free").qposadr[0]
    center = x[:, j : j + 3]
    axis = rot(x[:, j + 3 : j + 7]).as_matrix()[:, :, 2]
    return x, wr, W, center, axis


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


def paired(p):
    case = p.parent
    row = read(case / "profile.json")
    base = parent(row["source_key"])
    require(read(base / "plan.json")["initial"] == read(p / "plan.json")["initial"], "position")
    m = model(case)
    x, a, R, c, u = load(base, m)
    y, b, S, d, v = load(p, m)
    require(np.array_equal(x[0], y[0]), "initial state")
    # Preserve measured parent bottle-to-wrist transform independently at each tick.
    delta = S @ R.transpose(0, 2, 1)
    pred = b + np.einsum("nij,nj->ni", delta, c - a)
    axis = np.einsum("nij,nj->ni", delta, u)
    goal = np.array(row["source_end_axis"])
    height = row["source_end_z"]
    z = slice(-50, None)
    vals = {}
    for label, seq in dict(
        parent_axis=angle(u, goal),
        paired_axis=angle(v, goal),
        rigid_axis=angle(axis, goal),
        parent_height=100 * abs(c[:, 2] - height),
        paired_height=100 * abs(d[:, 2] - height),
        rigid_height=100 * abs(pred[:, 2] - height),
        relative_axis_change=angle(v, axis),
        relative_center_change=100 * np.linalg.norm(d - pred, axis=1),
        wrist_rotation_change=angle_deg(R, S),
    ).items():
        vals[label] = dict(
            maximum=float(seq[z].max()), median=float(np.median(seq[z])), last=float(seq[-1])
        )
    with np.load(case / "input.npz") as a, np.load(base.parent / "input.npz") as b:
        onset = read(case / "ik.json")["start"]
        require(
            np.array_equal(a["hands"], b["hands"])
            and np.array_equal(a["body"][: onset + 1], b["body"][: onset + 1])
            and np.array_equal(a["body"][:, :-7], b["body"][:, :-7]),
            "action scope",
        )
    vals["first_state_difference"] = int(np.flatnonzero((x != y).any(1))[0])
    with np.load(base / "commands.npz") as t0, np.load(p / "commands.npz") as t1:
        u = t0["tokens"]
        v = t1["tokens"]
        require(
            digest(u) == read(base / "replay.json")["token_sha"]
            and digest(v) == read(p / "replay.json")["token_sha"],
            "tape hash",
        )
        vals["first_changed_token"] = int(np.flatnonzero((u != v).any(1))[0])
    vals["first_changed_reference"] = onset + 1
    if row.get("preview_delay"):
        prefix = read(case / "prefix_audit.json")
        require(
            prefix["identical_states_through"] == onset - 46
            and vals["first_state_difference"] > onset - 46
            and vals["first_changed_token"] >= onset - 46,
            "early change",
        )
        vals["prefix"] = prefix
    vals["parent"] = str(base)
    return vals


def count(case):
    results = [read(p) for p in sorted(case.glob("try*/result.json"))]
    require(
        len(results) == read(case / "done.json")["attempts"]
        and all(
            r["status"] == "complete"
            and not r["copied"]
            and not r["mixed"]
            and r["token_sha"] == results[0]["token_sha"]
            for r in results
        ),
        "trial count",
    )
    return dict(
        trials=len(results),
        physical=sum(r["physical"] for r in results),
        quality=sum(r["quality"] for r in results),
        both=sum(r["accepted"] for r in results),
        grip_reject=sum("grip_peak" in r["flags"] for r in results),
        contact=sum(r["contact_frames"] > 0 for r in results),
        max_held=max(r["held_frames"] for r in results),
    )


def main():
    start = now()
    out = []
    for minute in ["0436", "0438", "0442", "0443", "0446"]:
        folder = batch(minute)
        for f, h in read(folder / "contract.sha256").items():
            require(sha(folder / f) == h, "contract")
        audit = read(folder / "execution_audit.json")
        require(audit["passed"], "audit")
        entries = {}
        for key, result in audit["cases"].items():
            case = folder / "cases" / key
            require(result == read(case / "done.json"), "outcome")
            row = read(case / "profile.json")
            item = dict(
                **count(case),
                selected=result["selected"],
                baseline=count(prev(row["source_key"])),
                decision=row["rescue"],
            )
            if result["selected"]:
                p = case / result["selected"]
                proof = read(p / "replay.json")
                require(proof["certified"] and all(proof["matched"].values()), "certification")
                item.update(
                    offset=read(p / "plan.json")["offset"],
                    axis_deg=float(np.rad2deg(proof["axis_error_rad"]["maximum"])),
                    height_cm=100 * proof["height_error_m"]["maximum"],
                    metrics=proof["metrics"],
                    deformation=proof["deformation"],
                )
                if minute in ("0443", "0446"):
                    require(result["selected"] == "try01", "unmatched")
                    item["paired"] = paired(p)
            entries[key] = item
        report = dict(
            experiment=folder.name,
            timing=read(folder / "timing.json"),
            cases=entries,
            videos=[
                video(folder, x)
                for f in sorted(folder.glob("*video_sources*.json"))
                for x in read(f)
            ],
        )
        if any(r["selected"] for r in entries.values()):
            root = ROOT / "exports" / ("flywheel_v22_" + folder.name[:13])
            check = Path(read(root / "verification.json")["experiment"])
            audit = read(check / "execution_audit.json")
            require(
                audit["passed"]
                and len(audit["results"]) == sum(bool(r["selected"]) for r in entries.values())
                and all(r["match"] and r["accepted"] for r in audit["results"]),
                "round trip",
            )
            report.update(verification=check.name, verify_timing=read(check / "timing.json"))
        out.append(report)
        print(
            folder.name,
            {
                k: sum(item[k] for item in entries.values())
                for k in ("trials", "physical", "quality", "both", "grip_reject", "contact")
            },
        )
    (here / "rescue_evidence.json").write_text(
        json.dumps(
            dict(start=start, end=now(), physics_steps=0, batches=out), ensure_ascii=False, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
