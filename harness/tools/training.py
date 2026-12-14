"""Build a deduplicated HUMANO training manifest from verified exports. No simulation."""

from pathlib import Path
import ast, json, sys, tempfile, os

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
import numpy as np
import pyarrow.parquet as pq
from sonic_transfer.common import BODY, HAND, ROOT, read, require, sha, digest
from sonic_transfer.source import model
from gates import shape, DEFORMATION
from tools.review_washer import review as door_review

old = ROOT / "exports/sonic_transfer_v22_20261213_1651"
roundtrip = ROOT / "experiments/2026-12/13/20261213_1702_humano_v22_roundtrip"


def frozen(folder):
    for name, h in read(folder / "contract.sha256").items():
        require(sha(folder / name) == h, f"contract drift {folder}")
    return {(folder / rel).resolve(): h for rel, h in read(folder / "hashes.json").items()}


def check(file, hashes):
    require(sha(file) == hashes[Path(file).resolve()], f"file drift {file}")


def reference(case, meta, hashes):
    src = Path(meta["raw"])
    require(sha(src) == meta["raw_sha"], "wrong source hash")
    empty = np.empty((0, 14))
    if (case / "reference.npz").exists():
        ref = case / "reference.npz"
        check(ref, hashes)
        with np.load(ref) as z:
            return src, z["pose"], z["measured"]
    if meta["task"] in ("lid", "walk", "can"):
        parent = src.parents[1]
        anchor = parent.parents[1]
        original = frozen(anchor)
        if meta["task"] == "can":
            ref = parent / "input.npz"
            check(ref, original)
            (raw,) = [p for p in original if p.name == f"episode_{meta['episode']:06}.parquet"]
            check(raw, original)
            with np.load(ref) as z:
                return raw, z["source"], z["source_hand"]
        ref = parent / "reference.npz"
        check(ref, original)
        raw = Path(read(parent / "source.json")["source_path"]) / "episode_000000.parquet"
        check(raw, original)
        with np.load(ref) as z:
            return raw, z["measured"], empty
    check(case / "input.npz", hashes)
    with np.load(case / "input.npz") as z:
        pose = z["body"][65:-36].copy()
    t = pq.read_table(src)
    require(
        len(pose) == len(t) and np.allclose(t["timestamp"].to_numpy(), np.arange(len(t)) / 50),
        "timeline",
    )

    def x(k):
        return np.stack(t[k].to_numpy())

    if meta["task"] == "cycle":
        pose[:, 7:] = x("observation.state")[:, np.r_[0:22, 29:36]]
        return src, pose, empty
    require(meta["task"] == "oven", "unknown legacy task")
    pose[:, 7:] = np.c_[x("observation.leg_joints"), x("observation.arm_joints")]
    return src, pose, x("observation.hand_joints")


def legacy():
    checks = frozen(roundtrip)
    require(
        read(roundtrip / "execution_audit.json") == read(old / "validation.json")
        and read(old / "validation.json")["all_match"]
        and sha(old / "replay_validation.jsonl") == sha(roundtrip / "results.jsonl"),
        "legacy replay",
    )
    check(old / "index.json", checks)
    rows = read(old / "index.json")
    matches = [json.loads(line) for line in (roundtrip / "results.jsonl").read_text().splitlines()]
    for i, r in zip(rows, matches, strict=True):
        if i["split"] != "train":
            continue
        require(
            all(r[k] == i[k] for k in ("dataset", "episode", "frames"))
            and r["experiment"] == i["experiment_id"]
            and r["match"]
            and r["accepted"]
            and r["steps"] == i["frames"] * 4,
            "legacy match",
        )
        yield dict(**i, root=str(old), verification=str(roundtrip), integration=r["integration"])


def loco_hands(raw, pose):
    root = ROOT / "experiments/2026-12/13/20261213_1158_external_sonic10_transfer"
    hashes = frozen(root)
    src = root / "g1_backend/g1_bridge/recording"
    for f in (src / "g1_fk.py", src / "features.py", raw, raw.parent / "info.json"):
        check(f, hashes)
    version = read(raw.parent / "info.json")["collection_info"]["schema_version"]
    require(version in (7, 8, 9), "unverified schema")
    tree = ast.parse((src / "g1_fk.py").read_text())
    (names,) = [
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "STATE43_JOINT_NAMES" for t in n.targets)
    ]
    require(len(set(names)) == 43 and set(names) == set(BODY + HAND), "G1 FK names")
    t = pq.read_table(raw, columns=["observation.state", "timestamp"])
    q = np.stack(t["observation.state"].to_numpy())
    require(
        q.shape == (len(pose), 43)
        and np.allclose(t["timestamp"].to_numpy(), np.arange(len(t)) / 50)
        and np.allclose(q[:, [names.index(k) for k in BODY]], pose[:, 7:]),
        "LocoManiLab state alignment",
    )
    return q[:, [names.index(k) for k in HAND]]


def audit(item):
    require(
        item["split"] == "train"
        and not item.get("proxy")
        and item["dataset"].startswith("train/external/"),
        "split",
    )
    root = Path(item["root"])
    base = root / item["dataset"]
    require(base.resolve().is_relative_to((root / "train").resolve()), "unsafe path")
    p = Path(item["path"])
    case = p.parent
    hashes = frozen(case.parents[1])
    for f in (case / "profile.json", case / "scene.xml"):
        check(f, hashes)
    meta = read(case / "profile.json")
    a = read(p / "replay.json")
    require(
        not meta.get("proxy")
        and meta["raw_sha"] == item["sha"]
        and meta["task"] == item["task"]
        and a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and a["quality"]
        and a["physical"]
        and a["accepted"]
        and a["integration_sha"] == item["integration"],
        "bad certificate",
    )
    raw, pose, hand = reference(case, meta, hashes)
    path = base / f"data/chunk-000/episode_{item['episode']:06}.parquet"
    video = base / f"videos/chunk-000/observation.images.ego_view/episode_{item['episode']:06}.mp4"
    if root == old:
        for f in (path, video):
            check(f, frozen(roundtrip))
    else:
        proof = read(root / "verification.json")
        verification = Path(item["verification"])
        require(
            str(verification) == proof["experiment"]
            and read(verification / "execution_audit.json")["passed"],
            "audit",
        )
        for f in (path, video, root / "index.json"):
            require(sha(f) == proof["files"][str(f.relative_to(root))], "export drift")
        (hit,) = [
            r
            for r in read(root / "index.json")
            if r["dataset"] == item["dataset"] and r["episode"] == item["episode"]
        ]
        require(all(item[k] == v for k, v in hit.items()), "index drift")
        results = [
            json.loads(line) for line in (verification / "results.jsonl").read_text().splitlines()
        ]
        (r,) = [
            r
            for r in results
            if r["dataset"] == item["dataset"] and r["episode"] == item["episode"]
        ]
        require(
            results == proof["results"]
            and r["integration"] == item["integration"]
            and r["accepted"]
            and r["match"],
            "roundtrip",
        )
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    require(
        len(x) == item["frames"] + 1
        and digest(x) == a["trace_sha"]
        and len(pose) > 0
        and len(pose) + 65 <= len(x) - 1
        and len(hand) in [0, len(pose)],
        "trace",
    )
    q = np.stack(pq.read_table(path, columns=["sim.qpos"])["sim.qpos"].to_numpy())
    require(np.array_equal(x[:-1], q[:, : x.shape[1]]), "parquet mismatch")
    previous_hand = bool(len(hand))
    if not previous_hand and meta["source"] == "LocoManiLab":
        hand = loco_hands(raw, pose)
    require(len(hand) == len(pose), "measured hands unavailable")
    errors, flags = shape(model(case), pose, hand, x)
    require(all(np.isfinite(v) for m in errors.values() for v in m.values()), "shape")
    if root != old:
        prior_errors = (
            errors if previous_hand else {k: v for k, v in errors.items() if k != "hand_rad"}
        )
        require(
            prior_errors == a["deformation"] == item["review"]["deformation"], "source metric drift"
        )
    can = None
    if item["task"] == "can":
        from tools.review_can import review as review_can

        can = review_can(p, model(case), x, pose, hand, a, meta)
        if can["reencoded"] and (
            not can["terminal"]
            or can["geometry_ticks"] < 40
            or can["other"]
            or can["min_lift"] < 0.02
        ):
            flags.append("can_terminal_geometry")
    faucet = None
    if item["task"] == "faucet":
        from tools.review_faucet import review as faucet_review

        faucet = faucet_review(p, model(case), x, a)
        from tools.precision import features, aggregate, flags as local_flags

        scores = aggregate(features(model(case), pose, hand, x[65 : 65 + len(pose)]))
        faucet["strict_flags"] = local_flags(scores)
        faucet["balance_cm"] = meta.get("balance_cm", 0)
        if "balance_mode" in meta:
            require(
                a["matched"]["faucet_fidelity"]
                and a["faucet_fidelity"]
                == dict(metrics=scores, flags=faucet["strict_flags"])
                == read(p / "result.json")["faucet_fidelity"],
                "faucet local fidelity",
            )
        flags.extend(faucet["warnings"])
    bottle = None
    if item["task"] == "bottle":
        from tools.review_bottle import review as review_bottle

        bottle = review_bottle(p, model(case), x, a)
        flags.extend(bottle["warnings"])
    soap = None
    if item["task"] == "soap":
        original = read(p / "result.json")
        require(
            a["matched"]["soap"]
            and a["soap"] == original["soap"]
            and not a["soap"]["warnings"]
            and meta["code"] == "H05"
            and meta["runtime_task"] == "H04"
            and all(
                a[key] == original[key] == 0 for key in ("copied", "mixed", "same_float32_bytes")
            ),
            "soap certificate",
        )
        soap = dict(
            **a["soap"],
            integration=item["integration"],
            release=meta["release"] + 65,
            closure=meta["closure"] + 65,
            grip_peak=a["metrics"]["grip_peak"],
            external_peak=a["metrics"]["external_peak"],
        )
    warehouse = None
    if item["task"] == "warehouse":
        from tools.review_warehouse import review

        warehouse = review(p, model(case), x, hand, a)
        flags.extend(warehouse["warnings"])
    cycle = None
    if item["task"] == "cycle":
        from sources import HINGE

        m = model(case)
        j = int(m.joint(HINGE).dofadr[0])
        frac = -x[1:, m.joint(HINGE).qposadr[0]] / 1.51844
        close = np.flatnonzero(np.convolve((frac <= 0.2).astype(int), np.ones(5), "valid") >= 5)
        require(
            len(close) and int(close[0]) == a["closed_at"] and min(frac[-15:]) >= 0.8,
            "cycle states",
        )
        runtime = (
            m.dof_damping[j] == 0.5
            and m.dof_frictionloss[j] == 0.6
            and np.array_equal(m.joint(HINGE).range, [-1.51844, -0.303688])
            and m.joint(HINGE).limited[0]
            and x[0, m.joint(HINGE).qposadr[0]] == -1.51844
        )
        if not runtime:
            flags.append("cycle_hinge_runtime")
        else:
            evidence = a["cycle_review"]
            reopened = np.flatnonzero((np.arange(len(frac)) >= close[0] + 5) & (frac >= 0.8))
            require(
                len(reopened)
                and evidence["first_below_90"] == int(np.flatnonzero(frac < 0.9)[0])
                and evidence["first_reopened_80"] == int(reopened[0])
                and evidence["min_tail"] == min(frac[-15:])
                and evidence["tail_span"] == np.ptp(frac[-15:]) <= 0.05
                and evidence["contact_before_90"] > 0
                and evidence["contact_reopening"] > 0
                and a["end_speed"] <= 0.25
                and meta.get("hinge_profile") == "stable_close"
                and a["cycle_review"] == read(p / "result.json")["cycle_review"]
                and a["matched"]["cycle_review"]
                and not a["cycle_review"]["warnings"],
                "cycle proof",
            )
        cycle = dict(
            lane=meta["lane"],
            damping=float(m.dof_damping[j]),
            frictionloss=float(m.dof_frictionloss[j]),
            closed_at=int(close[0]),
            min_tail=float(min(frac[-15:])),
            review=a.get("cycle_review"),
            integration=a["integration_sha"],
        )
    basket = None
    if item["task"] == "basket":
        from tools.review_basket import posture
        from tools.precision import aggregate, features, flags as local_flags

        m = model(case)
        original = read(p / "result.json")
        scores = aggregate(features(m, pose, hand, x[65 : 65 + len(pose)]))
        require(
            a["matched"]["basket"]
            and a["matched"]["basket_fidelity"]
            and a["basket"] == original["basket"]
            and not a["basket"]["errors"]
            and a["basket"]["stable_tail"] == 50
            and a["basket_fidelity"]
            == original["basket_fidelity"]
            == dict(metrics=scores, flags=[])
            and not local_flags(scores),
            "basket replay audit",
        )
        basket = posture(m, x)
        if "basket_review" in original:
            require(
                a["matched"]["basket_review"]
                and original["basket_review"] == a["basket_review"] == basket,
                "basket posture mismatch",
            )
        basket.update(integration=item["integration"], stable_tail=a["basket"]["stable_tail"])
        flags.extend(basket["warnings"])
    carton = None
    if item["task"] == "carton":
        from carton_review import audit as review_carton, terminal

        carton = review_carton(model(case), x)
        require(carton == a.get("carton_review"), "carton pose evidence drift")
        support = terminal(model(case), x, a)
        carton.update(integration=item["integration"], support=support)
        flags.extend(support["warnings"])
        flags.extend(carton["warnings"])
    marker = None
    if item["task"] == "marker":
        from tools.review_marker import review as marker_review, placement

        m = model(case)
        marker = marker_review(m, x, a)
        marker.update(placement(m, meta["initial"], x[0], read(p / "plan.json")["offset"]))
        flags.extend(marker["warnings"])
    door = None
    if item["task"] == "washer":
        door = door_review(p, path)
        require(door["integration"] == item["integration"], "washer audit")
        flags.extend(door["warnings"])
    return dict(
        **{
            k: item[k]
            for k in (
                "dataset",
                "root",
                "episode",
                "frames",
                "task",
                "source",
                "source_id",
                "experiment_id",
                "integration",
                "verification",
                "path",
            )
        },
        source_file=str(raw),
        source_sha256=sha(raw),
        parquet_sha256=sha(path),
        video_sha256=sha(video),
        source_frames=len(pose),
        measured_hand=bool(len(hand)),
        deformation=errors,
        door=door,
        marker=marker,
        carton=carton,
        basket=basket,
        cycle=cycle,
        warehouse=warehouse,
        **({"soap": soap} if soap else {}),
        faucet=faucet,
        can=can,
        bottle=bottle,
        flags=flags,
    )


def build():
    rows = []
    for i in [
        *legacy(),
        *read(here / "catalog.json")["new"],
        *read(here / "catalog.json")["duplicates"],
    ]:
        r = audit(i)
        print(
            r["source_id"],
            r["flags"],
            {k: round(s["p95"], 3) for k, s in r["deformation"].items()},
            flush=True,
        )
        rows.append(r)
    return rows


def select(rows):
    train = []
    excluded = []
    seen = set()
    traces = set()
    frames = 0
    # Within the same demonstration prefer actuation during the source window over post-roll.
    rows = list(rows)
    groups = {}
    for i, r in enumerate(rows):
        if r.get("task") in ("faucet", "can"):
            groups.setdefault((r["task"], r["source_sha256"]), []).append(i)
    for indices in groups.values():
        ranked = sorted(
            (rows[i] for i in indices),
            key=lambda r: (
                bool(r["can"]["strict_flags"])
                if r["task"] == "can"
                else (
                    r["faucet"]["first_native"] >= r["faucet"]["source_stop"],
                    bool(r["faucet"]["strict_flags"]),
                )
            ),
        )
        for i, row in zip(indices, ranked):
            rows[i] = row
    for r in rows:
        key = r["source_sha256"]
        if r["flags"] or key in seen or r["integration"] in traces:
            excluded.append(dict(**r, reason="quality" if r["flags"] else "duplicate"))
            continue
        train.append(dict(**r, start=frames, stop=frames + r["frames"]))
        frames += r["frames"]
        seen.add(key)
        traces.add(r["integration"])
    return dict(frames=frames, fps=50, train=train, excluded=excluded)


def write():
    prior = sha(here / "catalog.json")
    out = select(build())
    require(prior == sha(here / "catalog.json"), "concurrent catalog update")
    out.update(
        catalog_sha256=prior,
        limits=DEFORMATION,
        checks={
            f.name: sha(f)
            for f in (
                Path(__file__),
                here / "tools/review_washer.py",
                here / "tools/review_marker.py",
                here / "gates.py",
                here / "carton_review.py",
                here / "warehouse.py",
                here / "tools/review_warehouse.py",
                here / "tools/review_bottle.py",
                here / "tools/review_faucet.py",
                here / "tools/review_can.py",
                here / "tools/review_basket.py",
                here / "tools/precision.py",
            )
        },
    )
    with tempfile.NamedTemporaryFile("w", dir=here, delete=False) as f:
        json.dump(out, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    os.replace(f.name, here / "training.json")
    print(
        "training.json", len(out["train"]), out["frames"], "frames, excluded", len(out["excluded"])
    )


if __name__ == "__main__":
    write()
