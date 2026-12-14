"""Preflight inputs without stepping. Keep all exclusions and missing evidence separate."""

import sys, traceback, os, json, tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bulk_sources import (
    ASSETS,
    build,
    model,
    mj,
    robot_overlap,
    signature,
    read,
    sha,
    require,
    np,
    ROOT,
    HERE,
)
from sonic_transfer.common import now, save
from tools.expand import history
from contact_review import preflight


def scan(item):
    selector, raw = item
    code = selector.split(":")[0]
    record = dict(selector=selector, source=str(raw), start=now(), raw_sha=sha(raw))
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            r, q, b, h = build(d, selector)
            m = model(d)
            data = mj.MjData(m)
            data.qpos[:] = q
            mj.mj_forward(m, data)
            require(
                m.nu == 43 and m.opt.timestep == 0.005 and not robot_overlap(m, data),
                "reset overlap",
            )
            ref = np.load(d / "reference.npz")
            require(
                np.isfinite(b).all()
                and np.isfinite(h).all()
                and b.shape == (len(h) + 1, 36)
                and h.shape == (len(h), 14)
                and ref["pose"].shape == (len(h) - (215 if code == "mp" else 100), 36)
                and ref["measured"].shape == (len(ref["pose"]), 14),
                "shape",
            )
            if code == "grail":
                preflight(m, r, q, b, h)
            score = 0.0
            if code == "grail":
                dims = np.array(read(ASSETS / "bottle_dims.json")[r["source_key"]])
                score = min(
                    float(np.linalg.norm(dims - v))
                    for v in ([0.066, 0.066, 0.226], [0.063, 0.063, 0.251])
                )
            if code == "mp":
                p = Path(r["mp_seed"]).parent
                k = read(p / "profile.json")["closure"]
                t = r["closure"]
                score = float(
                    np.sqrt(
                        np.mean(
                            (
                                ref["pose"][t - 10 : t + 10, -7:]
                                - np.load(p / "reference.npz")["pose"][k - 10 : k + 10, -7:]
                            )
                            ** 2
                        )
                    )
                )
            if code == "loco":
                from tools.bulk_sources import BASES, loco_center
                from sonic_transfer.common import indices, BODY

                seq = np.tile(q, (len(b), 1))
                seq[:, :7] = b[:, :7]
                seq[:, indices(m, BODY)] = b[:, 7:]
                center = loco_center(m, r, seq)
                score = float(np.linalg.norm(center))
            record.update(
                status="eligible", frames=len(h), score=score, signature=signature(d, r, q, b, h)
            )
    except Exception as e:
        why = str(e)
        excluded = any(
            w in why
            for w in (
                "reset overlap",
                "initial overlap",
                "Missing or late closure",
                "insufficient close",
                "single close required",
                "move away from table",
                "No collision meshes",
                "Unsupported elevated reset",
                "gravity",
                "unsupported",
                "unverified schema",
            )
        )
        record.update(
            status="excluded" if excluded else "technical_error",
            error=why,
            traceback=traceback.format_exc(),
        )
    record["end"] = now()
    return record


def candidates(code):
    if code == "mp":
        for f in sorted((ASSETS / "mp98").glob("episode*.parquet")):
            yield f"mp:can-{int(f.stem.split('_')[1])}", f
    elif code == "loco":
        for f in sorted(
            (ASSETS / "loco_more").glob(
                "dataset/multi_controller/*/composite/*/data/chunk-*/*.parquet"
            )
        ):
            yield f"loco:{f.parents[4].name}-{int(f.stem.split('_')[1])}", f
    elif code == "grail":
        for k, row in read(ASSETS / "bottle_screen.json").items():
            if row["status"] == "ready":
                yield "grail:" + k, ASSETS / "grail" / k / "robot.pkl"


def screen(code, path):
    items = list(candidates(code))
    past = history(ROOT, {sha(f) for _, f in items})
    for row in read(HERE / "strict.json")["train"]:
        past.setdefault(row["source_sha256"], []).append(row["experiment_id"])
    rows = []
    pending = []
    for name, f in items:
        k = sha(f)
        if k in past:
            rows.append(dict(selector=name, raw_sha=k, status="historical", prior=past[k]))
        else:
            pending.append((name, f))
    out = path / f"{code}_preflight.json"
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(scan, pending):
            rows.append(r)
            print(r["selector"], r["status"], r.get("error", "")[:80], flush=True)
    save(out, rows)
    print(out, Counter(r["status"] for r in rows))


if __name__ == "__main__":
    for c in sys.argv[2:]:
        screen(c, Path(sys.argv[1]))
