"""Inspect event timing, finger height and reset before integration."""

from pathlib import Path
import sys, tempfile, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external import trash_path, real, transfer, landmarks, F, R, mj, HAND, np, pq
from sonic_transfer.common import read, sha
from sonic_transfer.source import model
from runner import robot_overlap


def screen(ep):
    p = trash_path(ep)
    t = pq.read_table(p)
    ids = np.array(t["task_index"])
    jumps = np.flatnonzero(np.diff(ids)) + 1
    phases = ids[np.r_[0, jumps]]
    ret = dict(ep=ep, sha=sha(p), frames=len(t), phases=phases.tolist(), edges=jumps.tolist())
    assert np.all(np.asarray(t["episode_index"]) == ep)
    assert np.allclose(t["timestamp"], np.arange(len(t)) / 50)
    assert np.all(np.asarray(t["frame_index"]) == np.arange(len(t)))
    if phases.tolist() != list(range(5)):
        return dict(ret, status="incomplete phase sequence")
    r, h, k = real("trash", ep)
    ix = np.flatnonzero(np.diff(abs(h[:, 3]) > 0.4)) + 1
    if len(ix) != 2:
        return dict(ret, status="retry in source")
    with tempfile.TemporaryDirectory() as folder:
        a, q, b, u = transfer(Path(folder), "trash_wbc", episode=ep)
        m = model(Path(folder))
        d = mj.MjData(m)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        if robot_overlap(m, d):
            return dict(ret, status="reset overlap")
        w = np.flatnonzero(np.diff(abs(u[65:-35, 3]) > 0.4)) + 1
        assert len(w) == 4 and np.all(abs(ix - w[1:3]) < 20)
        pickup, release = w[1:3]
        hand = landmarks(m, r, k)[:, 0, 1:].mean(1)
        impacts = []
        from sonic_transfer.common import BODY, indices

        body = indices(m, BODY)
        fingers = indices(m, HAND)
        for i in [*range(0, 150, 3), *range(release - 50, release + 75, 3)]:
            d.qpos[:7] = r[i, :7]
            d.qpos[body] = r[i, 7:]
            d.qpos[fingers] = k[i]
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                names = [m.body(m.geom_bodyid[g]).name for g in c.geom]
                if any("bin_" in x for x in names) and any(
                    "knee" in x or "hip" in x for x in names
                ):
                    impacts.append(("bin", c.dist))
                if any("hand_" in x for x in names) and any("hip" in x for x in names):
                    impacts.append(("hip", c.dist))
        return dict(
            ret,
            status="ready",
            wbc=w.tolist(),
            carry=int(release - pickup),
            z=float(hand[pickup, 2]),
            release_z=float(hand[release, 2]),
            span=float(np.linalg.norm(hand[pickup, :2] - hand[release, :2])),
            hip_mm=round(min([0] + [d for k, d in impacts if k == "hip"]) * 1000, 1),
            bin_mm=round(min([0] + [d for k, d in impacts if k == "bin"]) * 1000, 1),
        )


if __name__ == "__main__":
    rows = []
    for p in sorted((F / "trash").glob("episode_*.parquet")):
        ep = int(p.stem[-6:])
        try:
            r = screen(ep)
        except Exception as e:
            import traceback

            traceback.print_exc()
            r = dict(ep=ep, status=repr(e))
        rows.append(r)
        print(
            ep,
            r["status"],
            *[
                round(r[n], 3)
                for n in ("carry", "z", "release_z", "span", "hip_mm", "bin_mm")
                if n in r
            ],
            flush=True,
        )
    Path("trash_screen.json").write_text(json.dumps(rows, indent=2))
