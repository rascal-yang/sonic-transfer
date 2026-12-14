from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external import *


def reference(root):
    source = read(root / "channels.json")
    s, o, left, right = [np.array(source[k]) for k in ("state", "odom", "left", "right")]
    assert s.shape[1] == 34
    time = np.arange(s[0, 0], s[-1, 0], 2e7)

    def interp(a):
        return np.stack([np.interp(time, a[:, 0], v) for v in a[:, 1:].T], axis=1)

    ori = Slerp(s[:, 0], rot(s[:, 30:]))(time)
    m = mj.MjModel.from_xml_path(str(R))
    r = feet(m, interp(s)[:, :29], ori.as_euler("xyz"))
    r = world(r, np.zeros(2), -yaw(r[0, 3:7]))
    od = interp(o)
    oref = r.copy()
    oref[:, :2] = od[:, :2]
    oref[:, 3:7] = od[:, 3:]
    od = world(oref, np.zeros(2), -yaw(oref[0, 3:7]))
    return (
        (time - read(root / "info.json")["start_timestamp_ns"]) / 1e9,
        r,
        od,
        interp(left)[:, 0],
        interp(right)[:, 0],
    )


if __name__ == "__main__":
    t, r, od, l, right = reference(Path(sys.argv[1]))
    print(len(t), r.shape, "diff", np.percentile(norm(r[:, :2] - od[:, :2]), [50, 95, 100]))
    m = mj.MjModel.from_xml_path(str(R))
    d = mj.MjData(m)
    np.set_printoptions(precision=3, suppress=True)
    for sec in [0, 1, 2.8, 3, 3.2, 4, 5, 6, 7, 9, 11, 12.5, 12.9, 13.3, 15, 18]:
        i = np.argmin(abs(t - sec))
        d.qpos[:7] = r[i, :7]
        d.qpos[indices(m, BODY)] = r[i, 7:]
        mj.mj_forward(m, d)
        a = d.body("left_wrist_yaw_link")
        tr = d.body("torso_link")
        print(
            sec,
            "grip",
            round(l[i], 2),
            "base",
            r[i, :3],
            "odom",
            od[i, :2],
            "wr",
            a.xpos,
            "+15",
            a.xpos + a.xmat.reshape(3, 3)[:, 0] * 0.15,
        )
        if sec in (3, 12.9):
            print("wrist", a.xmat.reshape(3, 3), "torso", tr.xpos, tr.xmat.reshape(3, 3))
            for k in ["index_1", "middle_1", "thumb_2"]:
                print(k, d.body("left_hand_" + k + "_link").xpos - a.xpos)
