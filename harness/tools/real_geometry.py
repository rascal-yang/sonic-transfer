from hiw_pose import *
from planes import Stereo, planes
import json
from scipy.optimize import least_squares


def fit(root):
    s = Stereo(root)
    t, r, od, l, ri = reference(root)
    m = mj.MjModel.from_xml_path(str(R))
    d = mj.MjData(m)

    def fk(ts):
        i = np.argmin(abs(t - ts))
        d.qpos[:7] = r[i, :7]
        d.qpos[:2] = od[i, :2]
        d.qpos[indices(m, BODY)] = r[i, 7:]
        mj.mj_kinematics(m, d)
        a = d.body("torso_link")
        wr = [d.body(k + "_wrist_yaw_link") for k in ["left", "right"]]
        return (
            a.xpos.copy(),
            a.xmat.reshape(3, 3).copy(),
            [(k.xpos.copy(), k.xmat.reshape(3, 3).copy()) for k in wr],
        )
    samples = {
        0.3: [[154, 236], [412, 297]],
        3: [[168, 192], [411, 293]],
        6.8: [[153, 380], [438, 350]],
        10: [],
        11.7: [],
        12.8: [[207, 366], [421, 385]],
        18: [],
    }
    depths = {}
    normals = []
    markers = []
    rims = []
    support = []
    frames = []
    for sec, uv in samples.items():
        stamp, _ = s.get(sec)
        pos, mat, arms = fk(stamp)
        frames.append(min(s.rows["head"], key=lambda v: abs((v[0] - s.start) / 1e9 - sec))[1])
        im, xyz = s.depth(sec)
        depths[sec] = xyz
        if sec in [0.3, 3, 6.8, 18]:
            planes1 = list(planes(xyz, [100, 60, 633, 470]))
            candidates = [p for p in planes1 if 0.43 < p[2] < 0.51]
            if candidates:
                normals.append((mat, candidates[0][1]))
        for (x, y), (arm, A) in zip(uv, arms):
            p = np.nanmedian(xyz[y - 9 : y + 10, x - 9 : x + 10].reshape(-1, 3), axis=0)
            if np.isfinite(p).all():
                markers.append((sec, pos, mat, arm, A, p))
    base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])

    def orientation(a):
        return Rotation.from_euler("xyz", a[:3]).as_matrix() @ base

    def losses(a):
        cam = orientation(a)
        res = [(mat @ cam @ n + [0, 0, 1]) / 0.026 for mat, n in normals]
        res.extend(
            (pos + mat @ (a[3:6] + cam @ p) - (arm + A @ a[6:9])) / 0.019
            for _, pos, mat, arm, A, p in markers
        )
        res.append(
            (a - start) / np.array([0.06, 0.09, 0.09, 0.023, 0.018, 0.015, 0.015, 0.012, 0.015])
        )
        return np.concatenate(res)

    start = np.array([0, 0.72, 0, 0.057, 0.03, 0.43, 0, 0, 0.032])
    a = least_squares(losses, start, loss="soft_l1").x
    cam = orientation(a)
    print("fit", a, "residuals", losses(a)[: -len(a)].reshape(-1, 3))
    for sec, xyz in depths.items():
        stamp, _ = s.get(sec)
        pos, mat, arms = fk(stamp)
        orig = pos + mat @ a[3:6]
        M = mat @ cam
        X = xyz @ M.T + orig
        print("ts", sec, "origin", orig, "up", M[2], "planes", end=" ")
        z = X[:, :, 2]
        valid = z[np.isfinite(z)]
        print([(v, (abs(valid - v) < 0.022).sum()) for v in [0, 0.3, 0.72, 0.75, 0.77, 0.79, 0.81]])
        if sec == 0.3 or sec == 3:
            support.append(float(np.nanmedian(z[80:250, 275:550])))
            for u, v in (
                [(200, 214), (200, 148), (190, 310), (370, 357), (296, 19)]
                if sec == 0.3
                else [(193, 305), (423, 371), (220, 135)]
            ):
                print((u, v), np.nanmedian(X[v - 5 : v + 5, u - 5 : u + 5].reshape(-1, 3), axis=0))
        if sec in [11.7, 12.8]:
            cx, cy, rad = (294, 393, 59) if sec == 11.7 else (274, 409, 60)
            y, x = np.indices(z.shape)
            mask = abs(np.hypot(x - cx, y - cy) - rad) < 6
            print("rim", np.nanpercentile(z[mask], [10, 25, 50, 75, 90]))
            for height in [0.26, 0.3, 0.34]:

                def pt(x, y):
                    ray = M @ np.array([x + s.q[0, 3], y + s.q[1, 3], s.q[2, 3]])
                    return orig + ray * ((height - orig[2]) / ray[2])

                radius = float(np.linalg.norm(pt(cx + rad, cy) - pt(cx - rad, cy)) * 0.5)
                if height == 0.26:
                    rims.append(
                        dict(
                            seconds=sec,
                            pixels=[cx, cy, rad],
                            estimated=pt(cx, cy).tolist(),
                            radius=radius,
                            rim_z_p75=float(np.nanpercentile(z[mask], 75)),
                        )
                    )
                print("bin", pt(cx, cy), radius)
    from sonic_transfer.common import sha

    evidence = dict(
        calibration="head_camera_params.yaml intrinsics, baseline and stereo rectification. Torso extrinsic fit to wrist surface features and gravity from tabletop plane. Approximate.",
        source=sha(root / "channels.json"),
        fit=a.tolist(),
        fit_normalized_residuals=losses(a).tolist(),
        frames={f: sha(root / f) for f in frames},
        rims=rims,
        table_patches=support,
        table_z=round(float(np.median(support)), 2),
        bin_xy=np.mean([q["estimated"][:2] for q in rims], axis=0).round(3).tolist(),
        height=0.26,
        bin_radius=round(float(np.mean([q["radius"] for q in rims])), 2),
        uncertainty="Rim height anchored to first view P75, other view partially occluded. Source bottle transparent, approximate envelope from wrist and surface. Unknown mass, friction and compliance. Empty receiving bin. Background clutter omitted.",
    )
    print(evidence["table_patches"], evidence["table_z"], evidence["bin_xy"])
    if len(sys.argv) > 2:
        with (root / "measurement.json").open("x") as f:
            json.dump(evidence, f, indent=2)
    return a


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    fit(Path(sys.argv[1]))
