from stereo import *


def planes(xyz, rect):
    x0, y0, x1, y1 = rect
    pts = xyz[y0:y1, x0:x1].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    rng = np.random.default_rng(12)
    for i in range(3):
        if len(pts) < 100:
            break
        sub = pts[rng.choice(len(pts), min(len(pts), 3000), replace=False)]
        samples = sub[rng.integers(0, len(sub), (350, 3))]
        a, b, c = samples.transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
        dist = (a * n).sum(1)
        score = (abs(sub @ n.T - dist) < 0.012).sum(0)
        score[
            (np.linalg.norm(n, axis=1) < 0.98) | (abs(n[:, 0]) > 0.45) | (abs(n[:, 1]) < 0.25)
        ] = 0
        idx = score.argmax()
        normal = n[idx] * np.sign(dist[idx])
        offset = abs(dist[idx])
        for j in range(3):
            mask = abs(pts @ normal - offset) < 0.013
            if mask.sum() < 120:
                return
            use = pts[mask]
            center = use.mean(0)
            normal = np.linalg.svd(use - center, full_matrices=False)[2][-1]
            normal *= np.sign(center @ normal)
            offset = center @ normal
        yield mask.sum(), normal, offset, np.median(abs(use @ normal - offset))
        pts = pts[~mask]


if __name__ == "__main__":
    s = Stereo(sys.argv[1])
    np.set_printoptions(precision=3, suppress=True)
    for t in [0.3, 3, 5, 6.8, 8.4, 10, 11.7, 12.8, 13.4, 15, 18]:
        im, xyz = s.depth(t)
        print(
            t,
            [
                (n, a, round(z, 3), round(err, 4))
                for n, a, z, err in planes(xyz, [100, 60, 633, 470])
            ],
        )
        if t in [3, 6.8, 12.8]:
            cv2.imwrite(f"/tmp/raw_{t}.jpg", im)
            cv2.imwrite(
                f"/tmp/depth_{t}.jpg",
                cv2.applyColorMap(
                    np.nan_to_num(xyz[:, :, 2] * 90).clip(0, 255).astype("uint8"),
                    cv2.COLORMAP_VIRIDIS,
                ),
            )
