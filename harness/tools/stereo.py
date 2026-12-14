"""Inspect HIW stereo geometry. Applies lens correction only if stream is unrectified."""

from pathlib import Path
import sys, cv2, yaml, numpy as np, json
from real_views import overview

cv2.setNumThreads(1)


class Stereo:
    def __init__(self, root):
        self.root = Path(root)
        self.info = json.loads((self.root / "info.json").read_text())
        self.rows = json.loads((self.root / "channels.json").read_text())
        self.start = self.info["start_timestamp_ns"]
        cfg = yaml.safe_load((self.root / "calibration/params/head_camera_params.yaml").read_text())
        assert cfg["success"] and cfg["image_size"] == [640, 480]
        self.maps = [
            cv2.initUndistortRectifyMap(
                *(
                    np.array(cfg[k], float)
                    for k in [
                        "camera_matrix_" + side,
                        "dist_coeffs_" + side,
                        "R" + str(i),
                        "P" + str(i),
                    ]
                ),
                (640, 480),
                cv2.CV_32FC1,
            )
            for i, side in [(1, "left"), (2, "right")]
        ]
        self.q = np.array(cfg["Q"], float)

    def get(self, t, key="head"):
        stamp, path = min(self.rows[key], key=lambda v: abs((v[0] - self.start) / 1e9 - t))
        return round((stamp - self.start) / 1e9, 3), cv2.imread(str(self.root / path))

    def images(self, t, correct):
        ts, img = self.get(t)
        assert img.shape == (480, 1280, 3), img.shape
        pair = np.split(img, 2, axis=1)
        return (
            [cv2.remap(x, *m, cv2.INTER_LINEAR) for x, m in zip(pair, self.maps)]
            if correct
            else pair
        )

    def epi(self, t, correct):
        a, b = self.images(t, correct)
        orb = cv2.ORB_create(2000)
        (ka, da), (kb, db) = [orb.detectAndCompute(x, None) for x in [a, b]]
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
        d = np.array(
            [
                np.array(ka[i.queryIdx].pt) - kb[i.trainIdx].pt
                for i, j in pairs
                if i.distance < 0.72 * j.distance
            ]
        )
        if len(d) < 10:
            return None
        return np.array([len(d), np.median(d[:, 0]), *np.percentile(abs(d[:, 1]), [50, 90])]).round(
            2
        )

    def depth(self, t, correct=True):
        pair = self.images(t, correct)
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=5,
            P1=8 * 3 * 25,
            P2=32 * 3 * 25,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        disp = stereo.compute(*pair).astype("f") / 16
        xyz = cv2.reprojectImageTo3D(disp, self.q) / 1000
        xyz[(disp < 5) | (disp > 93)] = np.nan
        return pair[0], xyz


if __name__ == "__main__":
    s = Stereo(sys.argv[1])
    dt = s.info["duration_sec"]
    ts = np.linspace(0.3, dt - 0.25, 12)
    for k in ["head", "lw", "rw"]:
        frames = [s.get(t, k) for t in ts]
        print(k, frames[0][1].shape)
        overview([(t, im[:, :640]) for t, im in frames], "/tmp/hiw_" + k + ".jpg")
    print("raw, rectified")
    for t in ts:
        print(round(t, 1), s.epi(t, False), s.epi(t, True))
