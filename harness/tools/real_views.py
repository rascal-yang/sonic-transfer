import cv2, numpy as np, json
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "assets/real"


def overview(frames, dst, w=272, h=204):
    rows = []
    for t, im in frames:
        a = cv2.resize(im, (w, h))
        cv2.putText(a, str(t), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
        rows.append(a)
    cv2.imwrite(dst, np.vstack([np.hstack(rows[i : i + 4]) for i in range(0, len(rows), 4)]))


if __name__ == "__main__":
    v = cv2.VideoCapture(str(p / "trash0.mp4"))
    frames = []
    for t in [0, 350, 465, 505, 525, 587, 720, 990, 1280, 1360, 1399, 1500]:
        v.set(1, t)
        ret, a = v.read()
        frames.append((t, a))
    overview(frames, "/tmp/trash_views.jpg")
    a = json.loads((p / "hiw_channels.json").read_text())
    for c in ["head", "left_wrist"]:
        frames = []
        for t in [0, 6, 10, 15.8, 17, 21.5, 23, 26, 31, 38, 41, 42.4]:
            f, m, _ = min([k for k in a if k[0].startswith(c)], key=lambda x: abs(x[1] - t))
            frames.append((round(m, 1), cv2.imread(str(p / f))[:, :640]))
        overview(frames, "/tmp/" + c + "_views.jpg")
