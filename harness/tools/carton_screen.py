"""Source kinematics for the H01 side grasp. No simulation steps or token reads."""

import numpy as np
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import dojobuild, landmarks, model


def screen():
    for ep in range(16):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            row, q, b, h = dojobuild(p, "H01", ep, True)
            m = model(p)
            f = landmarks(m, b[:-1], h)
            tips = f[:, :, 1:3].mean(2)
            span = np.diff(tips[:, :, 1], axis=1)[:, 0]
            center = tips.mean(1)
            ix = np.flatnonzero((center[:, 2] < 0.98) & (span < 0.50) & (np.arange(len(h)) >= 65))
            if not len(ix):
                print(ep, "no grasp", center[-1])
                continue
            t = ix[-1]
            d = tips[:, 1] - tips[:, 0]
            print(
                ep,
                len(h),
                t,
                "start/end mid",
                np.round(center[[t, -1]].flatten(), 2),
                "R-L",
                np.round(d[[t, -1]].flatten(), 3),
                "span range",
                np.round([span[t:].min(), span[t:].max()], 3),
                "wrists",
                np.round(np.diff(f[[t, -1], :, 0, 1], axis=1).ravel(), 3),
                "fingers vs state",
                round(abs(h[65:-35] - np.load(p / "reference.npz")["measured"]).mean(), 3),
            )


if __name__ == "__main__":
    screen()
