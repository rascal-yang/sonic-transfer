"""Infer plausible no-slip base paths from the stance feet of a motion reference, no dynamics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import ROOT, rot, R, norm
from sonic_transfer.source import feet
import mujoco as mj
import numpy as np


def project(m, b):
    return feet(m, b[:, 7:], rot(b[:, 3:7]).as_euler("xyz"))


def describe(m, b, x):
    y = project(m, x[260:770])
    y[:, :2] += b[260, :2]
    print(
        "path P95",
        round(np.percentile(norm(y[:, :2] - b[260:770, :2]), 95), 3),
        "deltas",
        np.round(np.stack([y[i - 260, :2] - b[260, :2] for i in (404, 658, 718)]).ravel(), 3),
        "z range",
        np.round(np.percentile(y[:, 2], [5, 95]), 3),
    )


if __name__ == "__main__":
    day = ROOT / "experiments/2026-12/13"
    b = np.load(day / "20261213_2130_humano_replay/cases/hiw_8-11-lift-g78/input.npz")["body"]
    m = mj.MjModel.from_xml_path(str(R))
    print("original XY", b[[404, 658, 718], :2] - b[260, :2])
    for folder in sorted(day.glob("*_humano_replay*/cases/hiw_8-11-*-g78")):
        if (folder / "input.npz").is_file():
            print(folder.name, end=" ")
            describe(m, b, np.load(folder / "input.npz")["body"])
