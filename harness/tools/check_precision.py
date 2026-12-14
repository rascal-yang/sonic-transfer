"""Verify split isolation, local vs global indices and actual HUMANO observations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.precision import PrecisionFrames, TrainingFrames, require, read, here
import torch


def main():
    base = TrainingFrames()
    high = PrecisionFrames()
    report = read(here / "motion_audit.json")
    quarantine = {r["integration"] for r in report["review"]}
    original = {r["integration"]: (i, r) for i, r in enumerate(base.rows)}
    require(
        all(r["proxy"] and "review_only" in r["flags"] for r in report["review"]), "review flags"
    )
    checked = 0
    for i, r in enumerate(high.rows):
        j, parent = original[r["integration"]]
        require(
            r["integration"] not in quarantine
            and r["source_sha256"] == parent["source_sha256"]
            and r["frames"] == parent["frames"],
            "unexpected source",
        )
        for k in (0, r["frames"] // 2, r["frames"] - 1):
            index = r["start"] + k
            x = high[index]
            y = base[parent["start"] + k]
            require(
                x["flywheel_episode"] == i
                and x["flywheel_index"] == index
                and y["flywheel_episode"] == j,
                "global index",
            )
            for key in (
                "action.motion_token",
                "observation.images.ego_view",
                "frame_index",
                "episode_index",
            ):
                require(torch.equal(x[key], y[key]), "changed " + key)
            checked += 1
    print(
        len(high.rows),
        len(high),
        checked,
        "precision samples matched",
        len(base.rows),
        len(base),
        "base",
        len(quarantine),
        "isolated review versions",
    )


if __name__ == "__main__":
    main()
