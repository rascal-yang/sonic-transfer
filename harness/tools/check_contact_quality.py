"""Compare the filtered reader with the base HUMANO loader at three positions per episode."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.contact_quality import ContactFrames, REPORT, read, require
from tools.dataset import TrainingFrames
import torch


def main():
    high = ContactFrames()
    base = TrainingFrames()
    parent = {r["integration"]: r for r in base.rows}
    report = read(REPORT)
    require(
        {r["integration"] for r in high.rows}
        == {v["integration"] for v in report["rows"] if v["keep"] and not v["proxy"]},
        "split",
    )
    checked = 0
    for i, row in enumerate(high.rows):
        original = parent[row["integration"]]
        require(original["source_sha256"] == row["source_sha256"], "source")
        for t in (0, row["frames"] // 2, row["frames"] - 1):
            actual = high[row["start"] + t]
            expected = base[original["start"] + t]
            require(
                actual["flywheel_episode"] == i and actual["flywheel_index"] == row["start"] + t,
                "offset",
            )
            for key in (
                "observation.images.ego_view",
                "action.motion_token",
                "frame_index",
                "episode_index",
            ):
                require(torch.equal(actual[key], expected[key]), key)
            checked += 1
    print(len(high.rows), len(high), "contact frames,", checked, "verified samples")


if __name__ == "__main__":
    main()
