"""Audit original and shallow copies for comparison videos and admitted first-person streams."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import now, read, require, save, sha


def verify(root, original, video):
    shallow = Path(video["shallow"])
    require(
        shallow.parent == root and shallow.name.startswith(root.name[:13] + "_")
        and original.is_relative_to(root) and not shallow.is_symlink()
        and sha(original) == sha(shallow) == video["sha256"]
        and video["avg_frame_rate"] == "50/1"
        and video["codec_name"] == "h264"
        and int(video["nb_read_frames"]) > 0, "video drift " + str(shallow),
    )


def sources(folder, preview=False):
    comparisons, streams = [], []
    rows = read(folder / ("progress_rows.json" if preview else "trajectories.json"))
    for r in rows:
        if not r.get("root"):
            continue
        root = Path(r["root"])
        passed = r.get("verified") if preview else r.get("admitted", r["strict"])
        if passed:
            vid = read(Path(r["selected"]) / "video.json")
            verify(root, Path(vid["path"]), vid)
            require(vid["experiment"] == root.name, "ego experiment")
            if not preview:
                require(int(vid["nb_read_frames"]) == r["frames"], "ego frame count")
            streams.append(vid)
        for path in sorted(root.glob("comparison_try*_sources.json")):
            v = read(path)
            src = Path(v["source"])
            trial = src.parents[1]
            outcome = read(trial / "result.json")
            selected = str(trial) == r.get("selected")
            verify(root, src, v)
            require(
                v["experiment_id"] == root.name and sha(v["trace"]) == v["trace_sha256"]
                and int(v["nb_read_frames"]) == outcome["frames"]
                and v["physics_steps"] == 0 and (not selected or passed),
                "comparison provenance " + str(path),
            )
            comparisons.append(dict(**v, selector=r["selector"], trial=trial.name,
                                    physical=outcome["physical"], selected=selected,
                                    provenance=str(path)))
    result = dict(campaign=folder.name, checked_at=now(), final=not preview,
                  comparison=comparisons, ego=streams)
    save(folder / ("preview_videos.json" if preview else "video_sources.json"), result)
    print(len(comparisons), "comparisons", len(streams), "verified exports")
    return result


if __name__ == "__main__":
    sources(Path(sys.argv[1]).resolve(), "--preview" in sys.argv)
