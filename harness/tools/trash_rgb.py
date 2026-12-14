"""Download a single source video from the episode's fixed data revision."""

from pathlib import Path
import sys, subprocess, json, hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_public import intake, url, assets, read


def fetch(ep):
    src = read(intake / "trash" / f"episode_{ep:06d}.json")
    link = url(
        "G1_Dex3_Trash_LocoManipulation",
        f"videos/chunk-000/observation.images.ego_view/episode_{ep:06d}.mp4",
    )
    assert src["revision"] in link
    p = assets / "real" / f"trash{ep}.mp4"
    j = p.with_suffix(".json")
    if p.exists():
        assert (
            read(j)["url"] == link
            and read(j)["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        )
        return
    part = p.with_suffix(".tmp")
    if not part.exists():
        subprocess.run(
            [
                "curl",
                "--http1.1",
                "--retry",
                "4",
                "--retry-all-errors",
                "--connect-timeout",
                "15",
                "--max-time",
                "300",
                "-fsSL",
                "-o",
                str(part),
                link,
            ],
            check=True,
        )
    n = part.stat().st_size
    assert 0 < n < 100000000
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_read_frames,avg_frame_rate",
                "-of",
                "json",
                str(part),
            ]
        )
    )["streams"][0]
    row = next(
        x for x in read(Path(__file__).resolve().parents[1] / "trash_screen.json") if x["ep"] == ep
    )
    assert int(probe["nb_read_frames"]) == row["frames"] and probe["avg_frame_rate"] == "50/1"
    meta = dict(
        url=link, sha256=hashlib.sha256(part.read_bytes()).hexdigest(), bytes=n, stream=probe
    )
    print(meta)
    j.write_text(json.dumps(meta, indent=2))
    part.rename(p)


if __name__ == "__main__":
    fetch(int(sys.argv[1]))
