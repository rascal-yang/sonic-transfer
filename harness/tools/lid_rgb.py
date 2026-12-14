"""Fetch paired LocoManiLab RGB only from the original dataset revision."""

from pathlib import Path
import csv, sys, json, tempfile, hashlib, subprocess

here = Path(__file__).resolve().parents[1]
source = here.parents[1] / "experiments/2026-12/13/20261213_1158_external_sonic10_transfer"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(c):
    row = json.loads((c / "profile.json").read_text())
    raw = Path(row["raw"])
    lane = row["lane"]
    revision = row["revision"]
    if (
        raw.parent != source / "inputs/IThorBathroomCloseThenOpenToiletLid_scene401" / lane
        or sha(raw) != row["raw_sha"]
        or row["episode"] != 0
        or lane not in ("heft", "sonic", "almi")
    ):
        raise ValueError("cycle source")
    with (source / "index.csv").open(encoding="utf-8-sig") as stream:
        (base,) = [
            r[-1]
            for r in csv.reader(stream)
            if r[:3] == [lane, "composite", raw.parent.parent.name]
        ]
    if (
        base
        != f"https://huggingface.co/datasets/GammaRobotics/LocoManiLab/raw/{revision}/dataset/multi_controller/{lane}/composite/{raw.parent.parent.name}/meta/info.json"
    ):
        raise ValueError(base)
    url = base.replace("/raw/", "/resolve/").replace(
        "meta/info.json", "videos/chunk-000/observation.images.ego_view/episode_000000.mp4"
    )
    folder = here / "assets/loco_rgb" / revision / lane / raw.parent.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "episode_000000.mp4"
    j = p.with_suffix(".json")
    if not p.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / p.name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "60",
                    "--retry",
                    "2",
                    "--retry-all-errors",
                    "-o",
                    str(path),
                    url,
                ],
                check=True,
            )
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-count_frames",
                        "-show_entries",
                        "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
                        "-of",
                        "json",
                        str(path),
                    ]
                )
            )["streams"][0]
            if not (
                info["avg_frame_rate"] == "50/1"
                and int(info["nb_read_frames"]) + 100 == row["ticks"]
                and (info["width"], info["height"]) == (320, 240)
            ):
                raise ValueError(info)
            info.update(source_sha=sha(raw), sha256=sha(path), url=url)
            with j.open("x") as out:
                json.dump(info, out, indent=2)
            path.rename(p)
    info = json.loads(j.read_text())
    if info["url"] != url or info["sha256"] != sha(p) or info["source_sha"] != sha(raw):
        raise ValueError("RGB evidence drift")
    return p


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(fetch(Path(arg)))
