"""Fetch the source camera paired to a verified Dojo profile."""

from pathlib import Path
import sys, subprocess, hashlib, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_public import intake, url, assets, read


def fetch(case):
    r = read(case / "profile.json")
    repo = "HumanoidLab_HumanoidDojo"
    repo_meta = read(intake / (repo + ".json"))
    code, ep = r["code"], r["episode"]
    filename = f"episode_{ep:06d}.mp4"
    (rel,) = [
        s["rfilename"]
        for s in repo_meta["siblings"]
        if s["rfilename"].startswith("Humanoid-Main ")
        and f"/{code}/50hz/videos/chunk-000/observation.images.ego_view/{filename}"
        in s["rfilename"]
    ]
    link = url(repo, rel).replace(" ", "%20")
    assert (
        repo_meta["sha"] == r["revision"]
        and r["revision"] in link
        and hashlib.sha256(Path(r["raw"]).read_bytes()).hexdigest() == r["raw_sha"]
    )
    folder = assets / "dojo_rgb" / r["revision"] / code
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    src = path.with_suffix(".json")
    if path.exists():
        assert (
            read(src)["url"] == link
            and hashlib.sha256(path.read_bytes()).hexdigest() == read(src)["sha256"]
        )
        return path
    part = path.with_suffix(".part")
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
            "120",
            "-fsSL",
            "-o",
            str(part),
            link,
        ],
        check=True,
    )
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
                "stream=codec_name,width,height,nb_read_frames,avg_frame_rate",
                "-of",
                "json",
                str(part),
            ]
        )
    )["streams"][0]
    print(probe, flush=True)
    assert int(probe["nb_read_frames"]) == r["ticks"] - 65 - r.get("tail", 35) and probe["avg_frame_rate"] == "50/1"
    src.write_text(
        json.dumps(
            dict(
                **probe,
                url=link,
                sha256=hashlib.sha256(part.read_bytes()).hexdigest(),
                source_sha=r["raw_sha"],
            ),
            indent=2,
        )
    )
    part.rename(path)
    return path


if __name__ == "__main__":
    print(fetch(Path(sys.argv[1])))
