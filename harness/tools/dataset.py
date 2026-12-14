"""Read just the approved episodes from multiple unmodified HUMANO v2.2 roots."""

from pathlib import Path
from bisect import bisect_right
import hashlib, json, sys


def checksum(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_reviewers(info):
    here = Path(__file__).resolve().parent
    files = [
        here / "training.py",
        here / "review_washer.py",
        here / "review_marker.py",
        here.parent / "gates.py",
        here.parent / "carton_review.py",
        here.parent / "warehouse.py",
        here / "review_warehouse.py",
        here / "review_bottle.py",
        here / "review_faucet.py",
        here / "review_can.py",
        here / "review_basket.py",
        here / "precision.py",
    ]
    verify(
        info.get("checks") == {p.name: checksum(p) for p in files},
        "quality review changed, rebuild training index",
    )


def validate_receipt(row):
    """Require a matching independent file replay, even for relocated packages."""
    root = Path(row["root"])
    path = root / "verification.json"
    verify(checksum(path) == row["verification_sha256"], "changed verification")
    receipt = json.loads(path.read_text())
    item, = receipt["results"]
    idx = root / "index.json"
    verify(checksum(idx) == receipt["files"]["index.json"], "changed export")
    exported, = json.loads(idx.read_text())
    verify(
        item["admission"] == row["admission"] == "physical_v1"
        and item["physical"] and item["accepted"] and item["match"]
        and item["experiment"] == row["experiment_id"]
        and item["steps"] == 4 * row["frames"]
        and all(item[k] == row[k] for k in ("dataset", "episode", "frames", "integration"))
        and exported["split"] == "train" and not exported["proxy"]
        and exported["sha"] == row["source_sha256"]
        and all(exported[k] == row[k] for k in ("path", "dataset", "episode", "experiment_id",
                                              "source", "task", "frames"))
        and row["parquet_sha256"] == receipt["files"][row["dataset"] + "/data/chunk-000/episode_000000.parquet"]
        and row["video_sha256"] == receipt["files"][row["dataset"] + "/videos/chunk-000/observation.images.ego_view/episode_000000.mp4"],
        "unverified physical training sample",
    )


def validate(rows, total, *, physical=False):
    start = 0
    sources = set()
    integrations = set()
    for r in rows:
        verify(
            r["source_sha256"] not in sources and r["integration"] not in integrations, "duplicate"
        )
        sources.add(r["source_sha256"])
        integrations.add(r["integration"])
        native = physical and r.get("admission") == "physical_v1"
        verify(native or "admission" not in r, "unexpected admission")
        verify(
            r["dataset"].startswith("train/external/")
            and not r.get("proxy")
            and (native or not r["flags"])
            and r["measured_hand"]
            and r["frames"] > 0
            and r["start"] == start
            and r["stop"] == start + r["frames"],
            "unsafe training row",
        )
        if native:
            validate_receipt(r)
            start = r["stop"]
            continue
        if r.get("task") == "can":
            c = r.get("can") or {}
            verify(
                r["source"] == "SIMPLE-MP"
                and c.get("integration") == r["integration"]
                and r["frames"] == r["source_frames"] + 215
                and isinstance(c.get("reencoded"), bool)
                and isinstance(c.get("strict_flags"), list),
                "MP evidence",
            )
            if c["reencoded"]:
                proof = c.get("force") or {}
                verify(
                    c["strict_flags"] == []
                    and c.get("terminal") is True
                    and c.get("other") == []
                    and 40 <= c.get("geometry_ticks", 0) <= 50
                    and c.get("min_lift", 0) >= 0.02
                    and proof.get("terminal_simultaneous") is True
                    and proof.get("native") is True
                    and proof.get("no_left_target") is True
                    and 40 <= proof.get("last_50_simultaneous", 0) <= 50,
                    "MP contact or local fidelity",
                )
        if r.get("task") == "faucet":
            b = r.get("faucet") or {}
            g = b.get("lever") or {}
            verify(
                r["source"] == "SIMPLE-Teleop"
                and b.get("integration") == r["integration"]
                and b.get("warnings") == []
                and b.get("other_robot_links") == []
                and b.get("right_contacts")
                and b.get("turn_with_hand_rad", 0) >= 0.35
                and 0.70 < b.get("min_abs_tail_rad", 0) <= abs(b["end_rad"])
                and g.get("passed") is True
                and g["lever_ticks"] >= 2
                and g["tail_speed"] <= 0.25
                and g["pre_motion"] < 0.03
                and 65 <= g["first"] <= b["first_native"] <= r["frames"] - 15
                and b["source_stop"] == 65 + r["source_frames"],
                "faucet contact or stable angle",
            )
        if r.get("task") == "bottle":
            b = r.get("bottle") or {}
            verify(
                b.get("integration") == r["integration"]
                and b.get("warnings") == []
                and b.get("terminal_opposition") is True
                and b.get("other_contacts") == []
                and 40 <= b.get("force_opposed_ticks", 0) <= 50
                and 1 <= b.get("geometry_opposed_ticks", 0) <= 50
                and b.get("min_lift_m", 0) >= 0.15
                and 0 <= b.get("max_axis_error_rad", 1) <= 0.65
                and 0 <= b.get("max_height_error_m", 1) <= 0.15
                and 0 <= b.get("tail_span_m", 1) < 0.06,
                "GRAIL source, contact or terminal hold",
            )
        if r.get("task") == "soap":
            u = r.get("soap") or {}
            verify(
                r["source"] == "HumanoidDojo"
                and u.get("integration") == r["integration"]
                and u.get("warnings") == []
                and r["source_frames"] + 100 == r["frames"]
                and 65 <= u["first_finger"] <= u["last_robot_tick"] < r["frames"] - 50
                and 65 <= u["closure"] < u["release"] < r["frames"] - 35
                and 0.92 <= u["tail_min_up"] <= 1.0000001
                and 0 <= u["tail_speed"] <= 0.08
                and 0 <= u["tail_spin"] <= 0.25
                and u["min_base_N"] >= 0.05
                and 0 <= u["max_robot_N"] <= 0.05
                and 0 <= u["max_other_N"] <= 0.05
                and 0 <= u["grip_peak"] <= 50
                and 0 <= u["external_peak"] <= 10,
                "soap release, support or contact loads",
            )
        if r.get("task") == "warehouse":
            w = r.get("warehouse") or {}
            proof = w.get("proof") or {}
            verify(
                w.get("integration") == r["integration"]
                and w.get("warnings") == []
                and proof.get("warnings") == []
                and proof.get("tail_plane_min_m", 0) >= 0.08
                and proof.get("tail_speed_peak", 1) <= 0.08
                and proof.get("aperture_at_crossing") is True
                and w.get("aligned_ticks", 0) == len(w.get("aligned_indices", [])) >= 2
                and w.get("first_aligned_angle") is not None
                and w["first_aligned_angle"] <= 0.15
                and w.get("angle_gain_in_window", 0) >= 0.03
                and r["source_frames"] + 65 + w.get("tail", 0) == r["frames"],
                "factory phase or crossing missing",
            )
        if r.get("task") == "cycle":
            c = r.get("cycle") or {}
            review = c.get("review") or {}
            verify(
                c.get("integration") == r["integration"]
                and c.get("damping") == 0.5
                and c.get("frictionloss") == 0.6
                and c.get("min_tail", 0) >= 0.8
                and review.get("warnings") == []
                and review.get("contact_before_90", 0) > 0
                and review.get("contact_reopening", 0) > 0
                and c["min_tail"] == review.get("min_tail")
                and 0 <= review.get("tail_span", 1) <= 0.05
                and all(
                    type(t) is int
                    for t in (
                        review.get("first_below_90"),
                        c.get("closed_at"),
                        review.get("first_reopened_80"),
                    )
                )
                and 0 <= review["first_below_90"] <= c["closed_at"]
                and c["closed_at"] + 5 <= review["first_reopened_80"] < r["frames"],
                "cycle runtime or contact proof",
            )
        if r.get("task") == "basket":
            c = r.get("basket") or {}
            verify(
                c.get("integration") == r["integration"]
                and c.get("warnings") == []
                and c.get("stable_tail") == 50
                and 0 <= c.get("hold_deg", 100) <= 30
                and 0 <= c.get("whole_deg", 100) <= 45,
                "basket pose or sustained grip missing",
            )
        if r.get("task") == "carton":
            c = r.get("carton")
            hold = (c or {}).get("support", {})
            verify(
                hold.get("other_ticks") == 0
                and hold.get("bilateral_ticks", 0) >= 45
                and hold.get("last_bilateral") is True
                and hold.get("min_clearance_m", 0) >= 0.05
                and hold.get("warnings") == [],
                "carton hold missing or failed",
            )
            verify(
                bool(c)
                and c.get("integration") == r["integration"]
                and c.get("warnings") == []
                and c.get("over45_count") == 0
                and 0 <= c.get("peak_deg", float("inf")) <= 45,
                "carton review missing or failed",
            )
        if r.get("task") == "marker":
            m = r.get("marker")
            verify(
                bool(m)
                and m.get("integration") == r["integration"]
                and m.get("warnings") == []
                and m.get("final_opposition") is True
                and m.get("last_25_other_contacts") == 0
                and m.get("last_25_min_clearance_m", 0) >= 0.03,
                "marker review missing or failed",
            )
        start = r["stop"]
    verify(start == total and (start > 0 or (physical and not rows)), "total")


class TrainingFrames:
    """Map-style dataset. Leaves local LeRobot indices intact, adds global indices."""

    def __init__(self, path=Path(__file__).resolve().parents[1] / "training.json"):
        path = Path(path)
        info = json.loads(path.read_text())
        verify(
            info["fps"] == 50 and checksum(path.parent / "catalog.json") == info["catalog_sha256"],
            "stale catalog",
        )
        validate_reviewers(info)
        self.rows = info["train"]
        verify(info.get("admission") in (None, "physical_v1"), "unknown admission")
        validate(self.rows, info["frames"], physical=info.get("admission") == "physical_v1")
        self.ends = [r["stop"] for r in self.rows]
        self.inputs = []
        self.opened = {}
        for r in self.rows:
            base = Path(r["root"]) / r["dataset"]
            verify(
                base.resolve().is_relative_to((Path(r["root"]) / "train").resolve())
                and not (Path(r["root"]) / "review_only.json").exists(),
                "split",
            )
            ep = r["episode"]
            stem = f"episode_{ep:06}"
            verify(
                checksum(base / f"data/chunk-000/{stem}.parquet") == r["parquet_sha256"]
                and checksum(base / f"videos/chunk-000/observation.images.ego_view/{stem}.mp4")
                == r["video_sha256"],
                "files changed",
            )
            records = [
                json.loads(l) for l in (base / "meta/episodes.jsonl").read_text().splitlines()
            ]
            entry = records[ep]
            verify(
                entry["episode_index"] == ep
                and entry["length"] == r["frames"]
                and entry["curated_provenance"]["path"] == r["path"],
                "metadata mismatch",
            )
            self.inputs.append((base, sum(v["length"] for v in records[:ep])))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        episode = bisect_right(self.ends, i)
        row = self.rows[episode]
        base, first = self.inputs[episode]
        if base not in self.opened:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            self.opened[base] = LeRobotDataset(
                "local/" + base.name, root=base, video_backend="pyav"
            )
        local = i - row["start"]
        sample = self.opened[base][first + local]
        verify(
            int(sample["episode_index"]) == row["episode"] and int(sample["frame_index"]) == local,
            "index mismatch",
        )
        return dict(sample, flywheel_episode=episode, flywheel_index=i)


if __name__ == "__main__":
    d = TrainingFrames()
    for i, r in enumerate(d.rows):
        for index in [r["start"], (r["start"] + r["stop"]) // 2, r["stop"] - 1]:
            item = d[index]
            verify(
                item["flywheel_episode"] == i
                and item["observation.images.ego_view"].shape == (3, 360, 640)
                and item["action.motion_token"].shape == (64,),
                "training sample",
            )
    print(len(d.rows), len(d), "frames, first/middle/last reads passed")
