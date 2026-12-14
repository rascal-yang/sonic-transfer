"""Paired post-closure smoothing using reference postures only."""

from pathlib import Path
import shutil
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sonic_transfer.common import read, sha, require, digest
from retail import ANCHOR


def parent(ep):
    stamp = "0537" if ep == 9 else "0542"
    key = f"dojo_R02-{ep}" + ("" if ep == 9 else "-bar")
    return ANCHOR.with_name(f"20261214_{stamp}_humano_replay") / "cases" / key


def smooth(body, t, sigma):
    require(
        body.shape[1:] == (36,) and t > 65 and t + 32 < len(body) - 36 and sigma in (16, 20, 24),
        "arm window",
    )
    weight = np.clip((np.arange(len(body)) - t - 12) / 20, 0, 1)
    out = body.copy()
    # Interpolate the change, not the source clock. Preserve the original 35-tick hold.
    arm = body[:-36, 29:]
    avg = gaussian_filter1d(arm, sigma, axis=0, mode="nearest")
    w = weight[:-36]
    out[:-36, 29:] += (avg - arm) * (w * w * (3 - 2 * w))[:, None]
    out[-36:, 29:] = out[-37, 29:]
    require(
        np.array_equal(out[: t + 13], body[: t + 13]) and np.array_equal(out[:, :29], body[:, :29]),
        "arm scope",
    )
    return out


def build(out, ep, sigma):
    p = parent(ep)
    r = read(p / "profile.json")
    require(r["task"] == "basket" and r["episode"] == ep, "paired R02")
    for f in ("reference.npz", "scene.xml"):
        shutil.copyfile(p / f, out / f)
    with np.load(p / "input.npz") as z:
        b = smooth(z["body"], r["closure"] + 65, sigma)
        q, h = z["initial"], z["hands"]
    r.update(smooth_arm=sigma, paired_input=str(p), previous_reference_sha=r["body_sha"])
    r["reference"] += (
        f" Right arm only after closure+12 ticks, cubic onset to +32, Gaussian sigma {sigma} ticks on seven reference angles. Hold the final filtered target, original duration."
    )
    return r, q, b, h


def check(folder, record, files):
    rows = record["cases"]
    require(len({r["smooth_arm"] for r in rows}) == 1, "mixed smoothing")
    roots = set()
    for r in rows:
        p = parent(r["episode"])
        root = p.parents[1]
        c = folder / "cases" / r["name"]
        roots.add(str(root))
        for k, h in read(root / "contract.sha256").items():
            require(sha(root / k) == h, "basket parent contract")
        old = read(root / "experiment.json")
        hashes = read(root / "hashes.json")
        audit = read(root / "execution_audit.json")
        require(
            audit["passed"]
            and audit["cases"][p.name]["reason"] == "exhausted"
            and not audit["cases"][p.name]["selected"]
            and all(record[k] == old[k] for k in ("control", "runtime", "budget", "metrics"))
            and record["physics"]["acceptance_thresholds"]
            == old["physics"]["acceptance_thresholds"]
            and read(folder / "physics.json")[c.name] == read(root / "physics.json")[p.name],
            "basket controls",
        )
        files.extend(
            root / f
            for f in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
        )
        files.extend(p.glob("try*/result.json"))
        for f in [p / k for k in ("scene.xml", "reference.npz", "profile.json", "input.npz")] + [
            root / "physics.json",
            Path(r["raw"]),
        ]:
            require(hashes[str(f)] == sha(f), "paired source")
            files.append(f)
        prior = read(p / "profile.json")
        spec = read(c / "profile.json")
        require(
            all(
                prior[k] == spec[k]
                for k in prior
                if k not in ("reference", "body_sha", "name", "planning_s")
            )
            and r["previous_reference_sha"] == prior["body_sha"]
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz")),
            "only right reference may change",
        )
        with np.load(p / "input.npz") as z:
            require(
                digest(smooth(z["body"], r["closure"] + 65, r["smooth_arm"]))
                == r["body_sha"]
                != prior["body_sha"],
                "smoothing drift",
            )
    files.append(Path(__file__))
    record["purpose"].update(
        baseline_paths=sorted(roots),
        hypothesis="Can limiting abrupt right-arm changes during the lift reduce elbow impacts without losing grasp or exceeding the strict motion limits?",
        planned_changes=[
            "Only right arm reference smoothing specified by smooth_arm. Same source clock, raw pose and measured hand fidelity targets, terminal hold duration, G rule, scene, commands to fingers, runtime, PD, budget and all thresholds. Regenerate mode0 from measured state then run G again."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] += (
        " tools.retail_smooth.smooth on seven right arm angles only, from closure+12 to +32 then full. No source token input."
    )
