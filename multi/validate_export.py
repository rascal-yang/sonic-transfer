"""Freeze an independent dataset-only command replay before any physics."""

import datetime
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from campaign import verify_contract
from check_v22 import check
from sources import DAY, HERE

from sonic_transfer.common import ROOT, TZ, now, read, require, save, sha
from sonic_transfer.records import CHECK, WRAPPER


def run(dest):
    stamp = datetime.datetime.now(TZ)
    for i in range(1, 100):
        folder = (
            ROOT
            / "experiments"
            / stamp.strftime("%Y-%m/%d")
            / (stamp.strftime("%Y%m%d_%H%M_humano_v22_roundtrip") + ("" if i == 1 else f"_{i:02}"))
        )
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError
    print(folder, flush=True)
    parent = DAY / "20261213_1651_multi_sonic_humano"
    other = DAY / "20261213_1652_teleop_hand_xy"
    t = time.monotonic()
    created = now()
    rtpath = folder / "runtime.json"
    subprocess.run(
        [str(WRAPPER), str(CHECK), "--load-models", "--out", str(rtpath)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    require(read(rtpath) == read(parent / "runtime.json"), "runtime drift")
    hashes = {}
    for p in [parent, other]:
        verify_contract(p)
        hashes.update(read(p / "hashes.json"))
        for f in ["physics.json", "experiment.json", "contract.sha256"]:
            hashes[str(p / f)] = sha(p / f)
    meta = read(parent / "experiment.json")
    index = read(dest / "index.json")
    meta.update(created_at=created, experiment_id=folder.name, cases=index)
    meta["purpose"].update(
        hypothesis="Saved V2.2 WBC fingers and latent controls reproduce every integration step and pre-control row",
        baseline_paths=[str(parent), str(other)],
        planned_changes=[
            "read controls from published dataset, portable XML; identity quaternion for unused pose metric after zero quaternion diagnostic error; no motion generation"
        ],
    )
    meta["physics"].update(
        physics_parameters_manifest=[str(p / "physics.json") for p in [parent, other]],
        asset_and_initial_state_manifest="hashes.json plus dataset index and each sonic/*_start.npz",
    )
    meta["pipeline"].update(
        entrypoint="multi/go validate_export.py <dest>",
        ordered_steps=[
            "freeze",
            "load parquet, start, scene",
            "decode from true initial",
            "compare against each frame, motor and dynamics hashes, end snapshot",
        ],
        original_actions_visible=False,
        allowed_retry_changes=[],
        feedback_and_reflection_rules="no retry",
        source_snapshot_and_hashes="snapshot, hashes.json and both baseline snapshots",
    )
    meta["control"].update(
        stage_interfaces=meta["control"]["stage_interfaces"][-1:],
        actual_mode_log="results.jsonl decoder only",
    )
    meta["budget"].update(
        attempts_per_case=1,
        recovery_attempts=0,
        simulation_seconds_per_attempt="dataset frames * .02",
    )
    meta["metrics"].update(
        target_definition="archived substep integration and pre-step states",
        tracking_error_definition="byte exact comparison, ignore dummy pose tracking",
        orientation_error_definition="exact qpos quaternion",
        base_drift_definition="exact qpos root",
    )
    meta["runtime"]["render_device"] = "unused"
    meta["execution"].update(results_path="results.jsonl")
    meta["preflight"]["evidence_paths"] = ["runtime.json", "hashes.json", "comparison_diff.json"]
    save(folder / "comparison_diff.json", meta["purpose"])
    (folder / "snapshot").mkdir()
    for file in HERE.glob("*.py"):
        shutil.copyfile(file, folder / "snapshot" / file.name)
        hashes[str(file)] = sha(file)
    for file in dest.rglob("*"):
        if file.is_file():
            hashes[str(file)] = sha(file)
    for item in index:
        p = Path(item["path"])
        for file in [p / "result.json", p.parent / "profile.json", p / "replay.json"]:
            hashes[str(file)] = sha(file)
    for key in ["runtime.json", "comparison_diff.json"]:
        hashes[str(folder / key)] = sha(folder / key)
    save(folder / "hashes.json", hashes)
    save(folder / "experiment.json", meta)
    save(
        folder / "contract.sha256", {k: sha(folder / k) for k in ["experiment.json", "hashes.json"]}
    )
    verify_contract(folder)
    start = now()
    (folder / "started.txt").write_text(start)
    with (folder / "results.jsonl").open("x") as f:
        for item in index:
            try:
                z = check(dest, item)
                f.write(json.dumps(z) + "\n")
                f.flush()
                print(z["dataset"], z["episode"], flush=True)
            except Exception:
                save(
                    folder / ("error_" + item["source_id"] + ".json"),
                    dict(error=traceback.format_exc(), end=now()),
                )
                print(traceback.format_exc(), flush=True)
    verify_contract(folder)
    save(
        folder / "timing.json",
        dict(created=created, start=start, end=now(), total_s=time.monotonic() - t),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
