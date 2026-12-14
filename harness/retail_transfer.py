"""Transfer the complete frozen R02-48 opening recipe to other eligible R02 sources."""

from pathlib import Path
from retail import ANCHOR, SCREEN
from tools.retail_start import build as opening
from sonic_transfer.common import read, require, sha

HERE = Path(__file__).resolve().parent
BASE = ANCHOR.with_name("20261214_0551_humano_replay")
CASE = BASE / "cases/dojo_R02-48-opening"


def ranked_sources():
    return sorted(
        (
            v
            for v in read(SCREEN)["rows"]
            if v.get("elbow_gap_p10") is not None and v["closure"] > 100 and v["episode"] != 48
        ),
        key=lambda v: (v["peak_lateral_speed"], v["episode"]),
    )


def build(out, ep):
    ranking = ranked_sources()
    (rank,) = [i for i, v in enumerate(ranking, 1) if v["episode"] == ep]
    r, q, b, h = opening(out, ep)
    info = ranking[rank - 1]
    require(info["sha256"] == sha(r["raw"]) and info["closure"] == r["closure"], "screen mismatch")
    r.update(transfer_rank=rank, reference_peak_lateral_speed=info["peak_lateral_speed"])
    return r, q, b, h


def check(folder, record, files):
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "R02-48 contract")
    parent = read(BASE / "experiment.json")
    frozen = read(BASE / "hashes.json")
    audit = read(BASE / "execution_audit.json")
    replay = CASE / "try01/replay.json"
    cert = read(replay)
    require(
        audit["passed"]
        and audit["cases"][CASE.name]["selected"] == "try01"
        and cert["certified"]
        and cert["exact"]
        and all(cert["matched"].values())
        and not cert["basket_review"]["warnings"]
        and not cert["basket_fidelity"]["flags"],
        "missing certified opening",
    )
    files.extend(
        [
            BASE / k
            for k in ("contract.sha256", "experiment.json", "hashes.json", "execution_audit.json")
        ]
        + [replay]
    )
    for p in [
        BASE / "physics.json",
        CASE / "profile.json",
        CASE / "scene.xml",
        SCREEN,
        *(
            HERE / k
            for k in (
                "retail.py",
                "gates.py",
                "dynamics.py",
                "tools/retail_start.py",
                "tools/review_basket.py",
                "tools/precision.py",
                "tools/retail_screen.py",
            )
        ),
    ]:
        from dynamics_guard import verify_input

        verify_input(p, frozen, BASE, record, files)
        files.append(p)
    require(
        all(record[k] == parent[k] for k in ("runtime", "control", "metrics", "budget"))
        and record["pipeline"]["basket_publication"] == parent["pipeline"]["basket_publication"]
        and record["physics"]["acceptance_thresholds"]
        == parent["physics"]["acceptance_thresholds"],
        "opening setup",
    )
    prior = read(CASE / "profile.json")
    for r in record["cases"]:
        c = folder / "cases" / r["name"]
        spec = read(c / "profile.json")
        require(
            all(
                spec[k] == prior[k]
                for k in (
                    "source",
                    "task",
                    "code",
                    "runtime_task",
                    "instruction",
                    "revision",
                    "target",
                    "side",
                    "bar",
                    "deck",
                    "reference",
                    "grip_axis_m",
                    "opening_ticks",
                    "initial_sha",
                    "prefix",
                    "tail",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and spec["raw_sha"] != prior["raw_sha"]
            and spec["transfer_rank"] > 0,
            "only source can vary",
        )
        require(
            sha(c / "scene.xml") == sha(CASE / "scene.xml")
            and read(folder / "physics.json")[c.name] == read(BASE / "physics.json")[CASE.name],
            "basket scene",
        )
    record["purpose"].update(
        baseline_paths=[str(CASE)],
        hypothesis="Can the complete certified single-closure basket recipe transfer unchanged to further R02 demonstrations?",
        planned_changes=[
            "Only source episode, its reference duration, body and finger targets and measured projection vary. Sample low lateral finger speed first by precomputed reference FK. Unchanged opening, nominal reset, G search, native gates, strict local fidelity, tilt veto and independent certification. No source latent or learning. Coverage only."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "retail_transfer.ranked_sources, tools.retail_start.build, retail.project"
    )
