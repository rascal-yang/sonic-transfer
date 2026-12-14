"""Apply the paired LocoManiLab closed-direction hinge runtime profile."""

from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from sources import E, HINGE
from sonic_transfer.common import read, require, sha
from sonic_transfer.source import model
from cycle_approach import build as avoid, parent as anchor
from lid_cycle import base

tasks = E / "humanoid_benchmark/robocasa/environments/ithor_bathroom/tasks"
spec = tasks / "articulation.py"
cycles = tasks / "composite/articulation_cycles.py"


def origin(lane):
    require(lane in ("heft", "sonic", "almi"), "fixture lane")
    if lane == "almi":
        return base.parent / "20261213_1954_humano_replay/cases/loco_almi"
    return anchor.parent / "20261214_0207_humano_replay/cases" / f"loco_{lane}-avoid6"


def configured(path):
    tree = ET.parse(path)
    (joint,) = [j for j in tree.iter("joint") if j.get("name") == HINGE]
    require(
        joint.get("range") == "-1.51844 -0.303688"
        and joint.get("damping") == "0.1"
        and joint.get("frictionloss") == "0.1",
        "historic hinge",
    )
    joint.set("damping", "0.5")
    joint.set("frictionloss", "0.6")
    return ET.tostring(tree.getroot())


def build(out, lane):
    from adapters import locobuild

    if lane == "almi":
        r, q, b, h = locobuild(out, lane)
    else:
        r, q, b, h = avoid(out, lane, 6)
    xml = out / "scene.xml"
    xml.write_bytes(configured(xml))
    r.setdefault("inputs", []).extend([str(spec), str(cycles)])
    r.update(
        hinge_profile="stable_close",
        prediction="Check the same source transfer with the closed-direction hinge resistance from the task runtime. The robot may fail to initiate closure or reopen under load.",
    )
    r["reference"] += (
        " Retain control references. Apply _StableCloseToiletLid hinge resistance at reset."
    )
    return r, q, b, h


def match(folder, record, files):
    rows = record["cases"]
    parent = origin(rows[0]["lane"]).parents[1]
    require(
        all(
            r.get("hinge_profile") == "stable_close" and origin(r["lane"]).parents[1] == parent
            for r in rows
        ),
        "one hinge baseline",
    )
    for k, h in read(parent / "contract.sha256").items():
        require(sha(parent / k) == h, "baseline contract")
    prev = read(parent / "experiment.json")
    frozen = read(parent / "hashes.json")
    require(
        read(parent / "execution_audit.json")["passed"]
        and sha(parent / "physics.json") == frozen[str(parent / "physics.json")],
        "baseline audit",
    )
    files.extend(
        parent / k
        for k in (
            "experiment.json",
            "hashes.json",
            "contract.sha256",
            "execution_audit.json",
            "physics.json",
        )
    )
    if rows[0]["lane"] != "almi":
        record["control"]["stage_interfaces"][0].update(
            ik_used=True,
            target_source="Mode0 with measured quaternion and offline right arm wrist IK, rejoin 5 ticks before initial lid contact of matched direct run.",
        )
    gates = record["physics"]["acceptance_thresholds"]
    require(
        prev["control"] == record["control"]
        and prev["budget"] == record["budget"]
        and prev["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
        and prev["physics"]["pd_parameters"]
        == json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda v: v.tolist()))
        and all(
            prev["physics"]["acceptance_thresholds"][k] == v
            for k, v in gates.items()
            if k not in ("marker", "bottle", "bin")
        ),
        "control or gates",
    )
    for r in rows:
        old = origin(r["lane"])
        new = folder / "cases" / r["name"]
        for k in ("input.npz", "reference.npz", "scene.xml", "profile.json"):
            require(sha(old / k) == frozen[str(old / k)], "baseline input")
            files.append(old / k)
        prior = read(old / "profile.json")
        require(
            all(
                prior[k] == r[k]
                for k in (
                    "lane",
                    "task",
                    "raw_sha",
                    "revision",
                    "episode",
                    "body_sha",
                    "hand_sha",
                    "initial_sha",
                    "ticks",
                    "tail",
                    "prefix",
                )
            )
            and sha(old / "reference.npz") == sha(new / "reference.npz")
            and (new / "scene.xml").read_bytes() == configured(old / "scene.xml"),
            "hinge-only changes",
        )
        m = model(new)
        j = int(m.joint(HINGE).dofadr[0])
        phy = read(parent / "physics.json")[old.name]
        require(phy["dof_damping"][j] == 0.1 and m.dof_frictionloss[j] == 0.6, "hinge")
        phy["dof_damping"][j] = 0.5
        require(phy == read(folder / "physics.json")[new.name], "physics drift")
    record["purpose"].update(
        baseline_paths=[str(parent)],
        hypothesis=rows[0]["prediction"],
        planned_changes=[
            "Replace only the fixture joint resistance profile as a unit. _StableCloseToiletLid._setup_scene applies damping max(.1,.5) and frictionloss max(.1,.6). Unchanged 20 percent stop, 100 percent start, PD, movement, token generation, acceptance, scene, and same XY schedule per lane. Compare task runtime configuration only. No inference on individual coefficients. Additional contact reporting and ALMI publication review."
        ],
    )
    record["metrics"]["cycle_review"] = read(anchor / "experiment.json")["metrics"]["cycle_review"]
    record["physics"]["hinge_runtime"] = dict(
        joint=HINGE,
        damping=0.5,
        frictionloss=0.6,
        limits=[-1.51844, -0.303688],
        sources={str(p): sha(p) for p in (spec, cycles)},
    )
    files.append(anchor / "experiment.json")
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "cycle_fixture.py paired fixture configuration, no prompt"
    )
