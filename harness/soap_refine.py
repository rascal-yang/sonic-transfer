"""Paired H05 repairs with the original reference preserved in full."""

from pathlib import Path
import numpy as np
from sonic_transfer.common import ROOT, read, sha, require, digest
from sonic_transfer.source import model
from clearance import vertical


def hand(cmd, measured, a, b, pct):
    require(
        pct in (50, 75) and 0 < a < b < len(measured) and len(cmd) == len(measured) + 100,
        "soap hand scope",
    )
    out = cmd.copy()
    right = out[a + 65 : b + 65, 7:]
    right[:] = (1 - pct / 100) * right + (pct / 100) * measured[a:b, 7:]
    return out


def brake_reference(parent):
    require(
        parent.parents[1].name == "20261214_1017_humano_replay"
        and parent.name.endswith("0958back60"),
        "audited release treatment",
    )
    floor = Path(read(parent / "profile.json")["soap_edit"]["parent"])
    base = Path(read(floor / "profile.json")["soap_edit"]["parent"])
    require(
        base.parents[1].name == "20261214_0936_humano_replay"
        and read(base / "done.json")["selected"] == "try03",
        "source drift trial",
    )
    return base / "try03"


def plan(m, body, hands, measured, row, kind, value, parent=None):
    if kind == "brake":
        from surface_drift import brake

        b, log = brake(m, body, row, brake_reference(parent), value)
        return b, hands, log
    if kind == "floor":
        from surface_drift import standoff

        b, info = standoff(m, body, hands, row["release"] + 65, value)
        return b, hands, info
    if kind == "split":
        from surface_drift import retarget

        require(value in (25, 50, 75, 95), "split percent")
        b, info = retarget(parent, m, body, row, 0.99, value / 100)
        return b, hands, info
    if kind == "slide":
        from surface_drift import retarget

        require(value in (30, 45, 60, 75, 90, 99) and parent is not None, "slide gain")
        b, info = retarget(parent, m, body, row, value / 100)
        return b, hands, info
    if kind == "mix":
        return body, hand(hands, measured, row["closure"], row["release"], value), {}
    n = len(body)
    k = row["closure"] + 65
    l = row["release"] + 65
    if kind == "raise":
        require(value in (2, 4, 6, 8, 12, 20, 28, 36), "raise")
        knots = [
            (0, 0),
            (k - 115, 0),
            (k - 55, value / 1000),
            (k + 45, value / 1000),
            (k + 105, 0),
            (n - 1, 0),
        ]
    elif kind == "land":
        require(value in (20, 30, 40, 50, 60, 70), "landing clearance")
        knots = [
            (0, 0),
            (l - 330, 0),
            (l - 275, value / 1000),
            (l - 120, value / 1000),
            (l - 20, 0),
            (n - 1, 0),
        ]
    elif kind == "back":
        require(value in (40, 60, 80, 95), "back")
        knots = [(0, 0), (l + 6, 0), (l + 40, value / 1000), (n - 1, value / 1000)]
    elif kind == "clear":
        require(value in (30, 50, 70), "clear")
        knots = [(0, 0), (l + 3, 0), (l + 40, value / 1000), (n - 1, value / 1000)]
    else:
        raise ValueError(kind)
    direction = np.array([0.0, 0.0, 1.0])
    if kind == "back":
        from adapters import landmarks

        # Retreat along the projected distal-to-wrist axis of the original hand.
        p = landmarks(m, body[l - 10 : l], hands[l - 10 : l])[:, 1]
        direction = np.mean(p[:, 0] - p[:, 1:3].mean(1), axis=0)
        direction[2] = 0
        require(np.linalg.norm(direction) > 0.05, "unobservable hand heading")
        direction /= np.linalg.norm(direction)
    out, log = vertical(m, body, dict(left=[(0, 0), (n - 1, 0)], right=knots), direction=direction)
    require(np.array_equal(out[:, :29], body[:, :29]), "right wrist only")
    log["direction_world"] = direction.tolist()
    return out, hands, log


def build(out, ep, parent_id, parent_recipe, kind, value):
    from adapters import dojobuild

    row, q, _, _ = dojobuild(out, "H05", ep)
    path = (
        ROOT
        / "experiments/2026-12/14"
        / ("20261214_" + parent_id[:4] + "_humano_replay" + parent_id[4:])
        / "cases"
        / ("dojo_H05-" + str(ep) + parent_recipe)
    )
    with np.load(path / "input.npz") as z, np.load(out / "reference.npz") as ref:
        b, h, log = plan(model(out), z["body"], z["hands"], ref["measured"], row, kind, value, path)
    row.update(
        soap_edit=dict(parent=str(path), kind=kind, value=value, ik=log),
        prediction={
            "brake": "Oppose signed on-counter drift along its principal displacement from the same demonstration. Hold the final offset to avoid pushing the bottle back.",
            "mix": "Reduce closure force by mixing measured right finger angles at source timestamps only during closure. Keep original release.",
            "raise": "Provide right thumb clearance over countertop via right wrist elevation around closure.",
            "back": "Retreat from the upright bottle along the original horizontal finger-to-wrist direction after the fingers begin to open.",
            "floor": "Delay loaded touchdown with a smoothed minimum right wrist height based on upright support and limit late wrist descent.",
            "split": "Share drift correction between pre-contact and release. Keep the shifted reference until the hand is withdrawn.",
            "slide": "Compensate projected post-lift counter drift from the certified parent using the right wrist. Preserve the release and withdrawal reference.",
            "land": "Delay counter recontact during rotation via vertical right wrist offset, returning to the same release pose.",
            "clear": "Lift open hand after release to clear pump while leaving bottle on counter.",
        }[kind],
    )
    return row, q, b, h


def freeze(folder, record, files):

    rows = [r for r in record["cases"] if "soap_edit" in r]
    if not rows:
        return
    require(
        len(rows) == len(record["cases"]) and len({r["soap_edit"]["kind"] for r in rows}) == 1,
        "separate soap interventions",
    )
    for r in rows:
        spec = r["soap_edit"]
        kind = spec["kind"]
        parent = Path(spec["parent"])
        root = parent.parents[1]
        case = folder / "cases" / r["name"]
        for file, h in read(root / "contract.sha256").items():
            require(sha(root / file) == h, "soap contract")
        base = read(root / "experiment.json")
        hashes = read(root / "hashes.json")
        audit = read(root / "execution_audit.json")
        require(
            audit["passed"]
            and audit["cases"][parent.name] == read(parent / "done.json")
            and (
                not audit["cases"][parent.name]["selected"]
                or kind in ("land", "slide", "split", "floor")
            ),
            "use audited misses only",
        )
        require(
            base["budget"] == record["budget"]
            and base["runtime"]["model_hashes"] == record["runtime"]["model_hashes"]
            and all(
                base["physics"][k] == record["physics"][k]
                for k in ["acceptance_thresholds", "pd_parameters", "physics_dt_s", "control_dt_s"]
            ),
            "soap gates",
        )
        for f in [
            root / "physics.json",
            parent / "profile.json",
            parent / "input.npz",
            parent / "reference.npz",
            parent / "scene.xml",
        ]:
            require(sha(f) == hashes[str(f)], "soap input")
            files.append(f)
        files.extend(
            root / k
            for k in ["contract.sha256", "hashes.json", "execution_audit.json", "experiment.json"]
        )
        old = read(parent / "profile.json")
        if kind == "brake":
            anchor = brake_reference(parent)
            floor = Path(old["soap_edit"]["parent"])
            for path in (floor, anchor.parent):
                exp = path.parents[1]
                for k, v in read(exp / "contract.sha256").items():
                    require(sha(exp / k) == v, "anchor contract")
                require(
                    read(exp / "execution_audit.json")["passed"]
                    and all(
                        sha(path / k) == read(exp / "hashes.json")[str(path / k)]
                        for k in ("profile.json", "scene.xml", "reference.npz")
                    )
                    and sha(path / "scene.xml") == sha(case / "scene.xml")
                    and sha(path / "reference.npz") == sha(case / "reference.npz"),
                    "anchor mismatch",
                )
                files.extend(
                    [
                        exp / k
                        for k in (
                            "contract.sha256",
                            "experiment.json",
                            "execution_audit.json",
                            "hashes.json",
                        )
                    ]
                    + [
                        path / k
                        for k in ("profile.json", "done.json", "scene.xml", "reference.npz")
                    ]
                )
            proof = read(parent / "try01/result.json")
            require(
                proof["physical"]
                and proof["quality"]
                and proof["soap_contact"]["flags"] == ["pickup.tangent_m"],
                "expected isolated drift",
            )
            files.extend(
                [anchor / "replay.json", anchor / "frames.npz", parent / "try01/result.json"]
            )
            record["pipeline"]["fixed_windows"] = (
                "Diagnostic only. Source closure and release, 0936 lift 1013, recontact 1105 and early sliding end 1160. Not new event detections."
            )
        if kind in ("land", "slide", "split", "floor"):
            from tools.contact_quality import issues, measure

            selected = audit["cases"][parent.name]["selected"]
            require(selected, "missing soap parent certificate")
            trial = parent / selected
            cert = read(trial / "replay.json")
            with np.load(trial / "frames.npz") as data:
                states = data["qpos"]
            evidence = measure(model(parent), old, states)
            require(
                cert["certified"]
                and cert["exact"]
                and all(cert["matched"].values())
                and digest(states) == cert["trace_sha"]
                and issues("soap", evidence) == ["pickup.tangent_m"],
                "expected sliding parent",
            )
            files.extend([trial / "replay.json", trial / "frames.npz"])
            record["pipeline"]["soap_placement_review"] = dict(
                parent=evidence,
                limit_m=0.04,
                scope="all supported motion and last 50 release ticks",
            )

        require(
            all(
                r[k] == old[k]
                for k in (
                    "raw_sha",
                    "episode",
                    "initial_sha",
                    "prefix",
                    "tail",
                    "ticks",
                    "release",
                    "closure",
                    "source_token_copy",
                    "source_token_mix",
                    "revision",
                    "runtime_task",
                )
            )
            and sha(case / "scene.xml") == sha(parent / "scene.xml")
            and read(root / "physics.json")[parent.name]
            == read(folder / "physics.json")[r["name"]],
            "soap scene",
        )
        with (
            np.load(parent / "reference.npz") as src,
            np.load(case / "reference.npz") as ref,
            np.load(parent / "input.npz") as z,
        ):
            require(
                all(np.array_equal(src[k], ref[k]) for k in ("pose", "measured")), "source changed"
            )
            b, h, _ = plan(
                model(case), z["body"], z["hands"], ref["measured"], r, kind, spec["value"], parent
            )
            require(digest(b) == r["body_sha"] and digest(h) == r["hand_sha"], "soap plan drift")
        if str(root) not in record["purpose"]["baseline_paths"]:
            record["purpose"]["baseline_paths"].append(str(root))
    record["purpose"]["planned_changes"].append(
        "Compared with the exact soap_edit.parent in each case, only "
        + {
            "brake": "right wrist IK opposite the 0936 certified counter displacement, starting after lift, holding final compensation after release. Percent per case. Hand commands unchanged.",
            "mix": "right command mix with measured fingers from closure inclusive to release exclusive, percent per case.",
            "raise": "right wrist reference height around closure by offline IK, millimeters and knots in soap_edit.",
            "back": "right wrist horizontal withdrawal by offline IK, millimeters, direction and knots in soap_edit.",
            "floor": "right wrist IK height envelope in meters, fitted to parent upright and withdrawal heights. Floor during late transport in cm by case, .938 at release and .920 on withdrawal. Existing full sliding veto during G.",
            "split": "right wrist planar IK on the same 99% drift curve, move the anchor toward the first contact by the indicated percent, keep the offset until release+36 and taper to zero at +64. Existing sliding check during G.",
            "slide": "right wrist planar IK offset of the projected remaining counter drift, smoothed sigma 6 ticks. Preserve release reference, time, hands and acceptance. Recheck existing 4 cm contact path gate during placement as in 0942.",
            "land": "right wrist height via offline IK over the pre-release window. Delta in mm with timing and residuals in soap_edit. Repeat the existing post-export contact check during G to continue after sliding misses.",
            "clear": "right wrist withdrawal height after release by offline IK, millimeters and knots in soap_edit.",
        }[kind]
        + " Reproject G from the new executed tape. Additional last robot contact and peak timing diagnostics. No changes to acceptance or timing."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "soap_refine.py, deterministic; no prompt"
    )
    if any(
        k in r["name"]
        for r in rows
        for k in ("raise", "clear", "back", "land", "slide", "split", "floor")
    ):
        record["control"]["stage_interfaces"][0].update(
            ik_used=True,
            target_source="Source with offline right wrist IK. Measured quaternion mode0, no online IK.",
        )
        record["metrics"]["endpoint_error_definition"] = (
            "Peak offline wrist position/rotation residual in soap_edit. Physical release and support per soap.py."
        )
