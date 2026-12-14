"""Campaign admission is frozen before simulation. Older records retain their original gates."""

from sonic_transfer.common import read, require

PHYSICAL = "physical_v1"
STRICT = "strict"
TASKS = {"marker", "carton", "basket", "warehouse", "faucet", "bottle", "can", "cycle"}


def policy(config):
    name = config.get("admission", STRICT)
    require(name in (PHYSICAL, STRICT), "unknown admission policy")
    return name


def frozen_policy(root):
    record = read(root / "experiment.json")
    name = policy(record["pipeline"])
    if name == PHYSICAL:
        clock = record["budget"]["trajectory"]
        require(clock.get("campaign") and policy(clock) == name, "unbound physical policy")
        (row,) = record["cases"]
        require(row["task"] in TASKS and not row.get("proxy"), "unsupported physical task")
    return name


def physical_pass(a):
    return bool(
        a["status"] == "complete"
        and a["physical"]
        and a["frames"] == a["expected"] > 0
        and a["steps"] == 4 * a["frames"]
    )


def apply(a, name):
    """Keep the measured quality, flags and task checks intact for diagnostics."""
    if name == PHYSICAL:
        a["admission"] = name
        a["accepted"] = physical_pass(a)


def precheck_pass(a):
    return policy(a) == PHYSICAL or not a["strict_precheck"]["issues"]


def certified(a, replay, name):
    if not (
        replay["certified"]
        and replay["exact"]
        and replay["matched"]
        and all(replay["matched"].values())
        and a["accepted"]
        and a["physical"]
        and policy(a) == policy(replay) == name
    ):
        return False
    if name == PHYSICAL:
        from campaign import MATCH

        fields = MATCH + ["flags", "deformation", "strict_precheck", "admission"]
        return (
            all(replay["matched"].get(k) and replay[k] == a[k] for k in fields)
            and physical_pass(a)
            and physical_pass(replay)
            and replay["accepted"]
            and a["integration_sha"] == replay["integration_sha"]
            and a["strict_precheck"] == replay["strict_precheck"]
        )
    return a["quality"] and not a["flags"]
