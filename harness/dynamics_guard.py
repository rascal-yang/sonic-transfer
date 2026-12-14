"""Pin active dynamics to the verified branch of a pre-H05 contract."""

from sonic_transfer.common import require, sha


def verify_isolated_soap_additions(old, new):
    """Only H05 code may differ. Require exact bytes outside the audited additions."""
    expected = (
        old.replace(
            "    impacts = {}",
            """    if task == "soap":
        import soap

        soap_ids = soap.binding(m)
        soap_samples = []
    impacts = {}""",
        )
        .replace(
            "            f = np.zeros(5)",
            """            if task == "soap":
                soap_samples.append(soap.sample(m, d, soap_ids))
            f = np.zeros(5)""",
        )
        .replace(
            '        if task == "basket":\n            from retail import evaluate',
            """        if task == "soap":
            a.update(soap.evaluate(m, x, v, soap_samples, sides))
        elif task == "basket":
            from retail import evaluate""",
        )
    )
    require(
        expected == new and new.count('if task == "soap":') == 3, "unexpected change outside soap"
    )


def verify_input(path, frozen, baseline, record, files):
    expected = frozen[str(path)]
    if sha(path) == expected:
        return
    tasks = {r["task"] for r in record["cases"]}
    require(
        path.name == "dynamics.py" and tasks in ({"warehouse"}, {"faucet"}, {"basket"}),
        "input drift " + str(path),
    )
    prev = baseline / "snapshot/sonic-transfer/harness/dynamics.py"
    require(sha(prev) == expected, "wrong archived dynamics")
    verify_isolated_soap_additions(prev.read_bytes().decode(), path.read_bytes().decode())
    task = next(iter(tasks))
    record["pipeline"][task + "_dynamics_check"] = dict(
        old=expected,
        new=sha(path),
        scope=f"Three exact additions guarded by task == soap, unreachable for {task}. Byte equality elsewhere.",
    )
    files.append(prev)
