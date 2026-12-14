from pathlib import Path
import sys, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag import *

for key in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as tmp:
        row, q, b, h = build(Path(tmp), key)
        print(key, row["reference_change"])
        for e in read(Path(tmp) / "static_contact.json"):
            print(
                e["tick"],
                np.mean(e["digits"], axis=0).round(3),
                round(e["residual"], 5),
                len(e["contacts"]),
            )
