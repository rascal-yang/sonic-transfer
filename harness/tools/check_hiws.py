from pathlib import Path
import sys, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters import cases
from hiw_intake import inspect, model
import numpy as np

for case, f, args in cases(sys.argv[1:]):
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)
        row, q, b, h = f(p, *args)
        print(row["source_seconds"], row["aperture_calibration"])
        for r in inspect(model(p), row, q, b, h):
            print(
                r["tick"],
                np.mean(r["digits"], axis=0).round(3),
                np.round(r["wrist"], 3),
                [(a, b, round(d, 3)) for a, b, d in r["contacts"]][:4],
                round(np.max(abs(r["bias_compensation"])), 3),
            )
