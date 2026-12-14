from pathlib import Path
import sys, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag import build

for arg in sys.argv[1:]:
    with tempfile.TemporaryDirectory() as d:
        row, q, b, h = build(Path(d), arg)
        print(arg, row["ik_plan"], flush=True)
