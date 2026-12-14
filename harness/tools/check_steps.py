from stance_path import *
from step_path import walking

day = ROOT / "experiments/2026-12/13"
b = np.load(day / "20261213_2130_humano_replay/cases/hiw_8-11-lift-g78/input.npz")["body"]
m = mj.MjModel.from_xml_path(str(R))
for height in [0.042, 0.07]:
    x, log = walking(m, b, height, [(298, 665), (773, 941)])
    print(log)
    describe(m, b, x)
    print("max jump at", np.argmax(abs(np.diff(x[:, 7:19], axis=0)).max(axis=1)))
