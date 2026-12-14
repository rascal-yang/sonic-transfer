from adapters import *
from sonic_transfer.common import save


def inspect():
    scores = []
    for d in sorted((F / "dojo").glob("???")):
        t = pq.read_table(d / "episode_000000.parquet")
        j = np.stack(t["observation.state"].to_numpy())[:, 29:43].reshape(-1, 2, 7)[
            :, :, [4, 5, 6, 0, 1, 2, 3]
        ]
        h = np.stack(t["action"].to_numpy())[:, 64:].reshape(-1, 2, 7)
        scores.append(
            dict(
                code=d.name,
                api_mae=np.mean(abs(j[3:] - h[:-3])),
                names_mae=np.mean(abs(j[3:] - h[:-3, :, [4, 5, 6, 0, 1, 2, 3]])),
            )
        )
    assert len(scores) == 40 and all(s["api_mae"] < s["names_mae"] for s in scores)
    save(
        HERE / "hand_audit.json",
        dict(
            episodes=scores,
            lag_frames=3,
            api_mae=np.mean([s["api_mae"] for s in scores]),
            names_mae=np.mean([s["names_mae"] for s in scores]),
        ),
    )


if __name__ == "__main__":
    inspect()
