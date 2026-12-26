"""When to feed again, from the splash left in each pen. Each camera answers on its own.

Per second of the shared clock: the share of the pen's water covered by splash. While there is plenty
of splash the fish are still eating (do not feed); once it stays next to nothing the next feed can be
given; in between the last answer holds. Only past seconds are used.
"""
import numpy as np
import pandas as pd

RULE = {"low": 0.02, "low_s": 5,  # below `low` for `low_s` seconds: feed
        "high": 0.05, "high_s": 2,  # above `high` for `high_s` seconds: do not feed
        "gap_s": 5}  # pen out of view longer than this: the answer is forgotten
FEED, HOLD = "feed", "hold"


def decide(track: dict, start: float, pen: int, length: int) -> dict:
    """One camera's splash cover of one pen and its answer per second (None while unknown).
    `track` is a pens.analyse() result, `start` the camera's start on the shared clock and `length`
    the seconds of that clock."""
    second = (np.array(track["t"]) + start).astype(int)
    cover = np.array([np.nan if c is None else c for c in track["pens"][pen]["cover"]])
    covers = pd.Series(cover).groupby(second).mean().reindex(range(length))
    states, answer, low, high, gap = [], None, 0, 0, 0
    for cover in covers:
        if np.isnan(cover):
            gap, low, high = gap + 1, 0, 0
            if gap > RULE["gap_s"]:
                answer = None
            states.append(None)
            continue
        gap = 0
        low = low + 1 if cover < RULE["low"] else 0
        high = high + 1 if cover > RULE["high"] else 0
        if low >= RULE["low_s"]:
            answer = FEED
        elif high >= RULE["high_s"]:
            answer = HOLD
        states.append(answer)
    return {"cover": [None if np.isnan(c) else round(float(c), 4) for c in covers], "state": states}


def intervals(decision: dict) -> list:
    """(first second, last second, state) of every run of one answer."""
    runs = []
    for second, state in enumerate(decision["state"]):
        if state is None:
            continue
        if runs and runs[-1][1] == second - 1 and runs[-1][2] == state:
            runs[-1][1] = second
        else:
            runs.append([second, second, state])
    return [tuple(run) for run in runs]
