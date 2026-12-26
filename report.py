#!/usr/bin/env python3
"""Feeding strength report of the two analysed net pens (箱網1, 箱網2), from stream_viewer/.

The feeding strength is the splash model's feeding probability (0.5 intensity + 0.3 density +
0.2 count), per second. Both cameras are listed; the adopted value is the drone's where it sees
the pen and otherwise the dog's.

Usage (engine python, after build_viewer.py): report.py [--out DIR]
Also lists, per pen, the stretches in which the fish are still eating or the next feed can be
given (feeding.py's rule).

Writes DIR/report.md, strength.png, feeding.png and strength_per_second.csv.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import feeding

ROOT = Path(__file__).resolve().parent
CAMERAS = {"drone": "空拍", "dog": "機器狗"}
ANSWERS = {feeding.FEED: ("可投料", "#2ecc71"), feeding.HOLD: ("不可投料", "#e0533d")}
ADOPTED = "採用"
STRONG, WEAK = 0.5, 0.2  # WEAK is splash/feeding_class.py's "not feeding" level
WINDOW_S = 10  # of the strongest stretch


def per_second(pens: dict, scene: dict, pen: int) -> pd.DataFrame:
    """One row per second of the shared clock: each camera's mean strength of one pen (NaN while
    it does not see the pen) and the adopted value with its source."""
    series = {}
    for name, label in CAMERAS.items():
        track = pens[name]
        values = np.array([np.nan if p is None else p for p in track["pens"][pen]["prob"]])
        second = (np.array(track["t"]) + scene["cameras"][name]["start"]).astype(int)
        series[label] = pd.Series(values).groupby(second).mean()
    table = pd.DataFrame(series)
    table = table.reindex(range(table.index.max() + 1))
    table[ADOPTED] = table["空拍"].fillna(table["機器狗"])
    table["來源"] = np.where(table["空拍"].notna(), "空拍", np.where(table["機器狗"].notna(), "機器狗", ""))
    return table


def summary(values: pd.Series, clock) -> list:
    """Cells of one row of the summary table."""
    seen = values.dropna()
    if seen.empty:
        return ["0"] + ["—"] * 6
    rolling = values.rolling(WINDOW_S, min_periods=WINDOW_S - 2).mean()
    strongest = "—"
    if rolling.notna().any():
        end = int(rolling.idxmax())
        strongest = f"{clock(end - WINDOW_S + 1)}–{clock(end)}（{rolling.max():.2f}）"
    return [str(len(seen)), f"{seen.mean():.2f}", f"{seen.median():.2f}", f"{seen.quantile(0.9):.2f}",
            f"{(seen >= STRONG).mean():.0%}", f"{(seen <= WEAK).mean():.0%}", strongest]


def markdown(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def plot(tables: list, names: list, start: datetime, path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC"]
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(len(tables) + 1, 1, figsize=(15, 3.6 * (len(tables) + 1)), sharex=True)
    times = [start + timedelta(seconds=int(s)) for s in tables[0].index]
    smooth = lambda values: values.rolling(5, center=True, min_periods=1).mean().where(values.notna())
    for axis, table, name in zip(axes, tables, names):
        axis.plot(times, smooth(table["空拍"]), color="#d62728", label="空拍")
        axis.plot(times, smooth(table["機器狗"]), color="#8c4fd6", label="機器狗")
        axis.set_title(f"{name}：兩台相機的搶食強度")
    for table, name, colour in zip(tables, names, ("#ff8c1a", "#2f6fe4")):
        axes[-1].plot(times, smooth(table[ADOPTED]), color=colour, label=name)
    axes[-1].set_title("兩口比較（採用值：空拍看得到用空拍，否則用機器狗）")
    for axis in axes:
        axis.axhline(STRONG, color="#888", linestyle="--", linewidth=0.8)
        axis.axhline(WEAK, color="#888", linestyle=":", linewidth=0.8)
        axis.set_ylim(0, 1)
        axis.set_ylabel("搶食強度")
        axis.legend(loc="upper right")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_feeding(pens: dict, names: list, start: datetime, path: Path) -> None:
    """Each camera's splash cover of each pen over the stretches of its answers."""
    figure, axes = plt.subplots(len(names) * len(CAMERAS), 1, figsize=(15, 2.6 * len(names) * len(CAMERAS)),
                                sharex=True)
    at = lambda second: start + timedelta(seconds=int(second))
    rows = [(k, name, camera, label) for k, name in enumerate(names) for camera, label in CAMERAS.items()]
    for axis, (k, name, camera, label) in zip(axes, rows):
        decision = pens[camera]["feeding"][k]
        times = [at(s) for s in range(len(decision["cover"]))]
        axis.plot(times, [np.nan if c is None else c * 100 for c in decision["cover"]], color="#333", linewidth=1.2)
        for first, last, state in feeding.intervals(decision):
            axis.axvspan(at(first), at(last + 1), color=ANSWERS[state][1], alpha=0.3, linewidth=0)
        for level in ("low", "high"):
            axis.axhline(feeding.RULE[level] * 100, color="#888", linestyle="--", linewidth=0.8)
        axis.set_title(f"{name}・{label}（紅底＝不可投料，綠底＝可投料）")
        axis.set_ylabel("水花覆蓋 %")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    pens = json.loads((ROOT / "stream_viewer/pens.json").read_text())
    scene = json.loads((ROOT / "stream_viewer/scene.json").read_text())
    start = datetime.strptime(f"2026-11-05 {scene['clock']}", "%Y-%m-%d %H:%M:%S")
    clock = lambda second: (start + timedelta(seconds=int(second))).strftime("%H:%M:%S")
    names = [f"箱網{k + 1}" for k in range(len(pens["pens"]))]
    boxes = [f"{name} = 白色箱子 " + "、".join(f"#{n}" for n in pen["boxes"]) for name, pen in zip(names, pens["pens"])]
    tables = [per_second(pens, scene, k) for k in range(len(names))]
    length = max(len(t) for t in tables)
    tables = [t.reindex(range(length)) for t in tables]
    args.out.mkdir(parents=True, exist_ok=True)

    for k, table in enumerate(tables):
        for camera, label in CAMERAS.items():
            decision = pens[camera]["feeding"][k]
            table[f"{label}水花覆蓋%"] = (pd.Series(decision["cover"], dtype=float) * 100).round(1)
            table[f"{label}投料"] = pd.Series([ANSWERS[s][0] if s else "" for s in decision["state"]])
    joined = pd.concat({name: table for name, table in zip(names, tables)}, axis=1)
    joined.columns = [f"{name}_{column}" for name, column in joined.columns]
    joined.insert(0, "時間", [clock(s) for s in joined.index])
    joined.round(3).to_csv(args.out / "strength_per_second.csv", index=False, encoding="utf-8-sig")
    plot(tables, names, start, args.out / "strength.png")
    plot_feeding(pens, names, start, args.out / "feeding.png")
    timing, agreement = [], []
    for k, name in enumerate(names):
        for camera, label in CAMERAS.items():
            timing += [[name, label, f"{clock(first)}–{clock(last)}", str(last - first + 1), ANSWERS[state][0]]
                       for first, last, state in feeding.intervals(pens[camera]["feeding"][k])]
        both = [(a, b) for a, b in zip(*(pens[camera]["feeding"][k]["state"] for camera in CAMERAS)) if a and b]
        agreement.append([name, str(len(both)), f"{sum(a == b for a, b in both) / len(both):.0%}" if both else "—",
                          str(sum((a, b) == (feeding.FEED, feeding.HOLD) for a, b in both)),
                          str(sum((a, b) == (feeding.HOLD, feeding.FEED) for a, b in both))])
    rule = feeding.RULE

    overall = [[name, label, *summary(table[label], clock)]
               for name, table in zip(names, tables) for label in (ADOPTED, *CAMERAS.values())]
    both = []
    for name, table in zip(names, tables):
        pair = table[["空拍", "機器狗"]].dropna()
        difference = (pair["機器狗"] - pair["空拍"])
        both.append([name, str(len(pair))] + (["—"] * 4 if pair.empty else [
            f"{pair['空拍'].mean():.2f}", f"{pair['機器狗'].mean():.2f}", f"{difference.abs().median():.2f}",
            f"{(difference.abs() > 0.2).mean():.0%}"]))
    minutes = []
    for first in range(0, length, 60):
        row = [f"{clock(first)}–{clock(min(first + 59, length - 1))}"]
        for table in tables:
            part = table.iloc[first:first + 60]
            seen = part[ADOPTED].dropna()
            if seen.empty:
                row.append("—")
            else:
                dog = (part["來源"] == "機器狗").sum()
                row.append(f"{seen.mean():.2f}（{len(seen)} 秒" + (f"，其中狗 {dog}" if dog else "") + "）")
        minutes.append(row)

    text = [
        "# 箱網1、箱網2 搶食強度分析",
        f"2026-11-05 {clock(0)}–{clock(length - 1)}。" + "；".join(boxes) + "。",
        "搶食強度是水花模型的投餵機率（0–1）＝ 0.5×強度 ＋ 0.3×密度 ＋ 0.2×塊數，每秒平均。"
        f"「強」指 ≥{STRONG}，「弱」指 ≤{WEAK}。",
        "## 投料時機",
        f"水花覆蓋率（水花佔箱網水面的比例）低於 {rule['low']:.0%} 持續 {rule['low_s']} 秒＝可投料；"
        f"高於 {rule['high']:.0%} 持續 {rule['high_s']} 秒＝不可投料（魚還在吃）；兩者之間維持原判斷。"
        "空拍與機器狗各自判斷，只用當下以前的畫面，可即時執行。",
        "![投料時機](feeding.png)",
        markdown(["箱網", "相機", "時間區間", "秒數", "判斷"], timing),
        "### 兩台相機的判斷是否一致",
        markdown(["箱網", "兩台都有判斷的秒數", "一致比例", "空拍可投／狗不可投（秒）", "空拍不可投／狗可投（秒）"], agreement),
        "## 搶食強度曲線",
        "![搶食強度曲線](strength.png)",
        "## 整段統計",
        "「採用」＝空拍看得到該口時用空拍，否則用機器狗。",
        markdown(["箱網", "來源", "有畫面秒數", "平均", "中位數", "P90", "強的時間", "弱的時間",
                  f"最強 {WINDOW_S} 秒（平均）"], overall),
        "## 每分鐘平均（採用值）",
        markdown(["時間", *names], minutes),
        "## 兩台相機同時看到時的差異",
        markdown(["箱網", "同時看到秒數", "空拍平均", "機器狗平均", "差距中位數", "差超過 0.2 的時間"], both),
        "## 使用限制",
        "- 投料門檻是依這一支影片的水花分布訂的，沒有實際投料紀錄可驗證；換場域、魚量或拍攝角度要重新確認。\n"
        "- 沒有人工標註的真值，數值只適合看相對變化，不能當投餵量。模型的機率分布來自另一組固定視角的資料。\n"
        "- 兩台相機的分數不一致，不要混著比。機器狗畫面沒有去反光，逆光時分數偏高；空拍有去反光，可能扣掉部分真水花。\n"
        "- 採用值在來源切換處可能跳動，跳動不代表魚的行為改變。\n"
        "- 某口超過一半不在畫面內時該相機不給分，所以各口、各相機的有畫面秒數不同。",
    ]
    (args.out / "report.md").write_text("\n\n".join(text) + "\n")
    print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
