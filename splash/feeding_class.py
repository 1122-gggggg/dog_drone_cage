#!/usr/bin/env python3
"""Feeding analysis of one splash_detect.py result: feeding peaks, pauses, shocks and trend.

Usage (splash environment): feeding_class.py DIR --fps FPS --start-time "2026-11-05 14:42:59"
DIR holds flow_info.csv and flow_prob.csv. Writes summary.json and three plots into DIR.
The start time is the wall-clock time of the first frame and only labels the plots.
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
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression


def groups(frames, gap, min_length):
    """Frames of the runs (neighbours at most `gap` apart) longer than `min_length`."""
    runs = []
    for f in frames:
        if runs and f - runs[-1][-1] <= gap:
            runs[-1].append(f)
        else:
            runs.append([f])
    return [f for run in runs if len(run) > min_length for f in run]


def save_plot(times, lines, path, tick_seconds):
    plt.figure(figsize=(15, 6))
    ax = plt.gca()
    for x, y, style, label in lines:
        ax.plot(x, y, style, label=label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.xaxis.set_major_locator(mdates.SecondLocator(bysecond=range(0, 60, tick_seconds)))
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right", fontsize=8)
    plt.legend()
    plt.savefig(path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--start-time", required=True, help="YYYY-MM-DD HH:MM:SS of the first frame")
    args = parser.parse_args()
    fps = args.fps

    flow_df = pd.read_csv(args.dir / "flow_info.csv")
    prob_df = pd.read_csv(args.dir / "flow_prob.csv")

    # find feeding peak
    flow_pixel = np.array(flow_df["splash_intensity"], dtype=np.float32)
    threshold = np.mean(flow_pixel)
    std = np.std(flow_pixel)
    feed_peak, _ = find_peaks(flow_pixel, height=std + threshold, distance=fps * 10, prominence=threshold)
    summary_path = args.dir / "summary.json"
    if len(feed_peak) == 0:
        summary_path.write_text(json.dumps({"peaks": [], "not_feeding": [], "shock": []}) + "\n")
        print("no feeding peak found")
        return

    # feed time
    if len(feed_peak) > 1:
        mean_feed_time = (feed_peak[-1] - feed_peak[0]) / (len(feed_peak) - 1)
    else:
        mean_feed_time = fps * 10  # Default to 10 seconds if only one peak
    sub = flow_pixel[0:feed_peak[0]]
    start_feed_frame = int(feed_peak[0] - np.argmin(sub))
    sub = flow_pixel[feed_peak[-1]:min(feed_peak[-1] + int(mean_feed_time), len(flow_pixel))]
    end_feed_frame = int(feed_peak[-1] + np.argmin(sub))

    # feeding data
    feeding = slice(start_feed_frame, end_feed_frame + 1)
    intensity = flow_df["splash_intensity"].to_numpy(np.float32)[feeding]
    densities = flow_df["splash_density"].to_numpy(np.float32)[feeding]
    distances = flow_df["mask_distance"].to_numpy(np.float32)[feeding]
    box_pixel = flow_df["box_pixels"].to_numpy(np.float32)[feeding]
    prob_intensity = prob_df["splash_intensity"].to_numpy(np.float32)[feeding]
    prob_num = prob_df["num_splashes"].to_numpy(np.float32)[feeding]
    prob_all = np.array(0.5 * prob_df["splash_intensity"] + 0.3 * prob_df["splash_density"]
                        + 0.2 * prob_df["num_splashes"], dtype=np.float32)
    prob = prob_all[feeding]

    # feed rule & check
    not_feeding_frame = []
    shock_frame = []
    for f in range(len(intensity)):
        # not feeding
        if prob[f] <= 0.2:
            if intensity[f] == 0 or densities[f] == 0:
                not_feeding_frame.append(start_feed_frame + f)
        # shock
        elif prob[f] > 0.7 and prob_intensity[f] > 0.7 and prob_num[f] < 0.5:
            if distances[f] > (np.sqrt(box_pixel[f] * 2) / 3):
                shock_frame.append(start_feed_frame + f)
    skipfeed_groups = groups(not_feeding_frame, fps / 5, fps / 2)
    skipshock_groups = groups(shock_frame, fps / 5, 10)

    start_time = datetime.strptime(args.start_time, "%Y-%m-%d %H:%M:%S")
    times_all = np.array([start_time + timedelta(seconds=i / fps) for i in range(len(flow_pixel))])
    times = times_all[feed_peak]

    # feeding slope
    t = ((feed_peak - feed_peak[0]) / fps).reshape(-1, 1)
    model = LinearRegression().fit(t, flow_pixel[feed_peak])
    pred_y = model.predict(t)
    freq = len(feed_peak) / max((end_feed_frame - start_feed_frame) / fps, 1 / fps)

    summary = {
        "start_frame": start_feed_frame, "end_frame": end_feed_frame, "peaks": feed_peak.tolist(),
        "not_feeding": [int(f) for f in skipfeed_groups], "shock": [int(f) for f in skipshock_groups],
        "feeding_median": float(np.median(prob)), "feeding_p10": float(np.percentile(prob, 10)),
        "feeding_p90": float(np.percentile(prob, 90)), "feeding_freq": float(freq),
        "feeding_slope": float(model.coef_[0]),
    }
    summary_path.write_text(json.dumps(summary) + "\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()}))

    def marked(values):
        return [(times_all, values, "-", "value"), (times, values[feed_peak], "x", "feeding time"),
                (times_all[skipfeed_groups], values[skipfeed_groups], "o", "not feeding"),
                (times_all[skipshock_groups], values[skipshock_groups], "^", "shock")]

    save_plot(times_all, marked(flow_pixel), args.dir / "feeding_peak.png", 30)
    save_plot(times_all, [(times, flow_pixel[feed_peak], "-", "feeding flow"), (times, pred_y, "-", "feeding trend")],
              args.dir / "feeding_trend.png", 30)
    save_plot(times_all, marked(prob_all), args.dir / "feeding_prob.png", 30)


if __name__ == "__main__":
    main()
