"""Splash measures of one frame and their feeding probability (no torch: build_viewer.py uses them too)."""
from pathlib import Path
import pickle

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "model"
NAMES = ("flow_pixels_ratio", "splash_density", "splash_intensity", "box_pixels", "num_splashes", "mask_distance")


def stocking_factor(box_size=7 * 7, fish_num=2500, fish_size=0.4) -> float:
    """Stocking density of one net cage (area m^2, 4 m deep) relative to that of the training data."""
    return ((fish_num * fish_size) / (box_size * 4)) / (3500 / (10 * 10 * 5))


def load_tables():
    """Attention per grey level, and the bins and cumulative probability of each measure."""
    attention = np.load(MODEL / "attention_lut.npy").astype(np.float32)
    attention /= np.max(attention)
    with open(MODEL / "cdf_data_new.pkl", "rb") as f:
        data = pickle.load(f)
    return attention, data["bin_edges"], data["cdf_tables"]


def splash_density_from_mask(splash_mask, gray, attention_f):
    density = 0
    mask_dis = 0
    gray_mask = np.where(splash_mask > 0, gray, 0)
    attention_map = attention_f[gray_mask]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(splash_mask, connectivity=8)
    stats = stats[1:]
    centroids = centroids[1:]
    if len(centroids) == 0:
        return 0, 0, 0

    totoal_area = stats[:, cv2.CC_STAT_AREA].sum()
    mask_1_dis = np.sqrt(np.power(stats[0][2] / 2, 2) + np.power(stats[0][3] / 2, 2))
    for i in range(len(stats)):
        x, y, w, h, area = stats[i]
        mask_inst = np.mean(attention_map[y:y + h, x:x + w][labels[y:y + h, x:x + w] == (i + 1)])

        mask_2_dis = np.sqrt(np.power(w / 2, 2) + np.power(h / 2, 2))
        if i != 0:
            mask_dis += np.linalg.norm(centroids[i] - centroids[0]) - mask_2_dis - mask_1_dis

        density += (area / totoal_area) * mask_inst

    mask_dis = mask_dis / len(stats)
    return density, mask_dis, len(centroids)


def measure(splash_mask, gray, box_pixels, attention, box_size, stocking) -> tuple:
    """The measures (in the order of NAMES) of the splash in one net cage that covers `box_pixels`
    pixels and `box_size` square metres."""
    if not splash_mask.any() or not box_pixels:
        return (0, 0, 0, 0, 0, 0)
    flow = np.sum(splash_mask) * (box_size / box_pixels)
    intensity = 0 if flow == 0 else max(np.mean(attention[gray[splash_mask]]) * flow * stocking, 0)
    density, distance, count = splash_density_from_mask(splash_mask.astype(np.uint8), gray, attention)
    return (flow, max(density * stocking, 0), intensity, box_pixels, count, distance)


def get_single_point_cdf(x_val, feat, bin_edges_tables, cdf_tables):
    """
    x_val: 單點數值
    feat: 特徵名
    bin_edges_tables: 每個特徵的 IntervalIndex
    cdf_tables: 每個特徵的累積機率
    """
    bin_edges = bin_edges_tables[feat]
    cdf_vals = cdf_tables[feat].values

    for i, interval in enumerate(bin_edges):
        if x_val in interval:
            return cdf_vals[i]
    if x_val < bin_edges[0].left:
        return 0.0
    return 1.0


def probabilities(measures: tuple, bin_edges_tables, cdf_tables) -> tuple:
    """(intensity, density, count, feeding) probabilities of one frame's measures."""
    values = dict(zip(NAMES, measures))
    intensity = get_single_point_cdf(values["splash_intensity"], "splash_intensity", bin_edges_tables, cdf_tables)
    density = get_single_point_cdf(values["splash_density"], "splash_density", bin_edges_tables, cdf_tables)
    count = 0.0 if values["num_splashes"] == 0 else \
        1 - get_single_point_cdf(values["num_splashes"], "num_splashes", bin_edges_tables, cdf_tables)
    return intensity, density, count, 0.5 * intensity + 0.3 * density + 0.2 * count
