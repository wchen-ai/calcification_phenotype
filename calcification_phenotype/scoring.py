"""Calcium scores per territory from a CT and the final label map (1 CAC, 2 TAC-A, 3 TAC-D, 4 AVC).

Lesions = 2D connected components inside each axial slice (8-connected); components <= 3 pixels are dropped.
  agatston  classic Agatston: sum over lesions of n_px * voxel_mm3 / 3 * w(peak HU of the lesion)
            ("/ 3" makes a 1 mm grid equivalent to the standard 3 mm slice)
  ag_voxel  voxel-weighted Agatston: sum over voxels of w(HU) * voxel_mm3 / 3
  mass      sum over voxels of HU * voxel_mm3 / 1000 (HU x cm3, no calibration factor)
  mm3       volume of all label voxels
  w(HU): < 130 -> 0, 130-199 -> 1, 200-299 -> 2, 300-399 -> 3, >= 400 -> 4
Arrays are (x, y, z) with z axial.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .territories import LABELS

S2D = np.zeros((3, 3, 3), int)
S2D[:, :, 1] = 1   # 8-connected within one axial (z) slice


def weight(hu):
    return np.select([hu >= 400, hu >= 300, hu >= 200, hu >= 130], [4, 3, 2, 1], 0)


def territory_scores(hu: np.ndarray, mask: np.ndarray, voxel_mm3: float, min_px: int = 3) -> dict:
    pxv = round(voxel_mm3 / 3, 3)
    r = {"mm3": round(float(mask.sum()) * voxel_mm3, 1)}
    lab, n = ndimage.label(mask, S2D)
    if n == 0:
        return {**r, "agatston": 0.0, "ag_voxel": 0.0, "mass": 0.0}
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size > min_px
    keep[0] = False
    peak = np.asarray(ndimage.maximum(hu, lab, np.arange(n + 1)))
    h = hu[keep[lab]]
    return {**r, "agatston": round(float(np.sum(size[keep] * pxv * weight(peak[keep]))), 3),
            "ag_voxel": round(float(weight(h).sum() * voxel_mm3 / 3), 3),
            "mass": round(float(h.sum() * voxel_mm3 / 1000), 3)}


def score_labels(hu: np.ndarray, labels: np.ndarray, voxel_mm3: float) -> dict:
    """-> flat dict: cac_agatston, taca_agatston, tacd_agatston, avc_agatston, tac_agatston (= A + D), *_mm3, ..."""
    out = {}
    for v, name in LABELS.items():
        key = name.lower().replace("_", "")       # CAC -> cac, TAC_A -> taca
        for k, x in territory_scores(hu, labels == v, voxel_mm3).items():
            out[f"{key}_{k}"] = x
    for k in ("mm3", "agatston", "ag_voxel", "mass"):
        out[f"tac_{k}"] = round(out[f"taca_{k}"] + out[f"tacd_{k}"], 3)
    return out


def cac_class(ag: float) -> int:
    """0 / 1-99 / 100-299 / >= 300 -> 0..3 (0 = Agatston < 1)."""
    return int(np.searchsorted([1, 100, 300], ag, side="right"))
