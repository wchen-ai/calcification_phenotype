"""Calcium extraction (calc_process_v1 algorithm) on a 1 mm isotropic CT + TotalSegmentator labels.

All arrays are in nibabel RAS-canonical voxel order (x, y, z); z (axis 2) is the axial direction.

Steps
  1  calc      = CT >= 130 HU
  2  growable  = calc & ~dilate(bone, 1)                                (rib / sternum clean)
  3  seeds     = model seed & growable                                  (CAC: CAC model; aortic: SwinUNETR AC/AVC
                                                                         model, or calc near the aorta = proximity)
  4  grow      = 26-connected component of growable containing a seed, leashed to <= 3 mm of a seed
  5  KMIN      = drop grown 26-connected components < 3 voxels
  6  contrast  = aorta-lumen median HU >= 150 (contrast suspected) -> no growing (grown = seeds)
  7  anatomy   = CAC: grown & dilate(heart, 11) & ~aorta ; aortic: grown aortic seeds that are not CAC

Output label map ("calcseg"): 1 = CAC, 2 = aortic calcium (later split into AVC / TAC-A / TAC-D by territories.py).
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import (binary_dilation, binary_erosion, distance_transform_edt, generate_binary_structure,
                           label)

CROSS = generate_binary_structure(3, 1)   # 6-connected
C26 = generate_binary_structure(3, 3)     # 26-connected


def load_canonical(path) -> nib.Nifti1Image:
    return nib.as_closest_canonical(nib.load(str(path)))


def cac_seed_threshold(ct: np.ndarray, ts: np.ndarray, cfg: dict, coronary_region: np.ndarray | None = None) -> np.ndarray:
    """MOCK CAC model: HU >= threshold inside a coronary-region mask (or, without one, inside dilate(heart)
    minus the aortic seed zone). It stands in for a trained CAC network in tests and on the fake phantom."""
    c, lab = cfg["calcium"], cfg["labels"]
    calc = ct >= c["hu_threshold"]
    if coronary_region is not None:
        return calc & (coronary_region > 0)
    heart = binary_dilation(ts == lab["heart"], CROSS, c["heart_dilate_vox"])
    aortic_zone = binary_dilation(ts == lab["aorta"], CROSS, c["aorta_seed_dilate_vox"] + 1)
    return calc & heart & ~aortic_zone


def cac_seed_command(ct_path, ts_path, out_path, cfg: dict) -> np.ndarray:
    """Run an external CAC segmentation model through the configured command template and load its mask."""
    c = cfg["calcium"]
    if not c.get("cac_model_command"):
        raise ValueError("calcium.cac_model = command needs calcium.cac_model_command")
    cmd = c["cac_model_command"].format(ct=ct_path, ts=ts_path, out=out_path, weights=c.get("cac_model_weights") or "")
    subprocess.run(shlex.split(cmd), check=True)
    return np.asarray(load_canonical(out_path).dataobj) > 0


def extract_calcium(ct: np.ndarray, ts: np.ndarray, zooms, cac_seed: np.ndarray, cfg: dict,
                    aortic_seed: np.ndarray | None = None):
    """-> (calcseg uint8 array: 1 CAC, 2 aortic calcium; info dict).

    aortic_seed: AC | AVC mask of the SwinUNETR model (aortic_model.predict_acavc). None -> proximity seeds
    (calcium within aorta_seed_dilate_vox of the aorta mask)."""
    c, lab = cfg["calcium"], cfg["labels"]
    ts = ts.astype(np.int16)
    heart_full, aorta_full = ts == lab["heart"], ts == lab["aorta"]
    roi = binary_dilation(heart_full | aorta_full, CROSS, iterations=12)
    if not roi.any():
        raise RuntimeError("no heart / aorta labels in the segmentation")
    idx = np.where(roi)
    sl = tuple(slice(max(0, i.min() - 2), i.max() + 3) for i in idx)
    ctc, tsc, seedc = ct[sl].astype(np.float32), ts[sl], cac_seed[sl].astype(bool)
    heart, aorta = tsc == lab["heart"], tsc == lab["aorta"]

    calc = ctc >= c["hu_threshold"]                                                       # 1
    bone = binary_dilation(np.isin(tsc, lab["bone"]), CROSS, c["bone_dilate_vox"]) if c["bone_dilate_vox"] \
        else np.isin(tsc, lab["bone"])
    growable = calc & ~bone                                                               # 2
    lum = binary_erosion(aorta, CROSS, 2)                                                 # 6 (contrast proxy)
    med = float(np.median(ctc[lum])) if lum.sum() > 50 else 0.0
    native = med < c["contrast_lumen_hu"]
    heart_d = binary_dilation(heart, CROSS, c["heart_dilate_vox"])

    s_cac = seedc & growable                                                              # 3
    if aortic_seed is not None:
        s_ao = aortic_seed[sl].astype(bool) & growable & ~s_cac
    else:
        aortic_zone = binary_dilation(aorta, CROSS, c["aorta_seed_dilate_vox"]) if c["aorta_seed_dilate_vox"] else aorta
        s_ao = aortic_zone & growable & ~s_cac

    def grow(s):
        if (not native) or not s.any():
            g = s.copy()
        else:
            d = distance_transform_edt(~s, sampling=zooms)                                # 4
            lab_, _ = label(growable & (d <= c["grow_mm"]), C26)
            keep = [v for v in np.unique(lab_[s]) if v != 0]
            g = np.isin(lab_, keep) if keep else s.copy()
        lab2, n2 = label(g, C26)                                                          # 5
        if n2 > 0:
            small = np.where(np.bincount(lab2.ravel()) < c["min_component_voxels"])[0]
            g = g & ~np.isin(lab2, small)
        return g

    g_cac, g_ao = grow(s_cac), grow(s_ao)
    cac_final = g_cac & heart_d & ~aorta                                                  # 7
    ao_final = g_ao & ~cac_final

    seg = np.zeros(ct.shape, np.uint8)
    sub = np.zeros(ctc.shape, np.uint8)
    sub[cac_final] = 1
    sub[ao_final] = 2
    seg[sl] = sub
    info = dict(contrast_native=int(native), lumen_median_hu=round(med, 1),
                seed_cac_vox=int(s_cac.sum()), seed_aortic_vox=int(s_ao.sum()))
    return seg, info


def save_like(arr: np.ndarray, ref: nib.Nifti1Image, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(arr.astype(np.uint8), ref.affine)
    img.set_qform(ref.affine, 1)
    img.set_sform(ref.affine, 1)
    nib.save(img, str(path))
    return path
