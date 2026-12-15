"""Aortic calcium territories by arc length along the aortic centerline.

  centerline : skeletonise the TotalSegmentator aorta -> longest skeleton path -> cubic smoothing spline (world mm)
  valve      : the centerline point nearest the heart centroid; arc length a(i) = |s(i) - s(valve)|
  LSA        : arc length of the centerline point nearest the left-subclavian artery mask (TotalSegmentator 56);
               if that mask is missing / too small / too far from the centerline, the arch apex (highest centerline
               point) is used instead (method = apex_fallback)
  each aortic calcium voxel -> nearest centerline point -> arc length a:
      AVC   a <= 20 mm (aortic root / sinus)
      TAC-A 20 mm < a <= a(LSA)   (ascending aorta + proximal arch)
      TAC-D a > a(LSA)            (distal arch + descending, incl. abdominal)

Final label map: 1 = CAC, 2 = TAC-A, 3 = TAC-D, 4 = AVC.
"""
from __future__ import annotations

import nibabel as nib
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

LABELS = {1: "CAC", 2: "TAC_A", 3: "TAC_D", 4: "AVC"}


def cumarc(cl: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])


def _skeleton_longest_path(mask: np.ndarray, zooms) -> np.ndarray:
    """Voxel coordinates of the longest shortest-path through the largest skeleton component."""
    skel = skeletonize(mask.astype(np.uint8)) > 0
    pts = np.argwhere(skel)
    if len(pts) < 10:
        raise ValueError(f"too few skeleton points ({len(pts)})")
    idx = -np.ones(mask.shape, np.int64)
    idx[tuple(pts.T)] = np.arange(len(pts))
    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]
    rows, cols, w = [], [], []
    shape = np.array(mask.shape)
    for o in offs:
        nb = pts + o
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        j = np.full(len(pts), -1)
        j[ok] = idx[tuple(nb[ok].T)]
        m = j >= 0
        rows.append(np.nonzero(m)[0]); cols.append(j[m])
        w.append(np.full(m.sum(), float(np.linalg.norm(np.array(o) * zooms))))
    r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    G = coo_matrix((ww, (r, c)), shape=(len(pts), len(pts))).tocsr()
    G = G + G.T
    _, comp = connected_components(G, directed=False)
    big = np.nonzero(comp == np.bincount(comp).argmax())[0]
    d0 = dijkstra(G, indices=big[0])
    far1 = big[np.argmax(np.where(np.isfinite(d0[big]), d0[big], -1))]
    d1, pred = dijkstra(G, indices=far1, return_predecessors=True)
    far2 = big[np.argmax(np.where(np.isfinite(d1[big]), d1[big], -1))]
    path = [far2]
    while path[-1] != far1:
        path.append(pred[path[-1]])
    return pts[np.array(path[::-1])].astype(float)


def aorta_centerline(aorta: np.ndarray, affine: np.ndarray, smooth: float = 8.0) -> np.ndarray:
    """World-coordinate (mm) centerline of the aorta mask, >= 300 points."""
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(0))
    vox = _skeleton_longest_path(aorta, zooms)
    world = nib.affines.apply_affine(affine, vox)
    n = len(world)
    tck, _ = splprep([world[:, 0], world[:, 1], world[:, 2]], s=n * smooth, k=3)
    return np.array(splev(np.linspace(0, 1, max(n, 300)), tck)).T


def lsa_junction(lsa: np.ndarray, affine: np.ndarray, cl: np.ndarray, min_vox: int, max_dist_mm: float):
    """Index of the aortic centerline point nearest the left-subclavian mask, or None."""
    if lsa.sum() < min_vox:
        return None
    pts = nib.affines.apply_affine(affine, np.argwhere(lsa))
    d, nn = cKDTree(cl).query(pts)
    if d.min() > max_dist_mm:
        return None
    return int(nn[np.argmin(d)])


def split_territories(calcseg: np.ndarray, ts: np.ndarray, affine: np.ndarray, cfg: dict):
    """calcseg (1 CAC, 2 aortic) + TotalSegmentator labels -> (labels 1 CAC / 2 TAC-A / 3 TAC-D / 4 AVC, info)."""
    lab, t = cfg["labels"], cfg["territories"]
    out = np.zeros(calcseg.shape, np.uint8)
    out[calcseg == 1] = 1
    info = {"a_lsa_mm": np.nan, "territory_method": "none", "centerline_mm": np.nan}
    aor = np.argwhere(calcseg == 2)
    if len(aor) == 0:
        return out, info
    heart = np.argwhere(ts == lab["heart"])
    if len(heart) == 0:
        raise RuntimeError("no heart label: cannot locate the aortic valve")
    cl = aorta_centerline(ts == lab["aorta"], affine, t["spline_smooth"])
    hc = nib.affines.apply_affine(affine, heart).mean(0)
    valve = int(np.argmin(np.linalg.norm(cl - hc, axis=1)))
    s = cumarc(cl)
    a = np.abs(s - s[valve])
    j = lsa_junction(ts == lab["subclavian_artery_left"], affine, cl, t["lsa_min_voxels"], t["lsa_max_dist_mm"])
    if j is not None:
        a_lsa, method = float(a[j]), "lsa_junction"
    else:
        a_lsa, method = float(a[int(np.argmax(cl[:, 2]))]), "apex_fallback"   # RAS world: +z = superior
    _, nn = cKDTree(cl).query(nib.affines.apply_affine(affine, aor))
    arc = a[nn]
    out[tuple(aor.T)] = np.where(arc <= t["avc_mm"], 4, np.where(arc <= a_lsa, 2, 3)).astype(np.uint8)
    info = {"a_lsa_mm": round(a_lsa, 1), "territory_method": method, "centerline_mm": round(float(s[-1]), 1)}
    return out, info
