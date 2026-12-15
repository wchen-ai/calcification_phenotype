#!/usr/bin/env python3
"""Generate the FAKE test dataset (fixed seed). Nothing here comes from a real patient.

  python scripts/make_fake_data.py [--out data/fake]

Writes
  phantom_ct.nii.gz               96^3, 1 mm, HU: body, heart, aorta with an arch, a left-subclavian branch, a rib,
                                  and five bright (500 HU) calcium blobs
  phantom_ts.nii.gz               TotalSegmentator-style labels: 51 heart, 52 aorta, 56 left subclavian, 92 rib
  phantom_coronary_region.nii.gz  coronary-region mask used by the mock (threshold) CAC model
  phantom_expected.json           blob centres (voxel x, y, z) and the label each must receive
  phantom_manifest.csv            manifest for `cli batch`
  cohort.csv                      synthetic cohort: 800 internal + 400 external CTs with calcium scores and outcomes
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

SEED = 2024
N = 96
HEART, AORTA, LSA, RIB = 51, 52, 56, 92


def ball(shape, c, r):
    x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= r ** 2


def tube(shape, pts, r):
    """Union of balls of radius r along a densely sampled polyline (voxel coordinates)."""
    m = np.zeros(shape, bool)
    for p in pts:
        lo = np.maximum(np.floor(p - r - 1).astype(int), 0)
        hi = np.minimum(np.ceil(p + r + 2).astype(int), shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        x, y, z = np.ogrid[sl]
        m[sl] |= (x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2 <= r ** 2
    return m


def aorta_path():
    """Ascending (z 36 -> 70) -> arch (semicircle, apex z 82) -> descending (z 70 -> 4). Voxel coordinates."""
    asc = np.stack([np.full(69, 50.0), np.full(69, 58.0), np.linspace(36, 70, 69)], 1)
    th = np.linspace(0, np.pi, 80)
    arch = np.stack([50 - 6 * th / np.pi, 46 + 12 * np.cos(th), 70 + 12 * np.sin(th)], 1)
    desc = np.stack([np.full(133, 44.0), np.full(133, 34.0), np.linspace(70, 4, 133)], 1)
    return np.vstack([asc, arch, desc])


def make_phantom(out: Path):
    rng = np.random.default_rng(SEED)
    sh = (N, N, N)
    x, y, z = np.ogrid[:N, :N, :N]
    ct = np.full(sh, -1000.0, np.float32)
    body = (x - 48) ** 2 + (y - 52) ** 2 <= 46 ** 2
    ct[np.broadcast_to(body, sh)] = 30
    heart = ((x - 52) / 22.0) ** 2 + ((y - 62) / 18.0) ** 2 + ((z - 24) / 14.0) ** 2 <= 1
    ts = np.zeros(sh, np.uint8)
    ts[heart] = HEART
    th = np.radians(120)
    j = np.array([50 - 6 * th / np.pi, 46 + 12 * np.cos(th), 70 + 12 * np.sin(th)])
    lsa = tube(sh, np.stack([np.full(40, j[0]), np.full(40, j[1]), np.linspace(j[2], 95, 40)], 1), 2.5)
    ts[lsa] = LSA
    aorta = tube(sh, aorta_path(), 6.0)
    ts[aorta] = AORTA
    rib = tube(sh, np.stack([np.linspace(20, 80, 120), np.full(120, 25.0), np.full(120, 50.0)], 1), 3.0) & ~aorta
    ts[rib] = RIB
    ct[heart] = 40; ct[lsa] = 45; ct[aorta] = 45; ct[rib] = 700

    # coronary region: a ring on the heart surface at z = 26 (mock CAC model input)
    phi = np.linspace(0, 2 * np.pi, 360)
    ring = np.stack([52 + 22 * np.cos(phi), 62 + 18 * np.sin(phi), np.full(360, 26.0)], 1)
    coronary = tube(sh, ring, 3.0) & ~aorta

    blobs = {   # name: (centre voxel, expected final label 1 CAC / 2 TAC-A / 3 TAC-D / 4 AVC)
        "CAC_1": ((73, 62, 26), 1),
        "CAC_2": ((52, 79, 26), 1),
        "AVC": ((54, 58, 40), 4),                  # aortic root, ~0-5 mm from the valve end of the centerline
        "TAC_A": ((49, 54, 84), 2),                # proximal arch, before the left-subclavian takeoff
        "TAC_D": ((44, 30, 30), 3),                # descending aorta
    }
    for _, (c, _) in blobs.items():
        ct[ball(sh, c, 2.2)] = 500
    ct += rng.normal(0, 8, sh).astype(np.float32)
    ct[np.broadcast_to(~body, sh)] = -1000

    aff = np.diag([1.0, 1.0, 1.0, 1.0]); aff[:3, 3] = -N / 2
    out.mkdir(parents=True, exist_ok=True)
    for arr, name, dt in ((ct, "phantom_ct", np.int16), (ts, "phantom_ts", np.uint8),
                          (coronary.astype(np.uint8), "phantom_coronary_region", np.uint8)):
        img = nib.Nifti1Image(np.round(arr).astype(dt), aff)
        img.set_qform(aff, 1); img.set_sform(aff, 1)
        nib.save(img, str(out / f"{name}.nii.gz"))
    exp = {"blobs": {k: {"centre_vox": list(c), "label": v} for k, (c, v) in blobs.items()},
           "rib_label_92_must_be": 0, "labels": {"1": "CAC", "2": "TAC-A", "3": "TAC-D", "4": "AVC"}}
    (out / "phantom_expected.json").write_text(json.dumps(exp, indent=1))
    pd.DataFrame([{"id": "PHANTOM01", "ct": "phantom_ct.nii.gz", "ts": "phantom_ts.nii.gz",
                   "coronary_region": "phantom_coronary_region.nii.gz"}]).to_csv(out / "phantom_manifest.csv", index=False)


def make_cohort(out: Path, n_int=800, n_ext=400):
    rng = np.random.default_rng(SEED + 1)
    n = n_int + n_ext
    cohort = np.array(["internal"] * n_int + ["external"] * n_ext)
    ext = cohort == "external"
    age = np.clip(rng.normal(62, 10, n) + 2 * ext, 35, 89).round(0)
    female = (rng.random(n) < 0.45).astype(int)
    z = 0.07 * (age - 62) + 0.5 * (1 - female) + rng.normal(0, 1, n)        # shared calcium propensity

    def score(mu, scale, p0_shift):
        zz = z + rng.normal(0, 0.8, n)
        p_zero = 1 / (1 + np.exp(1.3 * zz - p0_shift))
        v = np.exp(mu + 0.9 * zz + rng.normal(0, 1.0, n))
        return np.where(rng.random(n) < p_zero, 0.0, (v * scale).round(1))

    cac = score(4.2, 1.0, 0.0)
    avc = score(3.4, 1.0, 1.0)
    tac = score(6.0, 1.0, -1.0)
    u = rng.beta(2, 3, n)
    taca, tacd = (tac * u).round(1), (tac * (1 - u)).round(1)
    tac = (taca + tacd).round(1)
    lp = (0.045 * (age - 62) + 0.3 * (1 - female) + 0.22 * np.log1p(cac) / 2 + 0.15 * np.log1p(tac) / 2
          + 0.18 * np.log1p(avc) / 2)
    lam_mace = np.where(ext, 0.0016, 0.0013)                                   # per month
    lam_death = np.where(ext, 0.0011, 0.0010)
    t_mace = rng.exponential(1 / (lam_mace * np.exp(lp)))
    t_death = rng.exponential(1 / (lam_death * np.exp(0.06 * (age - 62) + 0.4 * (lp - 0.045 * (age - 62)))))
    cens = rng.uniform(18, 84, n)
    death_event = (t_death <= cens).astype(int)
    death_time = np.minimum(t_death, cens)
    mace_event = ((t_mace <= cens) & (t_mace <= t_death)).astype(int)
    mace_time = np.minimum.reduce([t_mace, cens, t_death])
    prev = 100 / (1 + np.exp(-(-2.6 + 0.07 * (age - 62) + 0.35 * (1 - female) + rng.normal(0, 0.5, n))))
    prev = np.where(rng.random(n) < 0.25, np.nan, prev.round(2))               # PREVENT missing for ~25 %
    df = pd.DataFrame({"id": [f"SUBJ{i:04d}" for i in range(1, n + 1)], "cohort": cohort, "age": age, "female": female,
                       "cac_agatston": cac, "avc_agatston": avc, "tac_agatston": tac, "taca_agatston": taca,
                       "tacd_agatston": tacd, "prevent_10y": prev,
                       "mace_event": mace_event, "mace_time_mo": mace_time.round(2),
                       "death_event": death_event, "death_time_mo": death_time.round(2)})
    df.to_csv(out / "cohort.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "fake"))
    a = ap.parse_args()
    out = Path(a.out)
    make_phantom(out)
    df = make_cohort(out)
    print(f"phantom + cohort ({len(df)} rows: {df.cohort.value_counts().to_dict()}) -> {out}")
    print(df.groupby("cohort")[["mace_event", "death_event"]].mean().round(3).to_string())
