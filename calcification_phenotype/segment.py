"""Input handling and segmentation: DICOM -> NIfTI, TotalSegmentator wrapper, 1 mm isotropic staging.

TotalSegmentator is called as an external program (it downloads its own weights on first use).
Nothing in this module runs a model unless `run_totalsegmentator` is called.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def dicom_to_nifti(dicom_dir: str | Path, out_path: str | Path, series_uid: str | None = None) -> Path:
    """Read one DICOM series (GDCM-sorted) and write an int16 HU NIfTI on the native grid."""
    dicom_dir, out_path = str(dicom_dir), Path(out_path)
    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_dir)
    if not ids:
        raise FileNotFoundError(f"no DICOM series in {dicom_dir}")
    uid = series_uid or ids[0]
    if series_uid is None and len(ids) > 1:
        # pick the series with the most slices
        uid = max(ids, key=lambda u: len(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, u)))
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_dir, uid)
    r = sitk.ImageSeriesReader()
    r.SetFileNames(files)
    img = r.Execute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.Cast(img, sitk.sitkInt16), str(out_path), True)
    return out_path


def ensure_nifti(ct: str | Path, work_dir: str | Path) -> Path:
    """Return a NIfTI path for `ct`: unchanged if it is a NIfTI file, converted if it is a DICOM directory."""
    ct = Path(ct)
    if ct.is_dir():
        return dicom_to_nifti(ct, Path(work_dir) / "ct.nii.gz")
    return ct


def totalsegmentator_command(ct: str | Path, out: str | Path, cfg: dict) -> list[str]:
    s = cfg["segmentation"]
    return [s["totalsegmentator_bin"], "-i", str(ct), "-o", str(out), "-ta", s["task"], "-d", s["device"],
            *[str(a) for a in s.get("extra_args", [])]]


def run_totalsegmentator(ct: str | Path, out: str | Path, cfg: dict, log_path: str | Path | None = None) -> Path:
    """Run TotalSegmentator (task `total`, multi-label output) on one CT. Skips if `out` already exists.

    The output is written to a temporary name first and renamed, so a partial file is never left behind.
    """
    out = Path(out)
    if out.exists():
        return out
    if shutil.which(cfg["segmentation"]["totalsegmentator_bin"]) is None:
        raise RuntimeError("TotalSegmentator executable not found; `pip install TotalSegmentator` "
                           "or pass an existing segmentation with --ts")
    tmp = out.with_name(out.name.replace(".nii.gz", ".tmp.nii.gz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = totalsegmentator_command(ct, tmp, cfg)
    with open(log_path or os.devnull, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"TotalSegmentator failed (rc={rc})")
    os.replace(tmp, out)
    return out


def _same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4))


def resample_iso(img: sitk.Image, iso_mm: float = 1.0, interp=sitk.sitkBSpline) -> sitk.Image:
    """Resample to an isotropic grid with the same origin / direction; size = round(size * spacing / iso)."""
    sp, sz = img.GetSpacing(), img.GetSize()
    nsz = [max(1, int(round(sz[i] * sp[i] / iso_mm))) for i in range(3)]
    rs = sitk.ResampleImageFilter()
    rs.SetOutputSpacing((iso_mm,) * 3)
    rs.SetSize(nsz)
    rs.SetOutputDirection(img.GetDirection())
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetInterpolator(interp)
    rs.SetDefaultPixelValue(-1024)
    return rs.Execute(img)


def stage_iso(ct_path, ts_path, out_dir, iso_mm: float = 1.0, extra_masks: dict | None = None) -> dict:
    """CT -> iso grid (B-spline, float32 HU); TotalSegmentator labels (and optional extra masks) -> same grid
    (nearest neighbour). If the CT is already on the iso grid the inputs are returned unchanged.

    Returns {"ct": path, "ts": path, <extra name>: path}.
    """
    out_dir = Path(out_dir)
    ct = sitk.ReadImage(str(ct_path))
    ts = sitk.ReadImage(str(ts_path))
    if not _same_grid(ct, ts):
        raise ValueError(f"segmentation grid differs from CT: ct {ct.GetSize()} {ct.GetSpacing()} "
                         f"ts {ts.GetSize()} {ts.GetSpacing()}")
    paths = {"ct": Path(ct_path), "ts": Path(ts_path), **{k: Path(v) for k, v in (extra_masks or {}).items() if v}}
    if np.allclose(ct.GetSpacing(), (iso_mm,) * 3, atol=1e-3):
        return paths
    out_dir.mkdir(parents=True, exist_ok=True)
    iso = sitk.Cast(resample_iso(ct, iso_mm), sitk.sitkFloat32)
    out = {"ct": out_dir / "ct_iso.nii.gz"}
    sitk.WriteImage(iso, str(out["ct"]), True)
    for name, p in paths.items():
        if name == "ct":
            continue
        lab = sitk.Resample(sitk.ReadImage(str(p)), iso, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        out[name] = out_dir / f"{name}_iso.nii.gz"
        sitk.WriteImage(lab, str(out[name]), True)
    return out
