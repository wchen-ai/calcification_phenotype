"""Phantom CT -> calcium -> territories -> scoring: every blob lands in its expected label."""
import json
import shutil

import nibabel as nib
import numpy as np
import pandas as pd

from calcification_phenotype import pipeline, segment
from calcification_phenotype.calcium import load_canonical


def _labels_at_blobs(out_dir, case_id, fake_dir):
    lab = np.asarray(load_canonical(out_dir / f"{case_id}_labels.nii.gz").dataobj)
    exp = json.loads((fake_dir / "phantom_expected.json").read_text())
    return lab, {k: (int(lab[tuple(v["centre_vox"])]), v["label"]) for k, v in exp["blobs"].items()}


def test_phantom_manifest(fake_dir, cfg, tmp_path):
    t = pipeline.run_manifest(fake_dir / "phantom_manifest.csv", tmp_path, cfg, run_ts=False)
    r = t.iloc[0]
    assert r.status == "ok"
    lab, got = _labels_at_blobs(tmp_path, "PHANTOM01", fake_dir)
    for name, (g, e) in got.items():
        assert g == e, f"{name}: label {g}, expected {e}"
    ts = np.asarray(nib.load(str(fake_dir / "phantom_ts.nii.gz")).dataobj)
    assert (lab[ts == 92] == 0).all(), "rib (bone) voxels must not be calcium"
    assert r.territory_method == "lsa_junction"
    assert r.contrast_native == 1
    for c in ("cac_agatston", "avc_agatston", "taca_agatston", "tacd_agatston"):
        assert r[c] > 0, c
    assert abs(r.tac_agatston - (r.taca_agatston + r.tacd_agatston)) < 1e-6
    assert (tmp_path / "calcium_table.csv").exists()


def test_apex_fallback_without_lsa(fake_dir, cfg, tmp_path):
    img = nib.load(str(fake_dir / "phantom_ts.nii.gz"))
    ts = np.asarray(img.dataobj).copy()
    ts[ts == 56] = 0
    p = tmp_path / "ts_nolsa.nii.gz"
    nib.save(nib.Nifti1Image(ts, img.affine), str(p))
    row = pipeline.run_case("NOLSA", fake_dir / "phantom_ct.nii.gz", tmp_path, cfg, ts=p,
                            coronary_region=fake_dir / "phantom_coronary_region.nii.gz")
    assert row["territory_method"] == "apex_fallback"
    _, got = _labels_at_blobs(tmp_path, "NOLSA", fake_dir)
    assert all(g == e for g, e in got.values()), got


def test_totalsegmentator_is_mocked(fake_dir, cfg, tmp_path, monkeypatch):
    """With no --ts the pipeline calls run_totalsegmentator; here it is replaced by a copy of the fake mask."""
    calls = []

    def fake_ts(ct, out, cfg_, log=None):
        calls.append(str(ct))
        shutil.copy(fake_dir / "phantom_ts.nii.gz", out)
        return out

    monkeypatch.setattr(segment, "run_totalsegmentator", fake_ts)
    row = pipeline.run_case("MOCKTS", fake_dir / "phantom_ct.nii.gz", tmp_path, cfg,
                            coronary_region=fake_dir / "phantom_coronary_region.nii.gz")
    assert calls and row["status"] == "ok" and row["cac_agatston"] > 0


def test_totalsegmentator_command(cfg):
    cmd = segment.totalsegmentator_command("ct.nii.gz", "ts.nii.gz", cfg)
    assert cmd[:5] == ["TotalSegmentator", "-i", "ct.nii.gz", "-o", "ts.nii.gz"]
    assert "--ml" in cmd and "total" in cmd


def test_anisotropic_input_is_resampled(fake_dir, cfg, tmp_path):
    """A 1 x 1 x 2 mm copy of the phantom goes through the 1 mm iso staging and still finds every territory."""
    import SimpleITK as sitk
    ct = sitk.ReadImage(str(fake_dir / "phantom_ct.nii.gz"))
    ts = sitk.ReadImage(str(fake_dir / "phantom_ts.nii.gz"))
    cor = sitk.ReadImage(str(fake_dir / "phantom_coronary_region.nii.gz"))
    ref = sitk.Image([96, 96, 48], sitk.sitkFloat32)
    ref.SetSpacing((1.0, 1.0, 2.0)); ref.SetOrigin(ct.GetOrigin()); ref.SetDirection(ct.GetDirection())
    paths = {}
    for name, im, interp in (("ct", ct, sitk.sitkLinear), ("ts", ts, sitk.sitkNearestNeighbor), ("cor", cor, sitk.sitkNearestNeighbor)):
        r = sitk.Resample(im, ref, sitk.Transform(), interp, 0, im.GetPixelID())
        paths[name] = tmp_path / f"{name}_2mm.nii.gz"
        sitk.WriteImage(r, str(paths[name]))
    row = pipeline.run_case("ANISO", paths["ct"], tmp_path, cfg, ts=paths["ts"], coronary_region=paths["cor"])
    assert (tmp_path / "work" / "ANISO" / "ct_iso.nii.gz").exists()
    for c in ("cac_agatston", "avc_agatston", "taca_agatston", "tacd_agatston"):
        assert row[c] > 0, c
