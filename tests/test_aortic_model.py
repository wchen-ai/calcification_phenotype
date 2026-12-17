"""SwinUNETR AC / AVC model: shipped weight parts, input channels, inference on the phantom, training smoke run.

Tests that need torch + monai are skipped when those are not installed."""
import csv
import importlib.util

import numpy as np
import pytest

from calcification_phenotype import aortic_model as am
from calcification_phenotype.calcium import load_canonical, save_like
from conftest import ROOT

HAS_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "monai"))
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch + monai not installed")


def _phantom(fake_dir):
    img = load_canonical(fake_dir / "phantom_ts.nii.gz")
    ct = np.asarray(load_canonical(fake_dir / "phantom_ct.nii.gz").get_fdata(dtype=np.float32))
    return ct, np.asarray(img.dataobj).astype(np.int16), img


def test_weight_parts_checksum():
    parts = am.weight_parts()
    assert len(parts) >= 2 and all(p.stat().st_size < 50 * 1024 ** 2 for p in parts), "parts must stay < 50 MB"
    assert am.sha256_of(parts) == am._expected_sha256(am.DEFAULT_WEIGHTS.name, am.WEIGHTS_DIR / "SHA256SUMS")


def test_model_frame_roundtrip():
    a = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    b = am.to_model_frame(a)
    assert b.shape == (4, 3, 2)
    assert b[0, 0, 0] == a[-1, 0, 0]                 # x flipped (RAS -> LAS), then (z, y, x)
    assert (am.from_model_frame(b) == a).all()


@pytest.mark.parametrize("codes", [("L", "P", "S"), ("L", "A", "S"), ("R", "A", "S")])
def test_model_frame_is_stored_voxel_order(codes):
    """The network sees the CT's on-disk voxel order (transposed to z, y, x), as in training."""
    import nibabel as nib
    sign = {"L": -1, "R": 1, "P": -1, "A": 1, "S": 1}
    img = nib.Nifti1Image(np.random.default_rng(1).normal(size=(5, 6, 7)).astype(np.float32),
                          np.diag([sign[c] for c in codes] + [1]).astype(float))
    assert nib.aff2axcodes(img.affine) == codes
    canon = np.asarray(nib.as_closest_canonical(img).dataobj)
    ornt = am.model_ornt(img.affine)
    assert np.array_equal(am.to_model_frame(canon, ornt), np.asarray(img.dataobj).transpose(2, 1, 0))
    assert np.array_equal(am.from_model_frame(am.to_model_frame(canon, ornt), ornt), canon)


def test_aorta_parts_phantom(fake_dir, cfg):
    _, ts, img = _phantom(fake_dir)
    parts = am.aorta_parts(ts, img.affine, cfg)
    assert (parts[ts != cfg["labels"]["aorta"]] == 0).all()
    root, body = parts == 1, parts == 2
    assert 0 < root.sum() < body.sum()
    hc = np.argwhere(ts == cfg["labels"]["heart"]).mean(0)
    dist = lambda m: np.linalg.norm(np.argwhere(m) - hc, axis=1).mean()   # noqa: E731
    assert dist(root) < dist(body), "root channel must sit next to the heart"


def test_build_input_channels(fake_dir, cfg):
    ct, ts, img = _phantom(fake_dir)
    parts = am.aorta_parts(ts, img.affine, cfg)
    X, sl, shape = am.build_input(ct, ts, parts, cfg)
    assert X.shape[0] == 5 and X.dtype == np.float32 and shape == ct.shape[::-1]
    assert X[0].min() >= -1.0 and X[0].max() <= 1.0 and X[1].min() >= 0.0 and X[1].max() <= 1.0
    assert X[3].sum() == (parts == 1).sum() and X[4].sum() == (parts == 2).sum()
    assert X[2].sum() == (ts == cfg["labels"]["heart"]).sum()


@pytest.fixture(scope="session")
def weights(tmp_path_factory):
    return am.assemble_weights(tmp_path_factory.mktemp("weights") / am.DEFAULT_WEIGHTS.name)


@needs_torch
def test_weights_load_and_predict(weights):
    model, dev = am.load_model(weights, "cpu")
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 1) == 62.2
    X = np.random.default_rng(0).uniform(0, 1, (5, 70, 64, 64)).astype(np.float32)
    prob = am.tiled_predict(model, X, dev)
    assert prob.shape == (2, 70, 64, 64) and 0.0 <= prob.min() and prob.max() <= 1.0


@needs_torch
def test_pipeline_with_swinunetr(fake_dir, cfg, weights, tmp_path):
    from calcification_phenotype import pipeline
    cfg["calcium"].update(aortic_model="swinunetr", aortic_model_weights=str(weights), aortic_model_device="cpu")
    row = pipeline.run_case("SWIN", fake_dir / "phantom_ct.nii.gz", tmp_path, cfg, ts=fake_dir / "phantom_ts.nii.gz",
                            coronary_region=fake_dir / "phantom_coronary_region.nii.gz")
    assert row["status"] == "ok" and row["aortic_model"] == "swinunetr"
    assert {"ac_seed_vox", "avc_seed_vox"} <= set(row)
    assert (tmp_path / "work" / "SWIN" / "aortic_model_qc.nii.gz").exists()
    assert row["cac_agatston"] > 0


@needs_torch
def test_training_smoke(fake_dir, cfg, tmp_path):
    """Phantom labels from the proximity pipeline -> AC (TAC-A / TAC-D) / AVC target -> one training forward pass."""
    from calcification_phenotype import pipeline
    pipeline.run_case("TR", fake_dir / "phantom_ct.nii.gz", tmp_path, cfg, ts=fake_dir / "phantom_ts.nii.gz",
                      coronary_region=fake_dir / "phantom_coronary_region.nii.gz")
    lab_img = load_canonical(tmp_path / "TR_labels.nii.gz")
    lab = np.asarray(lab_img.dataobj)
    save_like(np.where(np.isin(lab, [2, 3]), 1, np.where(lab == 4, 2, 0)), lab_img, tmp_path / "acavc.nii.gz")
    _, ts, img = _phantom(fake_dir)
    save_like(am.aorta_parts(ts, img.affine, cfg), img, tmp_path / "parts.nii.gz")
    m = tmp_path / "train.csv"
    with open(m, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "fold", "ct", "acavc", "ts", "parts"])
        for i in range(2):
            w.writerow([f"case{i}", i, fake_dir / "phantom_ct.nii.gz", tmp_path / "acavc.nii.gz",
                        fake_dir / "phantom_ts.nii.gz", tmp_path / "parts.nii.gz"])
    spec = importlib.util.spec_from_file_location("train_acavc", ROOT / "training" / "train_swinunetr_acavc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--manifest", str(m), "--out-dir", str(tmp_path / "run"), "--fold", "1", "--smoke", "--device", "cpu"])
