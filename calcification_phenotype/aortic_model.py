"""SwinUNETR aortic calcium (AC) / aortic valve calcium (AVC) seed model.

The trained weights ship in `model_weights/` as < 50 MB parts (GitHub file-size limit) and are re-assembled and
SHA-256 checked on first use (`assemble_weights`). See MODEL_CARD.md for the training recipe.

Inference (identical to the training input pipeline):
  aorta parts  : TotalSegmentator aorta -> centerline (territories.aorta_centerline); valve = centerline point
                 nearest the heart centroid; ROOT (1) = aorta within `aortic_root_input_mm` (30 mm) arc length of
                 the valve, BODY (2) = the rest, cut at the inferior edge of T12 (abdominal aorta dropped)
  ROI          : dilate(heart | aorta, 11 voxels, 6-connected), cropped to its bounding box, CT = -1024 outside
  5-ch input   : [CT clipped -1024..3071 HU -> [-1, 1], CT 130..1500 HU window -> [0, 1], heart, root, body]
  network      : MONAI SwinUNETR(spatial_dims=3, in_channels=5, out_channels=2 [AC, AVC], feature_size=48)
  tiling       : 64^3 tiles with stride 64 (last tile per axis shifted inward; overlaps merged by voxel-wise max)
  output       : sigmoid > 0.5, then per axial slice 8-connected components with <= 3 pixels are dropped

Arrays enter and leave in nibabel RAS-canonical (x, y, z) order. Internally they are put back into the voxel order of
the CT file as stored on disk and transposed to (z, y, x), exactly as in training and in the paper's pipeline (which fed
the stored array of each 1 mm CT). Without a stored affine the LAS order of most training CTs (72 / 79) is used.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree

from .territories import aorta_centerline, cumarc

REPO = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO / "model_weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "swinunetr_acavc_v1.pth"
PATCH = (64, 64, 64)
CHANNELS_OUT = ("AC", "AVC")
CROSS = generate_binary_structure(3, 1)


# ----------------------------------------------------------------------------- input channels
def hu_norm(ct: np.ndarray) -> np.ndarray:
    return (np.clip(ct, -1024.0, 3071.0) - 1023.5) / 2047.5


def calc_window(ct: np.ndarray) -> np.ndarray:
    return np.clip((ct - 130.0) / (1500.0 - 130.0), 0.0, 1.0).astype(np.float32)


RAS_ORNT = nib.orientations.axcodes2ornt("RAS")
LAS_ORNT = nib.orientations.axcodes2ornt("LAS")


def model_ornt(stored_affine: np.ndarray | None = None) -> np.ndarray:
    """Voxel orientation fed to the network: that of the CT file on disk (as trained), LAS if unknown."""
    return nib.orientations.io_orientation(stored_affine) if stored_affine is not None else LAS_ORNT


def to_model_frame(a: np.ndarray, ornt: np.ndarray = LAS_ORNT) -> np.ndarray:
    """RAS-canonical (x, y, z) -> stored voxel order `ornt`, transposed to (z, y, x)."""
    stored = nib.orientations.apply_orientation(a, nib.orientations.ornt_transform(RAS_ORNT, ornt))
    return np.ascontiguousarray(stored.transpose(2, 1, 0))


def from_model_frame(a: np.ndarray, ornt: np.ndarray = LAS_ORNT) -> np.ndarray:
    """Inverse of `to_model_frame`."""
    return np.ascontiguousarray(
        nib.orientations.apply_orientation(a.transpose(2, 1, 0), nib.orientations.ornt_transform(ornt, RAS_ORNT)))


def aorta_parts(ts: np.ndarray, affine: np.ndarray, cfg: dict) -> np.ndarray:
    """TotalSegmentator labels (RAS-canonical) -> uint8 map: 1 = aortic root, 2 = thoracic aortic body, 0 = other."""
    lab = cfg["labels"]
    out = np.zeros(ts.shape, np.uint8)
    aorta = ts == lab["aorta"]
    aor, heart = np.argwhere(aorta), np.argwhere(ts == lab["heart"])
    if len(aor) == 0 or len(heart) == 0:
        return out
    cl = aorta_centerline(aorta, affine, cfg["territories"]["spline_smooth"])
    s = cumarc(cl)
    hc = nib.affines.apply_affine(affine, heart).mean(0)
    valve = int(np.argmin(np.linalg.norm(cl - hc, axis=1)))
    cl_lab = np.where(np.abs(s - s[valve]) < cfg["calcium"]["aortic_root_input_mm"], 1, 2).astype(np.uint8)
    world = nib.affines.apply_affine(affine, aor)
    _, nn = cKDTree(cl).query(world)
    v = cl_lab[nn]
    t12 = np.argwhere(ts == lab.get("vertebrae_T12", -1))
    if len(t12):                                   # RAS world: +z = superior
        v[(v == 2) & (world[:, 2] < nib.affines.apply_affine(affine, t12)[:, 2].min())] = 0
    out[tuple(aor.T)] = v
    return out


def build_input(ct: np.ndarray, ts: np.ndarray, parts: np.ndarray, cfg: dict, ornt: np.ndarray = LAS_ORNT,
                dil: int = 11):
    """RAS-canonical CT / labels / parts -> (5-channel float32 input in the model frame, crop slices, frame shape)."""
    lab = cfg["labels"]
    ctm, tsm, prm = (to_model_frame(a, ornt) for a in (ct.astype(np.float32), ts, parts))
    roi = binary_dilation((tsm == lab["heart"]) | (tsm == lab["aorta"]), CROSS, iterations=dil)
    if not roi.any():
        raise RuntimeError("empty heart / aorta ROI")
    zz, yy, xx = np.where(roi)
    sl = (slice(zz.min(), zz.max() + 1), slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    ctc = ctm[sl].copy()
    ctc[~roi[sl]] = -1024.0
    X = np.stack([hu_norm(ctc), calc_window(ctc), (tsm[sl] == lab["heart"]).astype(np.float32),
                  (prm[sl] == 1).astype(np.float32), (prm[sl] == 2).astype(np.float32)], 0).astype(np.float32)
    return X, sl, ctm.shape


# ----------------------------------------------------------------------------- weights
def _expected_sha256(name: str, sums: Path) -> str:
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0]
    raise KeyError(f"{name} not listed in {sums}")


def sha256_of(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()


def weight_parts(name: str = DEFAULT_WEIGHTS.name, parts_dir: Path = WEIGHTS_DIR) -> list[Path]:
    parts = sorted(Path(parts_dir).glob(f"{name}.part*"))
    if not parts:
        raise FileNotFoundError(f"no {name}.part* files in {parts_dir}")
    return parts


def assemble_weights(out: str | Path = DEFAULT_WEIGHTS, parts_dir: str | Path = WEIGHTS_DIR) -> Path:
    """Concatenate `<name>.part*` from parts_dir into `out` and check it against parts_dir/SHA256SUMS."""
    out, parts_dir = Path(out), Path(parts_dir)
    parts = weight_parts(out.name, parts_dir)
    want = _expected_sha256(out.name, parts_dir / "SHA256SUMS")
    got = sha256_of(parts)
    if got != want:
        raise ValueError(f"SHA-256 mismatch for {out.name}: parts give {got}, expected {want}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as w:
        for p in parts:
            w.write(p.read_bytes())
    os.replace(tmp, out)
    return out


def resolve_weights(path: str | Path | None) -> Path:
    """Absolute weights path (relative paths are taken from the repository root); assembled from parts if missing."""
    p = Path(path) if path else DEFAULT_WEIGHTS
    if not p.is_absolute():
        p = REPO / p
    if not p.exists():
        assemble_weights(p, WEIGHTS_DIR)
    return p


# ----------------------------------------------------------------------------- network
def build_swinunetr(feature_size: int = 48, use_checkpoint: bool = False):
    from monai.networks.nets import SwinUNETR
    return SwinUNETR(spatial_dims=3, in_channels=5, out_channels=len(CHANNELS_OUT), feature_size=feature_size,
                     use_checkpoint=use_checkpoint)


def _device(name: str):
    import torch
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


_CACHE: dict = {}


def load_model(weights: str | Path | None = None, device: str = "auto"):
    """-> (SwinUNETR in eval mode, torch.device). Cached per (weights, device)."""
    import torch
    w, dev = resolve_weights(weights), _device(device)
    key = (str(w), str(dev))
    if key not in _CACHE:
        ck = torch.load(str(w), map_location=dev, weights_only=True)
        model = build_swinunetr(int(ck.get("feature_size", 48))).to(dev)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        _CACHE[key] = model.eval()
    return _CACHE[key], dev


def tiled_predict(model, X: np.ndarray, device) -> np.ndarray:
    """(5, Z, Y, X) input -> (2, Z, Y, X) sigmoid probabilities on 64^3 tiles."""
    import torch
    pz, py, px = PATCH
    _, Z, Y, Xn = X.shape
    pad = [max(0, PATCH[i] - (Z, Y, Xn)[i]) for i in range(3)]
    Xp = np.pad(X, ((0, 0), (0, pad[0]), (0, pad[1]), (0, pad[2])), constant_values=0)
    _, Zp, Yp, Xp2 = Xp.shape
    out = np.zeros((len(CHANNELS_OUT), Zp, Yp, Xp2), np.float32)
    with torch.no_grad():
        for z0 in range(0, Zp, pz):
            for y0 in range(0, Yp, py):
                for x0 in range(0, Xp2, px):
                    z0_, y0_, x0_ = min(z0, Zp - pz), min(y0, Yp - py), min(x0, Xp2 - px)
                    t = torch.from_numpy(Xp[None, :, z0_:z0_ + pz, y0_:y0_ + py, x0_:x0_ + px]).float().to(device)
                    p = torch.sigmoid(model(t))[0].cpu().numpy()
                    view = out[:, z0_:z0_ + pz, y0_:y0_ + py, x0_:x0_ + px]
                    np.maximum(view, p, out=view)
    return out[:, :Z, :Y, :Xn]


def cc_filter(mask: np.ndarray, max_drop: int = 3) -> np.ndarray:
    """Per axial slice (axis 0 of the model frame): drop 8-connected components with <= max_drop pixels."""
    out = np.zeros(mask.shape, bool)
    for z in range(mask.shape[0]):
        lab, n = cc_label(mask[z], structure=np.ones((3, 3)))
        if n:
            keep = np.bincount(lab.ravel()) > max_drop
            keep[0] = False
            out[z] = keep[lab]
    return out


def predict_acavc(ct: np.ndarray, ts: np.ndarray, affine: np.ndarray, cfg: dict, parts: np.ndarray | None = None,
                  stored_affine: np.ndarray | None = None):
    """RAS-canonical CT (HU, 1 mm iso) + TotalSegmentator labels -> (AC mask, AVC mask, parts), RAS-canonical.

    stored_affine: affine of the 1 mm CT file as stored on disk (sets the voxel order fed to the network)."""
    c = cfg["calcium"]
    if parts is None:
        parts = aorta_parts(ts, affine, cfg)
    ornt = model_ornt(stored_affine)
    model, dev = load_model(c.get("aortic_model_weights"), c.get("aortic_model_device", "auto"))
    X, sl, shape = build_input(ct, ts, parts, cfg, ornt)
    prob = tiled_predict(model, X, dev)
    masks = []
    for ci in range(len(CHANNELS_OUT)):
        full = np.zeros(shape, bool)
        full[sl] = cc_filter(prob[ci] > c["aortic_model_threshold"], c["aortic_model_drop_px"])
        masks.append(from_model_frame(full, ornt))
    return masks[0], masks[1], parts
