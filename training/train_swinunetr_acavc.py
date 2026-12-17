#!/usr/bin/env python3
"""Train the SwinUNETR aortic calcium (AC) / aortic valve calcium (AVC) seed model (recipe of the released weights).

Every default below is the value used for model_weights/swinunetr_acavc_v1.pth (see MODEL_CARD.md):

  network       MONAI SwinUNETR(spatial_dims=3, in_channels=5, out_channels=2, feature_size=48), random init,
                gradient checkpointing on
  input         5 channels, see calcification_phenotype.aortic_model.build_input (shared with inference)
  sampling      per case and iteration 6 random 64^3 patches; 70 % centred on a labelled voxel (AC or AVC), 30 %
                uniform (validation: 90 % / 10 %)
  augmentation  random flip along each of the 3 axes, p = 0.5 each (no intensity, rotation or scaling augmentation)
  batch         1 case = 6 patches per optimizer step
  loss          batch-global soft Tversky per channel (alpha 0.3 FP, beta 0.7 FN), channel weights AC 1 : AVC 3
  optimizer     AdamW, lr 2e-4, weight decay 1e-5; 5 linear warm-up epochs (0.1x -> 1x), then cosine to 1e-7
  epochs        150; validation every 5 epochs; checkpoint = best mean (AC, AVC) validation patch Dice
  seed          42 (+ fold)
  splits        --fold k: 5-fold cross-validation by patient (manifest column `fold`);
                --all-data: final model, random 90 % train / 10 % validation (validation = checkpoint selection only)

Manifest CSV columns: name, fold, ct, acavc, ts, parts
  ct     1 mm isotropic CT (HU)
  acavc  manual label map on the CT grid: 1 = aortic calcium (AC), 2 = aortic valve calcium (AVC)
  ts     TotalSegmentator `total` multi-label output on the CT grid
  parts  aortic root / body map from `python -m calcification_phenotype.cli parts --ct CT --ts TS --out PARTS`

Usage
  python training/train_swinunetr_acavc.py --manifest train.csv --fold 0 --out-dir runs/fold0      # one CV fold
  python training/train_swinunetr_acavc.py --manifest train.csv --all-data --out-dir runs/final    # final model
Requires torch and monai (>= 1.5). A GPU with >= 24 GB is recommended.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calcification_phenotype.aortic_model import (PATCH, CHANNELS_OUT, build_input, build_swinunetr,  # noqa: E402
                                                  model_ornt, to_model_frame)
from calcification_phenotype.calcium import load_canonical  # noqa: E402
from calcification_phenotype.config import load_config  # noqa: E402


def load_case(row: dict, cfg: dict, cache_dir: str | None = None):
    """-> (X 5-channel input, Y 2-channel AC / AVC target), both in the model frame and cropped to the ROI."""
    cp = os.path.join(cache_dir, f"{row['name']}_acavc.npz") if cache_dir else None
    if cp and os.path.exists(cp):
        d = np.load(cp)
        return d["X"].astype(np.float32), d["Y"].astype(np.float32)
    ornt = model_ornt(nib.load(row["ct"]).affine)          # network sees the CT's stored voxel order
    ct = np.asarray(load_canonical(row["ct"]).get_fdata(dtype=np.float32))
    ts = np.asarray(load_canonical(row["ts"]).dataobj).astype(np.int16)
    parts = np.asarray(load_canonical(row["parts"]).dataobj).astype(np.int16)
    acavc = to_model_frame(np.asarray(load_canonical(row["acavc"]).dataobj).astype(np.int16), ornt)
    X, sl, _ = build_input(ct, ts, parts, cfg, ornt)
    Y = np.stack([(acavc[sl] == 1), (acavc[sl] == 2)], 0).astype(np.float32)
    if cp:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cp, X=X.astype(np.float16), Y=Y.astype(np.uint8))
    return X, Y


def pad_to_patch(v):
    pads = [max(0, PATCH[i] - v.shape[i + 1]) for i in range(3)]
    return np.pad(v, ((0, 0), *[(0, p) for p in pads]), constant_values=0) if any(pads) else v


def sample_patches(X, Y, k, pos_frac, rng):
    X, Y = pad_to_patch(X), pad_to_patch(Y)
    _, Z, Yy, Xx = X.shape
    pz, py, px = PATCH
    pos = np.argwhere(Y.sum(0) > 0)
    xb, yb = [], []
    for _ in range(k):
        if len(pos) and rng.random() < pos_frac:
            cz, cy, cx = pos[rng.randrange(len(pos))]
            z0 = min(max(cz - pz // 2, 0), Z - pz); y0 = min(max(cy - py // 2, 0), Yy - py); x0 = min(max(cx - px // 2, 0), Xx - px)
        else:
            z0 = rng.randint(0, Z - pz); y0 = rng.randint(0, Yy - py); x0 = rng.randint(0, Xx - px)
        xp = X[:, z0:z0 + pz, y0:y0 + py, x0:x0 + px]
        yp = Y[:, z0:z0 + pz, y0:y0 + py, x0:x0 + px]
        for ax in (1, 2, 3):                                  # augmentation: random flips
            if rng.random() < 0.5:
                xp, yp = np.flip(xp, ax), np.flip(yp, ax)
        xb.append(np.ascontiguousarray(xp)); yb.append(np.ascontiguousarray(yp))
    return np.stack(xb), np.stack(yb)


def weighted_tversky(logits, target, w=(1.0, 3.0), a=0.3, b=0.7, eps=1e-6):
    import torch
    p = torch.sigmoid(logits)
    dims = (0, 2, 3, 4)                                       # batch + space, per channel
    tp = (p * target).sum(dims); fp = (p * (1 - target)).sum(dims); fn = ((1 - p) * target).sum(dims)
    tv = (tp + eps) / (tp + a * fp + b * fn + eps)
    wv = torch.tensor(w, device=logits.device, dtype=tv.dtype)
    return ((1 - tv) * wv).sum() / wv.sum()


def dice_per_class(logits, target, thr=0.0):
    p = (logits > thr).float()
    out = []
    for c in range(target.shape[1]):
        s = target[:, c].sum() + p[:, c].sum()
        out.append((2 * (target[:, c] * p[:, c]).sum() / s).item() if s > 0 else None)
    return out


def main(argv=None):
    import torch
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    from torch.utils.data import DataLoader, Dataset

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--all-data", action="store_true", help="final model: 90 %% train / 10 %% validation")
    ap.add_argument("--config", default=None, help="label ids etc. (merged over configs/default.yaml)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--ppc", type=int, default=6, help="patches per case per step (= batch size)")
    ap.add_argument("--pos-frac", type=float, default=0.7)
    ap.add_argument("--feature-size", type=int, default=48)
    ap.add_argument("--ch-weights", default="1,3", help="Tversky channel weights AC,AVC")
    ap.add_argument("--tversky-alpha", type=float, default=0.3)
    ap.add_argument("--tversky-beta", type=float, default=0.7)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    ap.add_argument("--smoke", action="store_true", help="2 training cases, one forward pass + loss, then exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    random.seed(args.seed + args.fold); np.random.seed(args.seed + args.fold); torch.manual_seed(args.seed + args.fold)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    w = tuple(float(x) for x in args.ch_weights.split(","))
    loss_fn = lambda o, y: weighted_tversky(o, y, w, args.tversky_alpha, args.tversky_beta)  # noqa: E731

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    base = Path(args.manifest).resolve().parent
    for r in rows:
        for k in ("ct", "acavc", "ts", "parts"):
            r[k] = r[k] if os.path.isabs(r[k]) else str(base / r[k])
    if args.all_data:
        sh = rows[:]; random.Random(args.seed).shuffle(sh)
        ncut = max(1, int(0.1 * len(sh))); va, tr = sh[:ncut], sh[ncut:]
    else:
        tr = [r for r in rows if int(r["fold"]) != args.fold]
        va = [r for r in rows if int(r["fold"]) == args.fold]
    if args.smoke:
        tr, va = tr[:2], va[:1]
    print(f"[acavc] fold {args.fold}: train {len(tr)} / val {len(va)}", flush=True)

    class CaseDS(Dataset):
        def __init__(self, rows_, training):
            self.rows, self.training, self.rng = rows_, training, random.Random(args.seed)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            X, Y = load_case(self.rows[i], cfg, args.cache_dir)
            xb, yb = sample_patches(X, Y, args.ppc, args.pos_frac if self.training else 0.9, self.rng)
            return torch.from_numpy(xb).float(), torch.from_numpy(yb).float()

    tr_ld = DataLoader(CaseDS(tr, True), batch_size=1, shuffle=True, num_workers=0 if args.smoke else args.num_workers)
    va_ld = DataLoader(CaseDS(va, False), batch_size=1, shuffle=False, num_workers=0 if args.smoke else 2)

    model = build_swinunetr(args.feature_size, use_checkpoint=True).to(device)
    print(f"[acavc] params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = SequentialLR(opt, [LinearLR(opt, 0.1, 1.0, args.warmup),
                               CosineAnnealingLR(opt, T_max=args.epochs - args.warmup, eta_min=1e-7)],
                         milestones=[args.warmup])

    if args.smoke:
        xb, yb = next(iter(tr_ld))
        out = model(xb[0].to(device))
        print(f"[acavc] smoke X {tuple(xb[0].shape)} out {tuple(out.shape)} loss {loss_fn(out, yb[0].to(device)).item():.4f}")
        print("smoke OK")
        return

    def save(name, epoch, best):
        torch.save({"epoch": epoch, "fold": args.fold, "model_state_dict": model.state_dict(), "best_dice": best,
                    "feature_size": args.feature_size}, os.path.join(args.out_dir, name))

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train(); tl = 0.0; n = 0
        for xb, yb in tr_ld:
            xb, yb = xb[0].to(device), yb[0].to(device)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
            tl += loss.item(); n += 1
        sched.step()
        msg = f"[acavc] epoch {epoch}/{args.epochs} loss {tl / max(n, 1):.4f}"
        if epoch % args.val_every == 0 or epoch == args.epochs:
            model.eval(); acc = {c: [] for c in CHANNELS_OUT}
            with torch.no_grad():
                for xb, yb in va_ld:
                    for c, d in zip(CHANNELS_OUT, dice_per_class(model(xb[0].to(device)).cpu(), yb[0])):
                        if d is not None:
                            acc[c].append(d)
            md = {c: (float(np.mean(v)) if v else float("nan")) for c, v in acc.items()}
            mean = float(np.nanmean(list(md.values())))
            msg += " " + " ".join(f"{c}={md[c]:.3f}" for c in CHANNELS_OUT) + f" mean={mean:.3f} (best {best:.3f})"
            if mean > best:
                best = mean
                save("best_model.pth", epoch, best)
                msg += " -> new best"
        print(msg, flush=True)
    save("last_model.pth", args.epochs, best)
    print(f"[acavc] DONE fold {args.fold} best {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
