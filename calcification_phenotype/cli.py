"""Command line interface.

  python -m calcification_phenotype.cli segment  --ct CT.nii.gz|DICOM_DIR --out ts.nii.gz
  python -m calcification_phenotype.cli calcium  --ct CT.nii.gz --ts ts.nii.gz --id CASE --out-dir out/
  python -m calcification_phenotype.cli batch    --manifest manifest.csv --out-dir out/
  python -m calcification_phenotype.cli survival --cohort cohort.csv --out-dir out/ [--n-boot 50 ...]
  python -m calcification_phenotype.cli km       --cohort cohort.csv --out out/km.png
  python -m calcification_phenotype.cli weights  [--out model_weights/swinunetr_acavc_v1.pth]
  python -m calcification_phenotype.cli parts    --ct CT_iso.nii.gz --ts ts.nii.gz --out parts.nii.gz
Every command accepts --config my.yaml (merged over configs/default.yaml); configs/paper.yaml = settings of the paper.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .config import load_config


def _cfg(a):
    ov = {"survival": {}, "calcium": {}}
    for k, name in (("n_boot", "n_boot_ci"), ("n_boot_paired", "n_boot_paired"), ("n_boot_or", "n_boot_or"),
                    ("n_jobs", "n_jobs")):
        if getattr(a, k, None) is not None:
            ov["survival"][name] = getattr(a, k)
    for k in ("aortic_model", "aortic_model_device"):
        if getattr(a, k, None) is not None:
            ov["calcium"][k] = getattr(a, k)
    return load_config(a.config, ov)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="calcification_phenotype", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("segment", help="run TotalSegmentator (task total) on one CT")
    p.add_argument("--ct", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("calcium", help="calcium + territories + scores for one CT")
    p.add_argument("--ct", required=True); p.add_argument("--id", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--ts", help="existing TotalSegmentator labels (else TotalSegmentator is run)")
    p.add_argument("--coronary-region", help="mask for the mock threshold CAC model")
    p.add_argument("--cac-seed", help="pre-computed CAC seed mask (skips the CAC model)")
    p = sub.add_parser("batch", help="calcium for every CT in a manifest CSV -> calcium_table.csv")
    p.add_argument("--manifest", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--no-ts", action="store_true", help="never run TotalSegmentator (manifest must give ts)")
    p = sub.add_parser("survival", help="Table 5 / follow-up / Table 6 CSVs from a cohort CSV")
    p.add_argument("--cohort", required=True); p.add_argument("--out-dir", required=True)
    p = sub.add_parser("km", help="Kaplan-Meier figure by calcium category")
    p.add_argument("--cohort", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("weights", help="assemble the SwinUNETR AC/AVC weights from model_weights/*.part* + SHA-256 check")
    p.add_argument("--out", default=None, help="default: model_weights/swinunetr_acavc_v1.pth")
    p = sub.add_parser("parts", help="aortic root / body input channels of the AC/AVC model (1 root, 2 body)")
    p.add_argument("--ct", required=True, help="CT on the grid of --ts (only its geometry is used)")
    p.add_argument("--ts", required=True); p.add_argument("--out", required=True)
    for name in ("calcium", "batch"):
        sub.choices[name].add_argument("--aortic-model", choices=["proximity", "swinunetr"],
                                       help="override calcium.aortic_model")
        sub.choices[name].add_argument("--aortic-model-device", help="override calcium.aortic_model_device")
    for p in sub.choices.values():
        p.add_argument("--config", default=None)
        p.add_argument("--n-boot", type=int, help="override survival.n_boot_ci")
        p.add_argument("--n-boot-paired", type=int, help="override survival.n_boot_paired")
        p.add_argument("--n-boot-or", type=int, help="override survival.n_boot_or")
        p.add_argument("--n-jobs", type=int, help="override survival.n_jobs")
    a = ap.parse_args(argv)
    cfg = _cfg(a)
    t0 = time.time()

    if a.cmd == "segment":
        from . import segment
        work = Path(a.out).parent
        ct = segment.ensure_nifti(a.ct, work)
        print(segment.run_totalsegmentator(ct, a.out, cfg, Path(a.out).with_suffix(".log")))
    elif a.cmd == "calcium":
        from .pipeline import run_case
        row = run_case(a.id, a.ct, a.out_dir, cfg, ts=a.ts, coronary_region=a.coronary_region, cac_seed=a.cac_seed)
        print(json.dumps(row, indent=1, default=float))
    elif a.cmd == "batch":
        from .pipeline import run_manifest
        t = run_manifest(a.manifest, a.out_dir, cfg, run_ts=not a.no_ts)
        cols = [c for c in ("id", "status", "cac_agatston", "avc_agatston", "taca_agatston", "tacd_agatston",
                            "tac_agatston", "territory_method") if c in t]
        print(t[cols].to_string(index=False))
    elif a.cmd == "survival":
        from .survival import run_survival
        r = run_survival(pd.read_csv(a.cohort), cfg, a.out_dir)
        L = r["long"]
        show = L[L.part == "T5"][["endpoint", "model", "C-index: Internal (95% CI)", "C-index: External (95% CI)"]]
        pd.set_option("display.width", 200)
        print(show.to_string(index=False))
        print("wrote:", ", ".join(r["files"]))
    elif a.cmd == "km":
        from .km import plot_km
        print(plot_km(pd.read_csv(a.cohort), cfg, a.out)["png"])
    elif a.cmd == "weights":
        from . import aortic_model
        out = aortic_model.assemble_weights(a.out or aortic_model.DEFAULT_WEIGHTS)
        print(f"{out}  sha256 {aortic_model.sha256_of([out])}  OK")
    elif a.cmd == "parts":
        import numpy as np
        from . import aortic_model, calcium
        ct_img = calcium.load_canonical(a.ct)
        ts = np.asarray(calcium.load_canonical(a.ts).dataobj).astype(np.int16)
        parts = aortic_model.aorta_parts(ts, ct_img.affine, cfg)
        calcium.save_like(parts, ct_img, a.out)
        print(f"{a.out}: root {(parts == 1).sum()} vox, body {(parts == 2).sum()} vox")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
