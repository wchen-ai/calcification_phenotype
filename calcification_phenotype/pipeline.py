"""One CT end to end: (DICOM ->) NIfTI -> TotalSegmentator -> 1 mm iso -> seed models -> calcium -> territories -> scores."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from . import calcium, scoring, segment, territories


def run_case(case_id: str, ct, out_dir, cfg: dict, ts=None, coronary_region=None, cac_seed=None,
             run_ts: bool = True) -> dict:
    """Process one CT. Writes <out_dir>/<case_id>_labels.nii.gz (1 CAC, 2 TAC-A, 3 TAC-D, 4 AVC; 1 mm iso,
    RAS-canonical) and <case_id>_calcium.json; returns the per-scan row.

    ct              NIfTI file or DICOM series directory
    ts              existing TotalSegmentator multi-label NIfTI on the CT grid (skips TotalSegmentator)
    coronary_region optional mask for the mock threshold CAC model
    cac_seed        optional pre-computed CAC seed mask (skips the CAC model)
    """
    out_dir = Path(out_dir)
    work = out_dir / "work" / case_id
    work.mkdir(parents=True, exist_ok=True)
    ct_path = segment.ensure_nifti(ct, work)
    if ts is None:
        if not run_ts:
            raise ValueError("no segmentation given and run_ts=False")
        ts = segment.run_totalsegmentator(ct_path, work / "ts.nii.gz", cfg, work / "ts.log")
    staged = segment.stage_iso(ct_path, ts, work, cfg["segmentation"]["iso_mm"],
                               {"coronary": coronary_region, "cacseed": cac_seed})

    ct_img = calcium.load_canonical(staged["ct"])
    ct_arr = np.asarray(ct_img.get_fdata(dtype=np.float32))
    ts_arr = np.asarray(calcium.load_canonical(staged["ts"]).dataobj).astype(np.int16)
    zooms = tuple(float(z) for z in ct_img.header.get_zooms()[:3])
    if "cacseed" in staged:
        seed = np.asarray(calcium.load_canonical(staged["cacseed"]).dataobj) > 0
    elif cfg["calcium"]["cac_model"] == "command":
        seed = calcium.cac_seed_command(staged["ct"], staged["ts"], work / "cac_seed.nii.gz", cfg)
    elif cfg["calcium"]["cac_model"] == "threshold":
        cor = np.asarray(calcium.load_canonical(staged["coronary"]).dataobj) if "coronary" in staged else None
        seed = calcium.cac_seed_threshold(ct_arr, ts_arr, cfg, cor)
    else:
        raise ValueError(f"unknown calcium.cac_model {cfg['calcium']['cac_model']!r}")

    am = cfg["calcium"]["aortic_model"]
    aortic_seed, ainfo = None, {"aortic_model": am}
    if am == "swinunetr":
        from . import aortic_model
        stored_affine = nib.load(str(staged["ct"])).affine       # voxel order of the 1 mm CT on disk (as trained)
        ac, avc, parts = aortic_model.predict_acavc(ct_arr, ts_arr, ct_img.affine, cfg, stored_affine=stored_affine)
        aortic_seed = ac | avc
        qc = parts.copy()                       # QC map: 1 root / 2 body input channels, 3 AC seed, 4 AVC seed
        qc[ac] = 3
        qc[avc] = 4
        calcium.save_like(qc, ct_img, work / "aortic_model_qc.nii.gz")
        ainfo.update(ac_seed_vox=int(ac.sum()), avc_seed_vox=int(avc.sum()))
    elif am != "proximity":
        raise ValueError(f"unknown calcium.aortic_model {am!r}")

    calcseg, cinfo = calcium.extract_calcium(ct_arr, ts_arr, zooms, seed, cfg, aortic_seed=aortic_seed)
    labels, tinfo = territories.split_territories(calcseg, ts_arr, ct_img.affine, cfg)
    scores = scoring.score_labels(ct_arr, labels, float(np.prod(zooms)))
    lab_path = calcium.save_like(labels, ct_img, out_dir / f"{case_id}_labels.nii.gz")
    row = {"id": case_id, "status": "ok", **scores, "cac_class": scoring.cac_class(scores["cac_agatston"]),
           **ainfo, **cinfo, **tinfo, "voxel_mm3": round(float(np.prod(zooms)), 4), "labels_file": lab_path.name}
    (out_dir / f"{case_id}_calcium.json").write_text(json.dumps(row, indent=1, default=float))
    return row


def run_manifest(manifest, out_dir, cfg: dict, run_ts: bool = True) -> pd.DataFrame:
    """Manifest CSV columns: id, ct [, ts, coronary_region, cac_seed]. Relative paths are resolved against the
    manifest folder. Writes <out_dir>/calcium_table.csv (one row per CT; failures keep going)."""
    manifest = Path(manifest)
    m = pd.read_csv(manifest, dtype=str).fillna("")
    res = lambda p: (str(p) if Path(p).is_absolute() else str(manifest.parent / p)) if p else None
    rows = []
    for r in m.to_dict("records"):
        try:
            rows.append(run_case(r["id"], res(r["ct"]), out_dir, cfg, ts=res(r.get("ts", "")),
                                 coronary_region=res(r.get("coronary_region", "")), cac_seed=res(r.get("cac_seed", "")),
                                 run_ts=run_ts))
        except Exception as e:   # one bad case must not stop a batch
            rows.append({"id": r["id"], "status": f"error: {type(e).__name__}: {e}"})
    t = pd.DataFrame(rows)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(out_dir) / "calcium_table.csv", index=False)
    return t
