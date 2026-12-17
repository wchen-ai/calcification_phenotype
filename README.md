# Cardiovascular Calcification Phenotyping on Chest CT

This repository contains the image-processing and statistical analysis code accompanying the submitted manuscript.
The pipeline quantifies cardiovascular calcification phenotypes on chest CT and evaluates their associations with
clinical outcomes.

```
CT (DICOM or NIfTI)
  -> TotalSegmentator (task "total": heart, aorta, left subclavian artery, ribs)
  -> seed models: CAC = DeepCAC-style CAC network (external) | aortic AC + AVC = SwinUNETR (weights included)
  -> calcium extraction (HU >= 130; seeds; 3 mm leashed growth; rib / contrast guards)
  -> aortic territories by arc length along the aortic centerline:
       AVC 0-20 mm from the valve | TAC-A 20 mm -> left-subclavian takeoff | TAC-D beyond
  -> scores per territory: classic Agatston (peak-HU weight), voxel-weighted Agatston, mass, volume
  -> survival analysis: Cox / logistic (ridge), C-index / AUROC with bootstrap CIs, Kaplan-Meier by category
```

A small **synthetic** dataset (synthetic phantom CT + synthetic cohort, fixed seed) is included so the whole
pipeline can be run and tested without any patient data, GPU, TotalSegmentator or CAC-model weights.
The trained **SwinUNETR aortic / aortic-valve calcium model** (weights, inference and training code, training
recipe) is included; see [`MODEL_CARD.md`](MODEL_CARD.md).

## Install

```bash
pip install -r requirements.txt          # Python >= 3.9
# Optional: automated anatomical segmentation
pip install TotalSegmentator             # downloads weights on first use
# Optional: SwinUNETR inference and training
pip install torch "monai>=1.5"
```

Run the commands from the repository root (or `pip install -e .`): the model weights are read from `model_weights/`.

## Quickstart with synthetic data

Run from the repository root (no installation of the package needed):

```bash
# 1. (re)generate the synthetic dataset in data/fake/ (fixed seed)
python scripts/make_fake_data.py

# 2. phantom CT -> calcium -> territories -> scores (uses the pre-made simulated anatomical segmentation mask)
python -m calcification_phenotype.cli batch --manifest data/fake/phantom_manifest.csv --out-dir outputs/phantom --no-ts

# 3. survival tables on the synthetic cohort, reduced bootstrap counts (~1 min on 4 cores)
python -m calcification_phenotype.cli survival --cohort data/fake/cohort.csv --out-dir outputs/survival --n-boot 200 --n-boot-paired 200 --n-boot-or 50

# 4. Kaplan-Meier figure by calcium category
python -m calcification_phenotype.cli km --cohort data/fake/cohort.csv --out outputs/km/km_by_calcium.png

# 5. assemble + SHA-256-check the SwinUNETR weights from model_weights/*.part* (also done automatically on first use)
python -m calcification_phenotype.cli weights

# 6. the phantom again with the trained SwinUNETR aortic model (CPU is fine, ~10 s)
python -m calcification_phenotype.cli batch --manifest data/fake/phantom_manifest.csv --out-dir outputs/phantom_swin --no-ts --aortic-model swinunetr

# 7. tests
python -m pytest -q tests
```

Expected: step 2 prints one row with `status ok`, CAC / AVC / TAC-A / TAC-D Agatston > 0 and
`territory_method lsa_junction`; step 3 writes `outputs/survival/Table_5_*.csv`, `Table_5_followup_*.csv`,
`Table_6_PREVENT_*.csv`; step 4 writes `outputs/km/km_by_calcium.png`; step 5 prints `sha256 7f22061a...  OK`;
step 6 prints `status ok` (the synthetic phantom is not real anatomy, so its aortic scores are not meaningful);
step 7 reports 24 passed (21 passed + 3 skipped without torch / monai).
Full bootstrap counts (1,000 / 2,000 / 500, the defaults) take roughly 10x longer than step 3.
`outputs/` is git-ignored.

## Running on real CTs

Use `--config configs/paper.yaml` to enable the SwinUNETR aortic model and the 20-mm AVC territory definition used
in the manuscript. Reproducing the manuscript's CAC quantification additionally requires the external DeepCAC model or
precomputed DeepCAC seed masks (see Model weights).

```bash
# one CT, TotalSegmentator run by the pipeline (GPU recommended)
python -m calcification_phenotype.cli calcium --ct CT.nii.gz --id CASE01 --out-dir out/ --config configs/paper.yaml
# DICOM series directory instead of NIfTI
python -m calcification_phenotype.cli calcium --ct /path/to/dicom_series/ --id CASE01 --out-dir out/
# re-use an existing TotalSegmentator multi-label output on the CT grid
python -m calcification_phenotype.cli calcium --ct CT.nii.gz --ts CT_ts.nii.gz --id CASE01 --out-dir out/
# many CTs: manifest with columns id, ct [, ts, coronary_region, cac_seed]
python -m calcification_phenotype.cli batch --manifest manifest.csv --out-dir out/
```

Outputs per CT: `<id>_labels.nii.gz` (1 mm isotropic, RAS-canonical; **1 = CAC, 2 = TAC-A, 3 = TAC-D, 4 = AVC**),
`<id>_calcium.json`; per batch: `calcium_table.csv` with `cac_agatston, avc_agatston, taca_agatston, tacd_agatston,
tac_agatston` (= A + D) and the matching `_mm3`, `_ag_voxel`, `_mass` columns, `contrast_native`, `territory_method`.

### Model weights

* **SwinUNETR aortic / aortic-valve calcium model (included).** `model_weights/swinunetr_acavc_v1.pth.part00`-`part05`
  (< 50 MB each because of the GitHub file-size limit) are concatenated into `model_weights/swinunetr_acavc_v1.pth` and
  checked against `model_weights/SHA256SUMS` on first use (`python -m calcification_phenotype.cli weights`). Enable it with
  `calcium.aortic_model: swinunetr` (`configs/paper.yaml`) or `--aortic-model swinunetr`. Architecture, inputs,
  training data, augmentation, loss, optimiser, learning rate, epochs, batch size and number of models trained are in
  [`MODEL_CARD.md`](MODEL_CARD.md). Training code: `training/train_swinunetr_acavc.py`.
  Per CT it also writes `work/<id>/aortic_model_qc.nii.gz` (1 root / 2 body input channels, 3 AC seed, 4 AVC seed).
* **TotalSegmentator** downloads its weights automatically on first use (see its documentation for licence terms).
* **CAC model (not included).** The paper's CAC seeds come from the published, pretrained DeepCAC network followed by
  the post-processing in `calcium.py`; its code and weights are available from its authors and are **not**
  redistributed here. Plug it in through the config:
  ```yaml
  calcium:
    cac_model: command
    cac_model_command: "python /path/to/cac_seed.py {ct} {ts} {out} {weights}"
    cac_model_weights: /path/to/cac_model_weights.hdf5
  ```
  The command must write a binary CAC seed mask on the grid of `{ct}` (1 mm iso). Alternatively pass a pre-computed
  seed mask with `--cac-seed`. The default `cac_model: threshold` is a **mock** (HU >= 130 inside a coronary-region
  mask, or inside the dilated heart minus the aortic zone) intended for the synthetic CT phantom and tests only.

## Method details

**Aortic seed model** (`aortic_model.py`, `configs/paper.yaml`): SwinUNETR on a 5-channel input (CT, CT calcium window,
heart, aortic root = aorta within 30 mm of the valve, thoracic aortic body down to T12) inside dilate(heart + aorta, 11),
64^3 tiles, sigmoid > 0.5, per-slice components <= 3 pixels removed; AC | AVC = aortic seeds. Details in `MODEL_CARD.md`.
Without the model (`aortic_model: proximity`, the default for the synthetic data) the aortic seeds are calcium within 2 voxels
of the aorta mask.

**Calcium** (`calcium.py`, on the 1 mm iso grid): calcium = HU >= 130, minus dilated ribs / sternum / costal cartilage;
CAC seeds = CAC model mask; aortic seeds = SwinUNETR AC | AVC (or proximity seeds, above). Seeds grow inside the calcium
mask (26-connected, leashed to <= 3 mm), components < 3 voxels are dropped, and growth is disabled when the aortic
lumen median is >= 150 HU (contrast suspected). CAC = grown CAC inside dilate(heart, 11) and outside the aorta.

**Territories** (`territories.py`): aorta skeleton -> longest path -> smoothing spline. The valve is the centerline
point nearest the heart centroid. Each aortic calcium voxel takes the arc length of its nearest centerline point:
AVC <= 20 mm (aortic valve / root; the 30 mm root above is only a model input channel); TAC-A up to the arc length of the left-subclavian takeoff (nearest centerline point to the
TotalSegmentator left subclavian artery; fallback = arch apex, `territory_method = apex_fallback`); TAC-D beyond.

**Scores** (`scoring.py`): lesions = 2D 8-connected components per axial slice, components <= 3 px dropped.
Classic Agatston = sum of lesion pixel count × voxel volume / 3 mm × w(peak HU), w = 1 / 2 / 3 / 4 for 130 / 200 / 300 / 400 HU
("/ 3" = 3 mm slice equivalent on a 1 mm grid); also voxel-weighted Agatston, mass and volume.

**Survival** (`survival.py`, `km.py`):

| item | rule |
|---|---|
| endpoints | MACE (MI / stroke / HF), Death (all-cause), Composite (MACE or death), within 60 months; times rounded up to months |
| MACE censoring | MACE = 0 and death = 1 -> MACE censored 6 months before death |
| population | age < 80 (configurable), complete case on age, sex, calcium and outcome |
| terms (per step) | age < 60 / 60-70 / >= 70; female; CAC 0 / 1-99 / 100-299 / >= 300; AVC 100 / 300; TAC 500 / 2,500; TAC-A 150 / 700; TAC-D 250 / 1,500 (Agatston; 0 = < 1) |
| models (Table 5) | 1 Age+Sex, 2 AI-CAC, 3 AI-AVC, 4 AI-TAC, 5 +CAC, 6 +AVC, 7 +TAC, 8 +CAC+AVC, 9 +CAC+TAC, 10 +TAC+AVC, 11 +CAC+TAC+AVC |
| follow-up | models 4, 7, 9, 10, 11 with TAC replaced by TAC-A, TAC-D, TAC-A+TAC-D (MACE) |
| Table 6 | Age+Sex, PREVENT, PREVENT + calcium combinations (only when `prevent_10y` is present) |
| fit | ridge lambda = 1.0 for every model: lifelines `CoxPHFitter(penalizer=1.0, l1_ratio=0)`; logistic L2 on standardised X, C = 1 / (lambda n), on the 60-month event |
| validation | train on internal; evaluate on internal (apparent) and external (frozen model) |
| uncertainty | C-index / AUROC 95% CI = 1,000 bootstraps; stars = paired bootstrap (2,000) vs Age+Sex; OR CI = 500 training bootstraps; HR CI = penalised Wald |
| KM | pooled internal + external, 3-month steps, pairwise log-rank vs the next-lower category |

## Cohort CSV format

| column | meaning |
|---|---|
| `id` | study ID (no PHI) |
| `cohort` | `internal` or `external` |
| `age`, `female` | years; 1 = female |
| `cac_agatston`, `avc_agatston`, `tac_agatston`, `taca_agatston`, `tacd_agatston` | classic Agatston scores |
| `prevent_10y` | optional: 10-year PREVENT total CVD risk in percent |
| `mace_event`, `mace_time_mo` | 1 = MACE; months to MACE or censoring |
| `death_event`, `death_time_mo` | 1 = died; months to death or censoring |

## Repository layout

```
calcification_phenotype/   segment.py  aortic_model.py  calcium.py  territories.py  scoring.py  pipeline.py  survival.py  km.py  cli.py  config.py
configs/default.yaml       every threshold, cut-off and bootstrap count
configs/paper.yaml         settings of the paper (SwinUNETR aortic model)
model_weights/             SwinUNETR AC / AVC weights in < 50 MB parts + SHA256SUMS
training/                  train_swinunetr_acavc.py (training recipe of the released weights)
MODEL_CARD.md              model architecture, inputs, training data and hyper-parameters
scripts/make_fake_data.py  synthetic CT phantom + synthetic cohort (fixed seed)
data/fake/                 the generated synthetic data (no patient information)
tests/                     pytest suite (phantom labels, scoring, survival design, end-to-end tables, KM, SwinUNETR weights /
                           inference / training smoke run)
```

## Synthetic data

`data/fake/` is entirely synthetic. The phantom is a 96 x 96 x 96, 1 mm volume with a heart ellipsoid, an aorta with
an arch and a left-subclavian branch, a rib touching the descending aorta (must not be called calcium), a
coronary-region ring and five 500 HU blobs (2 coronary, 1 aortic root, 1 proximal arch, 1 descending aorta).
`phantom_expected.json` lists the label each blob must receive. The cohort has 800 internal and 400 external rows
(`SUBJ0001`...) with hazards that rise with age and calcium.

## Licence and citation

Licence: MIT (see `LICENSE`). Citation: see `CITATION.cff` (placeholder).
