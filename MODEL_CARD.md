# Model card: SwinUNETR aortic / aortic-valve calcium seed model (`swinunetr_acavc_v1`)

## Summary

| item | value |
|---|---|
| task | voxel-wise seeds for aortic calcium (AC, thoracic aorta) and aortic valve calcium (AVC) on non-contrast chest CT |
| network | MONAI `SwinUNETR(spatial_dims=3, in_channels=5, out_channels=2, feature_size=48)`, 62.2 M parameters |
| initialisation | random (trained from scratch; no pretrained weights) |
| weights | `model_weights/swinunetr_acavc_v1.pth` (PyTorch `state_dict`, fp32, 256 MB), shipped as six < 50 MB parts |
| SHA-256 | `7f22061a4d80010e3583ce5f63033cabc63fb22702aa78ddde038ec7ec2b735f` (full file; parts listed in `model_weights/SHA256SUMS`) |
| checkpoint | epoch 120 of 150, selected on the validation split (see Final model) |
| code | inference `calcification_phenotype/aortic_model.py`; training `training/train_swinunetr_acavc.py` |
| CAC | not part of this model; the paper's CAC seeds come from the published, pretrained DeepCAC model (not redistributed) |

Get the weights (done automatically on first use; the SHA-256 is checked):

```bash
python -m calcification_phenotype.cli weights        # -> model_weights/swinunetr_acavc_v1.pth  sha256 7f22061a...  OK
```

## Input and output

| | |
|---|---|
| CT | 1 mm isotropic, Hounsfield units |
| ROI | `dilate(heart ∪ aorta, 11 voxels)` from TotalSegmentator (`total` task: heart 51, aorta 52), cropped to its bounding box; CT set to −1024 HU outside the ROI |
| channel 1 | CT clipped to −1024…3071 HU, linearly scaled to [−1, 1] |
| channel 2 | CT calcium window 130…1500 HU, scaled to [0, 1] |
| channel 3 | heart mask |
| channel 4 | aortic root: aorta within 30 mm arc length of the valve along the aortic centerline (valve = centerline point nearest the heart centroid) |
| channel 5 | thoracic aortic body: the rest of the aorta, ending at the inferior edge of T12 |
| tiling | 64 × 64 × 64 voxel tiles, stride 64; the last tile on each axis is shifted inward; overlaps merged by voxel-wise maximum |
| output | 2 sigmoid channels (AC, AVC), threshold 0.5; per axial slice, 8-connected components of ≤ 3 pixels are removed |

The 30 mm root is a model **input** channel only. The reported AVC territory is defined afterwards on the final calcium
map: aortic calcium within **20 mm** arc length of the valve (`territories.avc_mm`). The model's AC and AVC outputs
together serve as aortic calcium seeds for the shared post-processing in `calcium.py` (≥ 130 HU, bone excluded,
26-connected growth leashed to 3 mm, components < 3 voxels removed). The territories (AVC / TAC-A / TAC-D) are then
assigned by arc length.

## Training data

* 79 non-contrast chest CT series from 78 patients, resampled to 1 mm isotropic voxels. The AC and AVC voxels were
  annotated manually (label map: 1 = AC, 2 = AVC).
* The training data cannot be shared (patient data). The manifest format is documented in the training script.
* Cross-validation: 5 folds split by patient (no patient in more than one fold), fold sizes 16 / 17 / 16 / 15 / 15 series.

## Training recipe (defaults of `training/train_swinunetr_acavc.py`)

| hyper-parameter | value |
|---|---|
| patch size | 64 × 64 × 64 voxels (1 mm) |
| patch sampling | 6 patches per case per step; 70 % centred on a random labelled (AC or AVC) voxel, 30 % uniformly random (validation 90 % / 10 %) |
| batch size | 1 case = 6 patches per optimiser step |
| augmentation | random flip along each of the three axes, p = 0.5 each; no intensity, rotation or scaling augmentation |
| loss | soft Tversky computed per channel over the whole batch (α = 0.3 for false positives, β = 0.7 for false negatives), channels weighted AC 1 : AVC 3 |
| optimiser | AdamW, weight decay 1 × 10⁻⁵ |
| learning rate | 2 × 10⁻⁴; linear warm-up over 5 epochs (from 0.1×), then cosine annealing to 1 × 10⁻⁷ |
| epochs | 150 (one epoch = one pass over the training cases) |
| validation | every 5 epochs; checkpoint = highest mean (AC, AVC) patch Dice on the validation split |
| precision | fp32 training (pre-processed input volumes cached as fp16); gradient checkpointing on |
| seed | 42 (+ fold index) |
| software | PyTorch 2.x, MONAI 1.5.2 |

## Models trained

| stage | configurations | networks trained |
|---|---|---|
| model selection: 5-fold cross-validation of the candidate configurations in Supplementary Table S7 (1 rule-based method, not trained, plus 11 trained networks: DeepCAC U-Net variants, candidate injection, pooled detectors, and SwinUNETR, U-Net, DynUNet, SegResNetDS, UNETR and MedNeXt backbones on the same input) | 11 trained | 11 × 5 = 55 |
| final model: the selected SwinUNETR recipe retrained on all 79 series | 1 | 1 |
| exploratory runs outside the formal comparison: nnU-Net v2 `3d_fullres` baselines (two input set-ups, 5 + 3 folds), earlier U-Net pilots (12), single-target DeepCAC variants (AC 3 + AVC 5 folds), a pilot DeepCAC fine-tuning run (5 folds), a 1 : 1 loss-weight control (1 fold) | — | 34 |
| **total** | | **90** |

Only the final model's weights are distributed here. Training logs of all 90 runs, and the checkpoints that were
retained, are available from the authors on request after de-anonymization. The retained checkpoints are the final
model and the pilot DeepCAC fine-tuning run; the other cross-validation checkpoints were not kept.

Selection: on the 5-fold cross-validation results (Supplementary Table S8), prioritising recall and volume-tier
agreement (quadratic-weighted κ) for **both** AC and AVC.

**Final model.** The 79 series were randomly split (seed 42) into 72 for training and 7 for checkpoint selection only.
The model was trained for 150 epochs, and the epoch-120 checkpoint was kept. Cross-validated segmentation performance
is reported in the manuscript. The final model was trained on all of the data, so it has no held-out performance of its own.

## Notes

* Array layout: the network sees each 1 mm CT in its voxel order as stored on disk, transposed to (z, y, x). This is
  how it was trained (training CTs: 72 LAS, 7 LPS) and how it was applied in the paper. The code does the same
  (`aortic_model.model_ornt`), so the output can depend slightly on the stored orientation of the input file.
* Intended use: research on non-contrast, non-gated chest CT. The model is not a medical device.
* Licence: MIT, like the rest of the repository.
