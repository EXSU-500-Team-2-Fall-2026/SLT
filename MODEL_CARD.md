# Model Card

**Status:** final for the course project. This card describes the CNN, which had the highest AUROC and AUPRC of the three implemented models on both the tuning subset and the held-out test set. That does not make it the better model for every purpose: at the frozen thresholds the classical model had higher sensitivity and the CNN higher specificity (see below). The model, its recalibration mapping, and its threshold were frozen on development data and then evaluated once on the held-out test set, on 2026-11-24. Nothing was changed in response to the held-out results.

## Model details

- **Name:** `cnn` (`src/models/cnn.py`)
- **Type:** a small 4-block convolutional network (`SimpleCNN`), trained
  from scratch on raw images (96x96) with data augmentation. No
  pretrained backbone: pretrained weights could not be downloaded in the
  original training environment.
- **Version:** trained from `data/splits_v2/train.csv` (duplicate-aware
  split) and `data/raw/HAM10000_images/`, with the checkpoint selected on
  `data/splits_v2/tune.csv`. Results and run settings are in
  `reports/v2/cnn/`, committed in `475a71b` and merged into `main` on
  2026-11-12. An earlier preliminary version trained on the original
  split is in `reports/cnn/` (commit `a8635b8`).
- **File:** `models/cnn.pt`, SHA-256
  `345206b4ca1a78301191a86a9411637900b2e1d2ce320cb6e0a3ed3c094e212a`,
  the file scored in the held-out evaluation
  (`reports/v2/final/run_record.json`).
- **Output:** the probability that an image belongs to the
  malignant/premalignant group. The raw output overestimates this
  probability, so a logistic recalibration mapping is applied to it
  (intercept −1.408, slope 0.976 on the logit scale, fitted on the
  calibration subset; `models/cnn_calibrator.json`).
- **Threshold:** a lesion is flagged when the raw output is at or above
  0.532, which corresponds to a recalibrated probability of 0.217
  (`models/cnn_threshold.json`). This is the highest threshold at which
  sensitivity on the tuning subset was at least 0.90, fixed before any
  held-out result existed.
- **Explanation:** Grad-CAM heat maps on the last convolutional block
  (`src/explain/gradcam.py`; examples in `reports/v2/gradcam/`). A map
  shows where the features that raised the score were active. It
  describes the model, not the lesion, and is not evidence that a
  prediction is correct.

## Model comparison on the held-out test set

1,511 images of 1,222 lesions, 307 malignant/premalignant. Sensitivity and specificity are at each model's frozen threshold; Brier score and ECE are after recalibration. Intervals are 95% percentile intervals from 2,000 paired lesion-group bootstrap resamples and condition on the frozen models.

| Metric | 1. Metadata baseline | 2. Classical ML | 3. CNN |
|---|---|---|---|
| AUROC | 0.726 [0.683, 0.763] | 0.819 [0.795, 0.846] | **0.860** [0.835, 0.884] |
| AUPRC | 0.435 | 0.488 | **0.567** |
| Sensitivity | 0.739 | **0.922** | 0.860 |
| Specificity | 0.674 | 0.536 | **0.696** |
| Brier score, recalibrated (lower is better) | 0.144 | 0.128 | **0.117** |
| ECE, recalibrated (lower is better) | 0.056 | **0.014** | 0.023 |

Paired differences, CNN minus classical ML: AUROC 0.041 [0.018, 0.063], sensitivity −0.062 [−0.109, −0.016], specificity 0.160 [0.128, 0.190], recalibrated Brier score −0.011 [−0.018, −0.004]. The CNN discriminated better and flagged fewer benign lesions; the classical model caught more of the positive group at its threshold. An interval that excludes zero indicates a difference on these cases, not a clinically meaningful one.

The models change both inputs and modelling approach, so the comparison does not isolate the effect of learned representations or complexity. The thresholds are not clinically validated. The card's coverage of the CNN reflects its discrimination, not a demonstrated clinical advantage. Development results for all three models on the tuning subset are in `README.md`.

## Intended use

Research/educational prototype for a retrospective comparison of discrimination and probability calibration in HAM10000. The endpoint groups malignant/premalignant diagnoses versus benign diagnoses; “higher-concern” and “lower-concern” are shorthand for those labels, not measured referral needs. The grouping does not imply identical severity or management within either group.

The motivation is lesion assessment and potential triage support. This experiment does not establish referral benefit, clinical outcomes, general population screening performance, or suitability for ordinary smartphone photographs.

**This is not a medical device and must not be used for clinical care.**

## Training data

HAM10000 training subset of the duplicate-aware split: 8,519 images of
6,350 lesions (`data/splits_v2/train.csv`; images grouped by lesion and by
the 18 known near-duplicate pairs), sourced from the Harvard Dataverse
record [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T).
Labels are binarized from the 7-class `dx` diagnosis (malignant/
pre-malignant: melanoma, basal cell carcinoma, actinic keratosis / intraepithelial carcinoma;
benign: nevus, benign keratosis, dermatofibroma, vascular lesion; see
`src/data/labels.py`). The CNN trains on raw pixels directly (resized to
96x96, augmented); no hand-crafted features or segmentation are involved
for this model specifically (see `reports/classical_ml/` and its own
feature pipeline).

## Evaluation data

HAM10000 tuning subset: 752 images of 560 lesions
(`data/splits_v2/tune.csv`), disjoint from training at the level of connected lesion/near-duplicate groups. The split uses grouped random sampling with seed 42, allocating 85% / 7.5% / 7.5% of groups to training, tuning, and calibration, without explicit diagnosis stratification. The tuning subset supports development evaluation and CNN checkpoint selection. A separate calibration subset (744 images of 560 lesions, `data/splits_v2/calibration.csv`) is used only to fit the recalibration mapping. The
official ISIC 2018 Task 3 test set (1,511 available images of the 1,512
listed; `ISIC_0035068` was withdrawn; 1,222 lesions) was held out. It played no part in fitting, checkpoint selection, calibrator fitting, or threshold selection, and the scripts for those steps refuse it. It was scored once by `src/eval/score_heldout.py`, which first checked that the model file was present and recorded its SHA-256 fingerprint, and that the calibrator and threshold were the committed ones and that every image's diagnosis agreed between the manifest and the ground-truth table. The scoring path was rehearsed beforehand on the tuning subset. The manifest audit found no shared image or lesion identifiers and no byte-identical files between development and test; near-duplicate images and patient overlap were not checked.

## Metrics on the held-out test set

Scored once, at commit `56cf538`. 95% percentile intervals from 2,000 paired lesion-group bootstrap resamples (seed 42). They describe the sampling of test cases for this fixed model, not what would change if it were retrained.

| Metric | Value |
|---|---|
| AUROC | 0.860 [0.835, 0.884] |
| AUPRC | 0.567 [0.497, 0.638] |
| Sensitivity at the frozen threshold | 0.860 [0.814, 0.904] |
| Specificity at the frozen threshold | 0.696 [0.665, 0.725] |
| Images flagged | 42% |
| Brier score, original → recalibrated | 0.176 [0.164, 0.188] → 0.117 [0.105, 0.128] |
| Change in Brier score (prespecified primary comparison) | −0.059 [−0.072, −0.045] |
| Expected calibration error, original → recalibrated | 0.209 [0.187, 0.232] → 0.023 [0.019, 0.048] |
| Calibration slope / intercept, original → recalibrated | 1.19 / −1.60 → 1.22 / 0.12 |

Recalibration lowered the Brier score, moved the calibration intercept close to zero, and left the slope essentially unchanged. It does not change the ranking of cases, so AUROC, AUPRC, and the flags are the same before and after.

**By diagnosis** (flag rate with Wilson interval; sensitivity for the positive diagnoses, false-positive rate for the benign ones):

| Diagnosis | Images | Flagged |
|---|---|---|
| Melanoma | 171 | 0.819 [0.754, 0.869] |
| Basal cell carcinoma | 93 | 0.871 [0.788, 0.925] |
| Actinic keratosis / intraepithelial carcinoma | 43 | 1.000 [0.918, 1.000] |
| Benign keratosis | 217 | 0.710 [0.646, 0.766] |
| Vascular lesion | 35 | 0.714 [0.549, 0.837] |
| Dermatofibroma | 44 | 0.500 [0.358, 0.642] |
| Melanocytic nevus | 908 | 0.182 [0.158, 0.208] |

**By image source** (descriptive; the pooling of the four development sources was done after the results were seen):

| Source | Images | AUROC | Sensitivity | Specificity | Brier original → recalibrated |
|---|---|---|---|---|---|
| `external`, a source with no development images | 316 | 0.717 | 0.779 | 0.512 | 0.280 → 0.160 |
| The four sources that contribute development images | 1,195 | 0.893 | 0.883 | 0.744 | 0.148 → 0.105 |

All outputs are in `reports/v2/final/`: `summary.md`, `metrics.json`, `predictions_test.csv`, `run_record.json`, the two breakdown tables, and the reliability diagrams.

## Metrics on the tuning subset (development, threshold 0.5)

These values were obtained on the duplicate-aware split, before recalibration. The checkpoint was selected on the same tuning subset, so they are optimistic to an unmeasured degree. They are not held-out results.

The listed 95% percentile CIs use 1,000 image-level bootstrap resamples. They do not account for within-lesion dependence, repeated training, or model selection on the tuning subset. Lesion-group intervals and paired comparisons were computed for the held-out results above. On this subset CIs are computed for AUROC, AUPRC (average precision), sensitivity, specificity, and Brier score, not for ECE or calibration slope/intercept.

| Metric | Value |
|---|---|
| AUROC | 0.872 [0.848, 0.897] |
| AUPRC | 0.537 [0.458, 0.628] |
| Sensitivity | 0.926 [0.882, 0.969] |
| Specificity | 0.680 [0.645, 0.718] |
| Brier score | 0.172 [0.157, 0.186] (before recalibration) |
| Expected calibration error | 0.216 |
| Calibration slope / intercept | 1.19 / −1.78 |

At the frozen threshold (raw output 0.532), tuning-subset sensitivity was 0.904 and specificity 0.706.

For comparison, the three implemented models on the same subset, threshold and bootstrap:

| Model | AUROC | AUPRC | Sensitivity | Specificity | Brier score | ECE |
|---|---|---|---|---|---|---|
| 1. Metadata baseline (age/sex/site, logistic regression) | 0.803 [0.765, 0.841] | 0.455 [0.377, 0.542] | 0.787 [0.716, 0.854] | 0.698 [0.664, 0.734] | 0.190 [0.176, 0.204] | 0.244 |
| 2. Classical ML (hand-crafted features, gradient boosting) | 0.845 [0.814, 0.874] | 0.510 [0.428, 0.606] | 0.757 [0.683, 0.824] | 0.752 [0.716, 0.783] | 0.160 [0.146, 0.175] | 0.175 |
| 3. CNN (this model) | 0.872 [0.848, 0.897] | 0.537 [0.458, 0.628] | 0.926 [0.882, 0.969] | 0.680 [0.645, 0.718] | 0.172 [0.157, 0.186] | 0.216 |

The CNN had the highest observed AUROC, AUPRC and sensitivity; gradient boosting had the highest specificity and the lowest Brier score and ECE. These are descriptive differences: overlapping separate intervals do not establish superiority or equivalence. Calibration intercepts were negative for all three models (−1.56, −1.34, −1.78; slopes 1.02, 0.91, 1.19), meaning predicted probabilities above observed frequencies. Class weighting is a plausible contributor, but its effect was not isolated.

Full metrics and run settings are in `reports/v2/cnn/metrics.json`; the other models' are in `reports/v2/metadata_baseline/` and `reports/v2/classical_ml/`. Preliminary results on the original split (validation AUROC 0.850 [0.830, 0.869]) remain in `reports/cnn/metrics.json`; the two sets use different evaluation images and are not directly comparable.

## Known limitations

- **Near-duplicate images.** The [data-branch split audit](https://github.com/EXSU-500-Team-2-Fall-2026/SLT/blob/efadcbabcc96c43b1a30512c3c00e0504bfbaabf/reports/dataset/split_audit.md) identified 5 of 18 known near-duplicate image pairs crossing the training/validation boundary of the original split despite having different lesion IDs. The duplicate-aware split keeps each of the 18 pairs within one subset, and this model was retrained on it. Only the published pairs are handled; other visual duplicates may exist, and zero shared image or lesion IDs does not establish independence of image content. Near-duplicate images between the development and test sets were not searched for.

- **Performance drops on images from an unseen source.** On the 316 held-out images from the `external` source, which contributes no development images, AUROC was 0.717 and sensitivity 0.779, against 0.893 and 0.883 on the other 1,195 images. This is one source in one test set, examined descriptively; it indicates that the model should not be expected to transfer to other clinics, cameras, or image types without re-evaluation.
- **The sensitivity target did not fully transfer.** The threshold was set for at least 0.90 sensitivity on the tuning subset (0.904 there). On the held-out set sensitivity was 0.860 [0.814, 0.904], and the model missed 31 of 171 melanomas at this threshold. A lesion that is not flagged is not thereby benign.
- **Many benign lesions are flagged.** The model flagged 71% of benign keratoses and of vascular lesions and half of dermatofibromas. Its overall specificity rests largely on melanocytic nevi, which are 75% of the benign test images.
- **Raw outputs are not probabilities to read directly.** Before recalibration the model overestimates the probability of the positive group (held-out calibration intercept −1.60). Class weighting is a plausible contributor, but its effect has not been isolated by an ablation. The recalibration mapping corrected this on the held-out set as a whole; on a population with a different case mix it would need to be refitted and re-evaluated.
- **One training run.** The intervals do not include variability from retraining with other seeds, and the checkpoint was selected on the tuning subset.
- **No pretrained backbone.** The CNN was trained from scratch because pretrained weights could not be downloaded in the original environment. Transfer learning is a possible future comparison; a performance improvement has not been established here.


- **No patient identifier in the source data.** HAM10000's metadata gives
  `lesion_id` but no separate patient ID, so the grouped split cannot
  rule out the same patient contributing lesions to more than one subset.
- **Dataset provenance and population.** HAM10000 draws from a limited
  set of academic dermatology clinics in Austria and Australia. Skin tone
  distribution, imaging equipment, and patient demographics are not
  representative of the general population; performance on populations
  or imaging conditions outside this distribution is unknown and not
  validated here.
- **Threshold is not clinically derived.** The 0.90 sensitivity target is the
  team's choice for a triage-motivated comparison. It has not been set or
  validated against any clinical referral pathway, and no costs of missed or
  unnecessary referrals were measured.
- **Combined endpoint.** The positive group mixes melanoma, basal cell
  carcinoma, and actinic keratosis / intraepithelial carcinoma. The model
  does not distinguish them, and the grouping does not imply identical
  severity or management.
- **No skin-tone, prospective, or reader evaluation.** The dataset does not
  record skin tone, so performance by skin tone could not be measured. The
  model has not been evaluated prospectively, by clinicians, or against the
  reader-study data distributed with the test set.

## Populations this model should not be used on

Any real patient, in any clinical or non-clinical setting. As a research
prototype it has not been validated on populations outside HAM10000's
source clinics, on skin tones underrepresented in that dataset, on
pediatric patients, or on images taken with equipment/protocols
different from HAM10000's.
