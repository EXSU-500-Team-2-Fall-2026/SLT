# Skin Lesion Triage: Comparing Models and Their Calibration

**EXSU 500: Fundamentals of AI in Medicine, McGill University, Fall 2026**

**Live demo:** https://slt-skin-lesion-triage.onrender.com  
Research prototype, not a medical device. Hosted on Render's free plan: after 15 minutes without visitors it sleeps, and the first visit can take about a minute to load.

## Problem

**Research question:** How effectively can patient metadata, handcrafted dermoscopic image features, and learned image representations distinguish malignant/premalignant from benign lesions in HAM10000, and how well calibrated are their probability estimates?

We classify dermoscopic images using an operational binary grouping: **malignant/premalignant** includes melanoma (`mel`), basal cell carcinoma (`bcc`), and actinic keratosis / intraepithelial carcinoma (`akiec`); **benign** includes melanocytic nevus (`nv`), benign keratosis (`bkl`), dermatofibroma (`df`), and vascular lesion (`vasc`). “Higher-concern” and “lower-concern” refer only to these defined groups. They are not measured clinician concern ratings or referral requirements, and do not imply identical severity or management within either group.

This retrospective benchmark is motivated by lesion assessment and potential triage support. It evaluates classification and probability estimation in an existing dermoscopic dataset; it does not measure referral decisions, clinical benefit, general population screening, or suitability for ordinary smartphone photographs.

We compare three implemented models:

1. Logistic regression using age, sex, and anatomical location, with imputation, encoding, and balanced class weights.
2. Histogram gradient boosting using handcrafted image features, with balanced class weights.
3. A four-block convolutional neural network (CNN) with global average pooling, trained from scratch on 96 × 96 images with augmentation and a class-weighted loss. No pretrained backbone is used.

These comparisons change both information source and modelling approach; they do not isolate the causal contribution of image information, representation learning, or model complexity.

- **RQ1 — Discrimination:** how well does each model distinguish the two diagnostic groups? Measures are AUROC, AUPRC (implemented as average precision), and sensitivity/specificity at a stated threshold. The development tables use 0.5, a reporting convention. The final evaluation uses one threshold per model, frozen on the tuning subset before any held-out result existed: the highest threshold at which tuning-subset sensitivity is at least 0.90 (`src/eval/freeze_thresholds.py`). Neither is a clinically validated referral threshold.
- **RQ2 — Calibration:** how closely do predicted probabilities correspond to observed positive-group frequencies? Outputs are reliability diagrams, Brier score, ECE using 10 equal-width probability bins, and calibration slope/intercept. Brier score measures overall probability prediction error, not calibration alone; ECE is supplementary and depends on binning.
- **RQ2 extension — Recalibration:** does post-hoc recalibration improve probability reliability on cases independent of those used to fit the calibrator? Logistic recalibration is used for each model (`src/eval/recalibration.py`: an unpenalised logistic fit on logit-transformed probabilities, clipped at 1e-6). One mapping per model was fitted on the calibration subset of the duplicate-aware split (`src/eval/fit_calibrators.py`; coefficients in `reports/v2/<model>/calibrator.json`). Original and recalibrated probabilities were then compared once, on the held-out test set, following the [agreed protocol](reports/experimental-design.md#future-recalibration-protocol). See [Results](#results).

The comparison is exploratory: greater model complexity is not assumed to improve either discrimination or calibration.

**Task type:** retrospective supervised binary classification with calibration analysis.

## Dataset

**HAM10000** (Human Against Machine with 10,000 training images): 10,015 dermoscopic images of 7,470 unique pigmented skin lesions, with diagnosis, age, sex and body site.

- **Source:** Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)
- **Licence:** CC BY-NC 4.0 (non-commercial use)
- **Citation:** Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data* 5, 180161 (2018).

**Splits:** two versions of the HAM10000 development split are committed. Both use `GroupShuffleSplit` with seed 42 and no explicit stratification by diagnosis, and both were fixed without reference to model performance.

*Current, duplicate-aware split* (`data/splits_v2/`, `src/data/make_splits_v2.py`). Images are grouped by connected components of shared `lesion_id` and the 18 known near-duplicate image pairs, which links the 7,470 lesions into 7,452 groups. Whole groups are allocated 85% / 7.5% / 7.5%. None of the 18 pairs crosses subsets. The data lead inspected all 18 pairs visually before the split was frozen (pull request #5).

- **Train:** 8,519 images / 6,350 lesions (19.78% malignant/premalignant). Model fitting.
- **Tune:** 752 images / 560 lesions (18.09%). CNN checkpoint selection and development reporting.
- **Calibration:** 744 images / 560 lesions (17.88%). Fitting the recalibration mappings only; not used for model fitting or selection.

*Original split* (`data/splits/`, `src/data/make_splits.py`). Grouped by `lesion_id` only, with 15% of lesion groups assigned to validation: 8,488 images / 6,349 lesions for training and 1,527 images / 1,121 lesions for validation. Five of the 18 near-duplicate pairs cross its train/validation boundary. It is retained unchanged as the basis of the preliminary results below.

- **Held-out test:** the official ISIC 2018 Task 3 test set, downloaded from the same Dataverse record. Its ground truth lists 1,512 images of 1,223 lesions; 1,511 images (1,222 lesions) are available, because `ISIC_0035068` was withdrawn from this distribution. The manifest audit found zero shared `image_id`/`lesion_id` with the development images. The audit also found no byte-identical image files across development and test. Neither check establishes absence of near-duplicate images or patient overlap. The set played no part in model fitting, checkpoint selection, calibrator fitting, or threshold selection; the scripts for those steps refuse it. It was scored once, on 2026-11-24, after the models, calibrators, and thresholds had been frozen and committed. Nothing was changed in response to the results.
- **Reference data, not used:** reader and CNN data from Tschandl et al., *Nature Medicine* 26, 1229–1234 (2020), are included in the same download. They were not used for training and no comparison with them has been made.

Patient-level independence cannot be established from lesion identifiers alone. Before scoring, `src/eval/score_heldout.py` checked that every model file was present and that the calibrators and thresholds to be applied were identical to the committed records; that each image's diagnosis in the ground-truth table agreed with the manifest and mapped to the same binary label; and that all three models were scored on one common cohort, the 1,511 available images. Missing age, sex, or body site (age is missing for 281 test images) was handled by the metadata model's fitted imputation; nothing was fitted on test data. The same scoring path was first rehearsed on the tuning subset, where it had to reproduce the predictions saved at training time (`reports/v2/final_rehearsal/`). Near-duplicate images between development and test were not searched for. The image-source labels show that 316 test images come from a source, labelled `external`, that contributes no development images; this was seen in the by-source breakdown after scoring (see [Results](#results)).

The data are **not** committed to this repository (see `.gitignore`).

## Known duplicate limitation and its correction

The [data-branch split audit](https://github.com/EXSU-500-Team-2-Fall-2026/SLT/blob/efadcbabcc96c43b1a30512c3c00e0504bfbaabf/reports/dataset/split_audit.md) identified 5 of 18 known near-duplicate image pairs crossing the training/validation boundary of the original split despite having different lesion IDs. Zero shared image IDs or lesion IDs therefore does not establish independence of image content. These pairs provide a potential information-leakage route; the magnitude and direction of their effect on individual metrics have not been measured. Results on the original split are preliminary and potentially optimistic.

**Correction.** The team first decided (2026-11-06) to disclose this limitation and defer the correction. It was then carried out: the duplicate-aware split was added on 2026-11-11 and all three models were retrained on it on 2026-11-12. The grouping rule, seed, and allocation are those stated in the plan; the split was not chosen by model performance. The original manifests, feature tables, and results are preserved and identified as the original split. Hand-crafted features are computed per image and do not depend on the split, so the cached feature tables were reused by `image_id`.

**What the correction does not establish.** The 18 pairs are the published near-duplicates; other visual duplicates may exist. Patient-level independence still cannot be verified. The effect of the five crossing pairs on the original results has not been measured, and results on the two splits are computed on different evaluation images, so their difference is not an estimate of that effect.

The 18 pairs are all HAM10000 development images and do not link development and test.

See [experimental design](reports/experimental-design.md) for the protocol. Audit code and generated tables have been merged into `main`; the pinned audit link above preserves the original evidence.

## Setup

The code was developed and tested with **Python 3.13**. The pinned package versions in `requirements.txt` do not install on Python 3.9, the version bundled with macOS, so install a current Python first if needed.

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # the tests need no data
```

## Getting the data

**1. Download** the files of the Dataverse record (about 3.1 GB), in either way:

```bash
python -m src.data.download --out data/raw
```

or open [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) in a browser, download all files, and note the folder they land in (for example `~/Downloads/dataverse_files`).

**2. Arrange** them into the layout the code expects:

```bash
python -m src.data.prepare_raw                                        # after the download script
python -m src.data.prepare_raw --source ~/Downloads/dataverse_files   # after a browser download
```

This step is needed because the record does not unpack into that layout by itself: the training images come as two archives (`HAM10000_images_part_1.zip` with 5,000 images and `HAM10000_images_part_2.zip` with 5,015) that have no inner folder, two archives contain macOS `__MACOSX` leftovers, and the metadata tables are named differently depending on how they were downloaded. `prepare_raw` works whether the archives are still zipped or already extracted. It never changes the download folder, links already-extracted files instead of copying them (use `--copy` to copy; if you link, keep the download folder where it is), and checks the file counts at the end.

The result is `data/raw/HAM10000_images/` (10,015 `.jpg`), `data/raw/HAM10000_segmentations_lesion_tschandl/` (10,015 masks), `data/raw/ISIC2018_Task3_Test_Images/` (1,511 `.jpg`; the test ground-truth file lists one additional `image_id`, `ISIC_0035068`, that was withdrawn from this Dataverse distribution), `data/raw/HAM10000_metadata.tab` and `data/raw/ISIC2018_Task3_Test_GroundTruth.tab`. `data/splits/*.csv` are already committed, so this step is only needed to retrain a model or rebuild the splits/features from scratch.

## Checking the splits and describing the data

```bash
python -m src.data.validate_splits --hash-images   # audit -> reports/dataset/split_audit.md
python -m src.data.describe_dataset              # counts and demographics -> reports/dataset/*.csv
```

This audit covers the original split (`data/splits/`). It reports the known five cross-split near-duplicate pairs as WARN. A successful exit means no FAIL checks were found; it does not mean the data are free of leakage. Raw-data checks are reported as SKIP when their inputs are unavailable. The duplicate-aware split has its own checks: `make_splits_v2` refuses to write manifests in which an image, lesion, or connected group appears in more than one subset, and `tests/test_splits_v2.py` verifies that no known pair crosses.

The saved [split audit](reports/dataset/split_audit.md) and dataset tables were generated on the data contributor's environment. See [pre-merge review](reports/dataset/premerge-review.md) for independently rerun checks and their limits. The table generator excludes the documented withdrawn test image; demographics are counted per lesion, not per patient.

## Reproducing the results

With the environment from [Setup](#setup) active and the data in `data/raw`.

**Current results (duplicate-aware split, written to `reports/v2/`):**

```bash
python -m src.data.make_splits_v2 --from-splits data/splits --out data/splits_v2   # only to rebuild the committed manifests

python -m src.models.metadata_baseline --splits-dir data/splits_v2 --eval-split tune --predict-splits tune calibration --reports-dir reports/v2/metadata_baseline
python -m src.models.classical_ml      --splits-dir data/splits_v2 --eval-split tune --predict-splits tune calibration --reports-dir reports/v2/classical_ml
python -m src.models.cnn               --splits-dir data/splits_v2 --eval-split tune --predict-splits tune calibration --reports-dir reports/v2/cnn

python -m src.eval.fit_calibrators --reports-dir reports/v2 --models-dir models
python -m src.eval.freeze_thresholds --reports-dir reports/v2 --models-dir models   # one threshold per model, from the tuning subset
python -m src.explain.gradcam --panel --out reports/v2/gradcam/panel_tune.png        # Grad-CAM examples from the tuning subset
```

Each model script trains on the train subset, selects (CNN checkpoint) and reports on the tune subset, and saves its predictions for the tune and calibration subsets with image, lesion, and group IDs. `fit_calibrators` fits one recalibration mapping per model on the calibration predictions only. `freeze_thresholds` writes each model's threshold (rule in [Problem](#problem)) to `reports/v2/<model>/threshold.json`. These scripts refuse the held-out split. `reports/v2/cnn/metrics.json` records every setting of the CNN run (batch size 64, learning rate 1e-3, at most 20 epochs, patience 5, seed 42, device, library version, training time); the reported run stopped after 16 epochs with the checkpoint of epoch 11, in about 11 minutes on an Apple M4 GPU. The CNN uses a GPU when one is available; its results are close but not guaranteed identical across devices and library versions. On the machine used, a second run reproduced all three models exactly.

**Preliminary results (original split, written to `reports/`):**

```bash
# only needed if you don't already have data/features/{train,val}.csv committed:
python -m src.features.build_feature_table --splits train val

python -m src.models.metadata_baseline   # model 1: metadata-only baseline
python -m src.models.classical_ml        # model 2: hand-crafted image features
python -m src.models.cnn                 # model 3: CNN trained from scratch (needs the images in data/raw)
```

With no options, each script trains on `data/splits/train.csv` and reports on `data/splits/val.csv`. `reports/cnn/metrics.json` records that run's image size (96 × 96) and its 15 epochs (early-stopped, about 95 s each) but not its other settings, which were the script's defaults.

**Held-out evaluation (already run once; written to `reports/v2/final/`):**

```bash
python -m src.eval.score_heldout --rehearsal   # the scoring path on the tuning subset; must reproduce the saved predictions
python -m src.eval.final_report --predictions reports/v2/final_rehearsal/predictions_tune.csv --out reports/v2/final_rehearsal

python -m src.eval.score_heldout               # the one-time run; now refuses, because reports/v2/final/predictions_test.csv exists
python -m src.eval.final_report --predictions reports/v2/final/predictions_test.csv --out reports/v2/final   # analysis only; safe to re-run
```

`score_heldout` is the only code that scores the held-out images. It writes the predictions and `run_record.json` (commit, environment, the SHA-256 of each model file, the calibrators and thresholds applied, exclusions, and missing inputs). `final_report` reads that file and never scores an image.

**Trained models.** The nine final files in `models/` are committed: the three trained models, their recalibration mappings, and their frozen thresholds (about 1.5 MB). They are the files scored in the held-out evaluation; `run_record.json` holds each model's SHA-256. Every training command above, including those for the preliminary results, writes to `models/` by default and so overwrites the corresponding committed file, and the CNN is not guaranteed to come out bit-identical on another machine. To keep the evaluated files, pass `--out` with another path (for example `--out scratch/cnn.pt`); `git status` shows whether a model file has changed.

Run the tests with `python -m pytest tests/ -q`.

## Scoring a single image

```bash
python -m src.predict path/to/image.jpg --age 62 --sex male --localization back
python -m src.predict --image-id ISIC_0029176   # a HAM10000 image: also prints its true diagnosis
```

`src/predict.py` scores one image with whichever trained models are present in `models/`, using the same preprocessing as the training scripts. For each model it prints the raw probability of the malignant/premalignant group and, if `models/<model>_calibrator.json` and `models/<model>_threshold.json` exist, the recalibrated probability and whether the lesion is flagged at the model's frozen threshold. Models whose files are missing are skipped. Age, sex and body site are optional and are used only by the metadata baseline. Images from the held-out test set are refused when looked up by ID, because that set is reserved for the one-time evaluation. This is the function an interface would call; it is a research prototype and not for clinical use.

## Interface

**Live demo:** https://slt-skin-lesion-triage.onrender.com (Render free plan: after 15 minutes without visitors the service sleeps, and the next visit can take about a minute to load).

`src/interface.py` serves a browser page (`interface/`) that compares the three frozen models on one dermoscopic image. Upload a de-identified JPEG or PNG (up to 10 MiB), capture through a dermatoscope with a camera, or choose the included sample (ISIC_0034524). Enter any available age, sex and body site and select **Analyze image**. For each model the page shows the recalibrated probability and whether it reaches the frozen threshold, with a Grad-CAM overlay for the CNN. If all case details are unknown, only the two image models run.

The service loads the models only after their SHA-256 hashes match `reports/v2/final/run_record.json`. Wrong file types, oversized or unreadable images and invalid case details return an error message instead of stopping the service, and temporary uploads are removed after each request. The research-use notice is shown at the top and bottom of the page.

To run it locally, install the requirements and run `python -m src.interface` from the repository root, then open http://127.0.0.1:8000. The public demo runs the same code from `main`, built with `deploy/huggingface/Dockerfile` (CPU-only PyTorch; the port comes from `PORT`). See [`deploy/huggingface/README.md`](deploy/huggingface/README.md).

## Results

### Held-out test set (final evaluation)

Scored once, on 2026-11-24 at commit `56cf538`, with the models, calibrators, and thresholds frozen beforehand. **1,511 images of 1,222 lesions; 307 malignant/premalignant (20.3%).** Intervals are 95% percentile intervals from 2,000 paired lesion-group bootstrap resamples (seed 42). They condition on the frozen models, calibrators, and thresholds, and do not capture what would change if the models were retrained. All outputs are in [`reports/v2/final/`](reports/v2/final/summary.md).

**Discrimination and operating point.** Sensitivity and specificity are at each model's frozen threshold.

| Model | AUROC | AUPRC | Sensitivity | Specificity | Flagged |
|---|---|---|---|---|---|
| 1. Metadata baseline | 0.726 [0.683, 0.763] | 0.435 [0.368, 0.514] | 0.739 [0.678, 0.797] | 0.674 [0.641, 0.706] | 41% |
| 2. Classical ML | 0.819 [0.795, 0.846] | 0.488 [0.426, 0.557] | 0.922 [0.886, 0.954] | 0.536 [0.506, 0.566] | 56% |
| 3. CNN | 0.860 [0.835, 0.884] | 0.567 [0.497, 0.638] | 0.860 [0.814, 0.904] | 0.696 [0.665, 0.725] | 42% |

The CNN had the highest AUROC and AUPRC. Paired differences, CNN minus classical ML: AUROC 0.041 [0.018, 0.063], sensitivity −0.062 [−0.109, −0.016], specificity 0.160 [0.128, 0.190]. At their frozen thresholds the classical model therefore caught more of the positive group and the CNN flagged fewer benign lesions. An interval that excludes zero indicates a difference on these cases; it does not show a clinically meaningful difference, and input information and model family still change together.

The thresholds were set for at least 0.90 sensitivity on the tuning subset, where the three models reached 0.919, 0.904, and 0.904. On the held-out set that level held for the classical model (0.922), was not reached by the metadata baseline (0.739), and was at the upper edge of the CNN's interval (0.860 [0.814, 0.904]). A sensitivity fixed on development data did not transfer reliably.

**Calibration before and after recalibration.** The prespecified primary comparison is the change in Brier score, recalibrated minus original; negative favours recalibration.

| Model | Brier original | Brier recalibrated | Difference (primary) | ECE original | ECE recalibrated | Slope / intercept original | Slope / intercept recalibrated |
|---|---|---|---|---|---|---|---|
| 1. Metadata baseline | 0.176 [0.163, 0.190] | 0.144 [0.128, 0.160] | −0.032 [−0.047, −0.018] | 0.186 | 0.056 | 0.56 / −1.04 | 0.81 / 0.14 |
| 2. Classical ML | 0.178 [0.166, 0.189] | 0.128 [0.115, 0.140] | −0.050 [−0.063, −0.036] | 0.187 | 0.014 | 0.89 / −1.29 | 1.02 / 0.03 |
| 3. CNN | 0.176 [0.164, 0.188] | 0.117 [0.105, 0.128] | −0.059 [−0.072, −0.045] | 0.209 | 0.023 | 1.19 / −1.60 | 1.22 / 0.12 |

Recalibration lowered the Brier score of all three models, and each interval excludes zero. The calibration intercepts moved from clearly negative to near zero, which is the overestimation seen in development being corrected, and ECE fell for every model. Recalibration does not change the ranking of cases, so AUROC, AUPRC, and the flags are the same before and after. 

![Reliability diagrams of the three models on the held-out test set, before and after recalibration](reports/v2/final/reliability_before_after.png)

**Flag rate by diagnosis** (sensitivity for the three positive diagnoses, false-positive rate for the benign ones; Wilson intervals in `reports/v2/final/flag_rate_by_diagnosis.csv`).

| Diagnosis | Images | 1. Metadata baseline | 2. Classical ML | 3. CNN |
|---|---|---|---|---|
| Melanoma (`mel`) | 171 | 0.760 | 0.889 | 0.819 |
| Basal cell carcinoma (`bcc`) | 93 | 0.624 | 0.946 | 0.871 |
| Actinic keratosis / intraepithelial carcinoma (`akiec`) | 43 | 0.907 | 1.000 | 1.000 |
| Benign keratosis (`bkl`) | 217 | 0.535 | 0.797 | 0.710 |
| Dermatofibroma (`df`) | 44 | 0.114 | 0.795 | 0.500 |
| Vascular lesion (`vasc`) | 35 | 0.171 | 0.629 | 0.714 |
| Melanocytic nevus (`nv`) | 908 | 0.293 | 0.362 | 0.182 |

The CNN missed 31 of 171 melanomas (18%) at its threshold. Both image models flagged most benign keratoses, and the specificity figures above rest largely on nevi, which are 75% of the benign test images.

**Performance by image source (descriptive).** `reports/v2/final/performance_by_source.csv` gives results for each of the five source labels. One of them, `external` (316 images, 68 positive), does not occur among the development images, and these images have no recorded body site and mostly no recorded sex or age. The table pools the other four sources, which all contribute development images; the pooling was done after the results were seen, from `predictions_test.csv`, and is not a prespecified analysis.

| Source | Images | AUROC (models 1 / 2 / 3) | Sensitivity | Specificity | Brier original → recalibrated |
|---|---|---|---|---|---|
| `external` (not in development data) | 316 | 0.596 / 0.684 / 0.717 | 0.103 / 0.926 / 0.779 | 0.992 / 0.226 / 0.512 | 0.178 → 0.195 / 0.284 → 0.168 / 0.280 → 0.160 |
| The four sources in development data | 1,195 | 0.832 / 0.855 / 0.893 | 0.921 / 0.921 / 0.883 | 0.591 / 0.616 / 0.744 | 0.175 → 0.130 / 0.150 → 0.118 / 0.148 → 0.105 |

Every model discriminated worse on the `external` images. The metadata baseline, with almost no inputs for them, flagged 3% and found 7 of the 68 positives, and it is the one case in which recalibration raised the Brier score. The overall results above include these images and remain the primary results: the test set was not altered and no model was changed after scoring. This breakdown is a limitation to report, not a correction, and it indicates that the models do not transfer reliably to images from a source they were not trained on.

### Duplicate-aware split, tuning subset (development)

**Development performance on the tuning subset (752 images of 560 lesions)**, before recalibration, threshold 0.5. The CNN checkpoint was selected on this subset, so its values are optimistic to an unmeasured degree. The listed 95% percentile bootstrap CIs use 1,000 image-level resamples. They do not account for dependence between images of the same lesion, repeated training, or development-set model selection. ECE and calibration slope/intercept do not currently have CIs. AUPRC is implemented as average precision.

| Model | AUROC | AUPRC | Sensitivity | Specificity | Brier score | ECE |
|---|---|---|---|---|---|---|
| 1. Metadata baseline (age/sex/site, logistic regression) | 0.803 [0.765, 0.841] | 0.455 [0.377, 0.542] | 0.787 [0.716, 0.854] | 0.698 [0.664, 0.734] | 0.190 [0.176, 0.204] | 0.244 |
| 2. Classical ML (hand-crafted features, gradient boosting) | 0.845 [0.814, 0.874] | 0.510 [0.428, 0.606] | 0.757 [0.683, 0.824] | 0.752 [0.716, 0.783] | 0.160 [0.146, 0.175] | 0.175 |
| 3. CNN (trained from scratch, no pretrained backbone) | 0.872 [0.848, 0.897] | 0.537 [0.458, 0.628] | 0.926 [0.882, 0.969] | 0.680 [0.645, 0.718] | 0.172 [0.157, 0.186] | 0.216 |

The CNN has the highest observed AUROC, AUPRC, and sensitivity; histogram gradient boosting has the highest specificity and the lowest Brier score and ECE. These are descriptive differences; separate confidence-interval overlap does not establish statistical superiority, equivalence, or absence of a difference. Paired lesion-group comparisons were made on the held-out set (above), not on this subset. Input information and model family change together, so the observed differences cannot be attributed to image information alone.

The calibration intercepts are negative for all three models (−1.56, −1.34, −1.78 for models 1–3; slopes 1.02, 0.91, 1.19), and the reliability diagrams (`reports/v2/<model>/reliability_diagram.png`) show predicted probabilities above observed frequencies. This suggests systematic overestimation of positive-group probabilities. Class weighting is a plausible contributor, but its causal effect has not been isolated by an ablation.

**Fitted recalibration mappings** (calibration subset, 744 images, 133 positive; intercept and slope on the logit scale): −1.458 and 0.694 for model 1, −1.290 and 0.865 for model 2, −1.408 and 0.976 for model 3. These coefficients describe the fitted correction and are not themselves evidence of improvement; the held-out comparison above is.

**Frozen thresholds** (chosen on this subset; raw-probability scale, with the equivalent recalibrated value in brackets): 0.391 (0.146) for model 1, 0.311 (0.121) for model 2, 0.532 (0.217) for model 3. At these thresholds, tuning-subset sensitivity was 0.919, 0.904, and 0.904 and specificity 0.550, 0.594, and 0.706. Decisions are made on the raw probability, so they do not depend on the calibrator.

**Grad-CAM.** `reports/v2/gradcam/panel_tune.png` shows heat maps for tuning-subset examples sampled at random within each outcome group. A map shows where the features that raised the CNN's score were active; it describes the model, not the lesion, and is not evidence that a prediction is correct (`src/explain/gradcam.py`).

Full outputs are in `reports/v2/<model>/`: `metrics.json`, the tune and calibration predictions, `calibrator.json`, `threshold.json`, and the reliability diagram.

### Original split, validation subset (preliminary)

**Preliminary validation-set performance on the original split (1,527 images), which has the known cross-split near-duplicate limitation**, threshold 0.5, with the same kind of image-level bootstrap CIs. These results are kept for the record and are superseded by the tables above. The two tables use different evaluation images and are not directly comparable.

| Model | AUROC | AUPRC | Sensitivity | Specificity | Brier score | ECE |
|---|---|---|---|---|---|---|
| 1. Metadata baseline (age/sex/site, logistic regression) | 0.787 [0.761, 0.813] | 0.424 [0.376, 0.481] | 0.800 [0.755, 0.845] | 0.688 [0.663, 0.712] | 0.199 | 0.241 |
| 2. Classical ML (hand-crafted features, gradient boosting) | 0.840 [0.818, 0.862] | 0.555 [0.502, 0.616] | 0.747 [0.697, 0.799] | 0.730 [0.708, 0.756] | 0.160 | 0.163 |
| 3. CNN (trained from scratch, no pretrained backbone) | 0.850 [0.830, 0.869] | 0.528 [0.472, 0.588] | 0.920 [0.889, 0.949] | 0.643 [0.617, 0.668] | 0.197 | 0.253 |

Calibration intercepts on this subset were −1.47, −1.22, and −1.82 for models 1–3, with slopes near 1.

The CNN was trained from scratch because the original training environment could not download pretrained weights. Transfer learning is a possible future comparison; improved performance has not been demonstrated here.

## Evaluation work: completed and not done

The evaluation plan in [experimental design](reports/experimental-design.md) has been carried out, apart from the items listed as not done below:

- Duplicate-aware grouping, versioned development splits, and retraining of all three models (pull requests #4 to #6).
- One recalibration mapping per model, fitted on the calibration subset only (#4, #6).
- An operating-point rule prespecified from development data, with thresholds frozen before testing (#9).
- Held-out cohort checks, explicit handling of missing inputs and exclusions, a rehearsal on the tuning subset, and the one-time held-out evaluation of all models (#10, #11).
- Original-versus-recalibrated comparison on the same held-out cases, with the change in Brier score as the primary outcome.
- Lesion-group bootstrap intervals and paired model differences.
- Diagnosis-specific sensitivity, including melanoma.
- Grad-CAM heat maps for the CNN (#8).
- A web interface comparing the three frozen models on one image, with the CNN Grad-CAM, deployed publicly (#16 to #18).

Not done, and not claimed:

- No comparison with the reader-study data of Tschandl et al. (2020).
- No ablation of class weighting, so its contribution to the overestimated probabilities is not isolated.
- No repeated training runs. The intervals describe sampling of test cases for these fixed models, not variability across seeds.
- No pretrained backbone or transfer learning.
- No search for near-duplicate images between development and test, and no patient-level independence check.
- No evaluation by skin tone, which the dataset does not record, and no prospective or clinical evaluation.

## Team roles

| Role | Member |
|---|---|
| Data lead | Giuliana Curcio |
| Modelling lead | Abdul Aziz Mourad |
| Interface lead | Sophia Lee |
| Writing lead | Ariel Subekti |

The roles state who is answerable for an area, not who did all of its work.

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for the CRediT contribution statement, and [`MODEL_CARD.md`](MODEL_CARD.md) for the CNN's intended use, data, metrics, and limitations.

## Use of Generative AI

The team used the following generative AI tools:

- **Claude** (Anthropic, claude.ai, Opus 5.5 and Fable 5.2): comparing candidate datasets; planning the evaluation protocol; writing and debugging the single-image prediction, recalibration, training-split, threshold, held-out evaluation, Grad-CAM and test code; reviewing code and data checks; checking reported figures and reference details against the repository and the original publications; drafting and revising this README and the model card; reviewing the interface code and writing its deployment setup; drafting and editing the midterm report, sections of the final manuscript, and the presentation slides and script.
- **Claude Code** (Anthropic, Opus 5.5): writing and debugging the first versions of the data download, split, feature, model, evaluation and test code, and drafting `MODEL_CARD.md` and `CONTRIBUTIONS.md`.
- **GitHub Copilot** (GPT-5.6 Luna): code completion and debugging in the duplicate-aware split and validation scripts.
- **ChatGPT** (OpenAI, GPT-6.1 Sol, GPT-6 and GPT-6.2): drafting an early project plan; drafting and editing report text; writing and debugging the web interface (GPT-6.1 Sol); adding the interface's Grad-CAM display and hosting support (GPT-6.2).
- **OpenAI Codex** (GPT-6.1 Sol): finding candidate papers, building the literature evidence table in `reports/literature-review.md`, helping revise the experimental design, and aligning repository documentation with implemented and planned methods.

All AI-assisted code was reviewed by the authors, run end to end, and checked with the repository's tests. All AI-assisted text was reviewed and revised by the authors, and every reported number was checked against the saved outputs in this repository. Each cited paper was read by at least one author. No reference diagnosis, data or result was generated or altered by an AI tool. The authors take full responsibility for this work.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0, owned by the dataset authors and not redistributed here.

*Course prototype for research and educational purposes. Not a medical device and not for clinical use.*
