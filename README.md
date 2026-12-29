# FECD classification in in vivo confocal microscopy images

Code for the paper *Automated Classification of Fuchs Endothelial Corneal Dystrophy Using EfficientNet Models and
In Vivo Confocal Microscopy* (manuscript under revision).

Eleven ImageNet-pretrained EfficientNet models (B0–B7, V2-S, V2-M, V2-L) are fine-tuned to separate endothelial images
of patients with Fuchs endothelial corneal dystrophy (FECD) from images of healthy controls. The code trains all models
with one protocol and computes every table of the paper as well as the HiResCAM heatmaps.

> This is research code. It is not a medical device and must not be used for diagnosis.

## Results

Pooled out-of-fold predictions of 167 participants (58 with FECD, 109 healthy controls), one image per participant:

| Model | Input (W × H, px) | Correct | Accuracy (%) | AUC (%) | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| B0 | 224 × 224 | 162/167 | 97.01 | 99.45 | 54/58 | 108/109 |
| B1 | 240 × 240 | 161/167 | 96.41 | 98.53 | 53/58 | 108/109 |
| B2 | 260 × 260 | 160/167 | 95.81 | 99.32 | 53/58 | 107/109 |
| B3 | 300 × 300 | 158/167 | 94.61 | 93.56 | 50/58 | 108/109 |
| B4 | 380 × 380 | 160/167 | 95.81 | 98.69 | 51/58 | 109/109 |
| B5 | 456 × 456 | 162/167 | 97.01 | 99.54 | 53/58 | 109/109 |
| **B6** | 528 × 528 | **163/167** | **97.60** | **99.78** | 55/58 | 108/109 |
| B7 | 600 × 600 | 160/167 | 95.81 | 99.04 | 54/58 | 106/109 |
| V2-S | 384 × 384 | 159/167 | 95.21 | 97.69 | 52/58 | 107/109 |
| V2-M | 480 × 480 | 160/167 | 95.81 | 99.16 | 53/58 | 107/109 |
| V2-L | 480 × 480 | 159/167 | 95.21 | 98.32 | 53/58 | 106/109 |

Accuracy did not differ significantly among the models (Cochran's Q = 6.97, p = 0.729). The data come from one center,
and the groups differ in age. See the paper for the age analysis and the limitations.

## Files

```
fecd_cv.py         training, evaluation, tables, heatmaps
splits.csv         training / inner validation / test role of every participant in the five folds
requirements.txt
data/              images and metadata (not included, see below)
results/           predictions of all models and the tables of the paper
```

## Data

The images and participant data are not part of this repository. They are available from the corresponding author of
the paper on reasonable request. The files are expected in this form:

```
data/
  metadata.csv
  images/fecd/P000.jpg ...
  images/healthy/P058.jpg ...
```

`metadata.csv` has one row per image:

| Column | Meaning |
|---|---|
| `image_id` | `P029`; further images of the same person are `P029_2`, `P029_3` ... |
| `file` | path of the image inside `data/` |
| `group` | `fecd` or `healthy` |
| `age`, `sex` | age in years, `F` or `M` |
| `participant_id` | the same for all images of one person |

The identifiers are pseudonyms. The dataset has 185 images of 167 persons. Only the first image of each person is used.

## Usage

Python 3.12 and an NVIDIA GPU with 24 GB of memory (RTX 4090) were used.

```bash
pip install -r requirements.txt

python fecd_cv.py --smoke        # quick test of the pipeline
python fecd_cv.py                # train all 11 models, then write tables and figures to experiments/
python fecd_cv.py --models B6    # train one model only
python fecd_cv.py --report       # recompute the tables from results/ without training (needs data/metadata.csv)
```

An interrupted run continues with the first missing fold. If PyTorch does not find your GPU, install the build that
matches your CUDA version from <https://pytorch.org>.

## Method

* **Split:** stratified 5-fold cross-validation at the participant level. Of the four training folds, 20% are set aside
  as an inner validation subset. Very similar images of different participants are always kept in the same fold.
* **Training:** 30 epochs, batch size 4, AdamW (learning rate 2e-5, weight decay 0.03), label smoothing 0.2,
  random seed 42, on-the-fly augmentation of the training subset only.
* **Checkpoint:** highest inner validation accuracy; ties are decided by the lower loss. The test fold is used once.
* **Statistics:** Wilson intervals for proportions, participant-level bootstrap (10,000 resamples) for the AUC,
  Cochran's Q and exact McNemar tests between models, 1:1 age matching within 3 years.
* **Heatmaps:** HiResCAM on the last convolutional feature map, for the predicted class.

## Reproducibility

`splits.csv` fixes the split, because newer versions of scikit-learn shuffle differently. Training on a GPU is not fully
deterministic. When B6 was trained a second time on the same computer, all 167 predicted classes were the same, and the
predicted probabilities differed by at most 0.015.

## Citation

The reference will be added after publication.
