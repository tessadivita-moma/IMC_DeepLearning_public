
# Quantifying the Spatial Landscape of NMIBC – Training & Evaluation Guide

This repo contains code to train and evaluate **4 CNN-based architectures** (plus an SPCA+SVM pipeline) on IMC data from **non–muscle-invasive bladder cancer**:

1. **Architecture 1 – ChannelAdapter + ResNet** (29→3 1×1 conv + ResNet)
2. **Architecture 2 – BioSplit / BioMaskedMixer + ResNet** (epithelial, lymphoid, myeloid groups → 3 channels)
3. **Architecture 3 – 29-channel ResNet** (inflated conv1 to 29 channels)
4. **Architecture 4 – Marker-wise feature extraction + SPCA + SVM**

For each architecture, we typically:

* Train **pre-BCG** and **post-BCG** models separately
* Use **two different target columns**:

  * `Grade_cis_eq_hg` (grade: Low vs High)
  * `Resp2` (2-year response; binary)

---

## 1. Data layout

NOTE: all data in the project is protected by GDPR and not available publically, so only scripts are included! 

Expected folder structure:

```text
project_root/
├─ data/
│  ├─ pre_files/
│  │  ├─ metadata.csv
│  │  ├─ <image_1>.npy / .tif
│  │  └─ ...
│  └─ post_files/
│     ├─ metadata.csv
│     ├─ <image_1>.npy / .tif
│     └─ ...
├─ architecture1.py
├─ architecture2.py
├─ architecture3.py
├─ architecture4.py
├─ IMC_Evaluate.ipynb
└─ 01_dataprep.ipynb
```

Each `metadata.csv` should contain at least:

* `filename` – file name of the IMC array (`.npy` or `.tif`)
* `mob` – patient ID (used to compute `mob_norm` for patient-level CV)
* `Grade_cis_eq_hg` – grade label (e.g. “LG”, “HG”, etc.)
* `Resp2` – 2-year response label (binary or categorical you mapped to 0/1)

> **Note:** For grade, the scripts use `map_grade(...)` to convert various text labels → `"Low"` / `"High"`. For `Resp2`, you can either:
>
> * Store it already as `0/1` and adjust the script to skip `map_grade`, or
> * Add a `map_resp(...)` function and reuse the same pattern.

---

## 2. Environment / Dependencies

Python ≥ 3.9 and:

```bash
pip install \
  torch torchvision \
  numpy pandas matplotlib \
  scikit-learn imbalanced-learn \
  tifffile joblib
```

CUDA is optional but strongly recommended.

---

## 3. Training – Architectures 1–3 (CNNs)

All three CNN-based scripts have been adjusted so you can specify:

* `--data_dir` – where IMC arrays + `metadata.csv` live
* `--target_col` – which metadata column to use as label
* `--output_dir` – where to save runs

The scripts handle 5-fold patient-level CV and write:

* `runs_.../fold_k/best.pt` – best model weights for fold `k`
* `runs_.../fold_k/train_split.csv`, `test_split.csv`
* `runs_.../cv_summary.json` – fold metrics

### 3.1 Architecture 1 – ChannelAdapter + ResNet

**Script**: `architecture1.py`
**Model**: 29-channel IMC → 1×1 conv (ChannelAdapter) → 3-channel → ResNet18/50

#### PRE, grade

```bash
python architecture1.py \
  --data_dir data/pre_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_pre_arch1_grade \
  --model_name resnet18
```

#### PRE, Resp2

```bash
python architecture1.py \
  --data_dir data/pre_files \
  --target_col Resp2 \
  --output_dir runs_pre_arch1_resp2 \
  --model_name resnet18
```

#### POST, grade

```bash
python architecture1.py \
  --data_dir data/post_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_post_arch1_grade \
  --model_name resnet18
```

#### POST, Resp2

```bash
python architecture1.py \
  --data_dir data/post_files \
  --target_col Resp2 \
  --output_dir runs_post_arch1_resp2 \
  --model_name resnet18
```

---

### 3.2 Architecture 2 – BioSplit / BioMaskedMixer + ResNet

**Script**: `architecture2.py`
**Model**: `BioMaskedMixer(29 → 3)` with fixed epithelial / lymphoid / myeloid groups → ResNet

Inside the script you define channel index groups like:

```python
EPI = [ ... ]   # epithelial marker indices
LYM = [ ... ]   # lymphoid marker indices
MYE = [ ... ]   # myeloid marker indices
```

Then **CLI usage is the same structure** as Arch1:

#### PRE, grade

```bash
python architecture2.py \
  --data_dir data/pre_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_pre_arch2_biosplit_grade \
  --model_name resnet18
```

#### PRE, Resp2

```bash
python architecture2.py \
  --data_dir data/pre_files \
  --target_col Resp2 \
  --output_dir runs_pre_arch2_biosplit_resp2 \
  --model_name resnet18
```

#### POST, grade

```bash
python architecture2.py \
  --data_dir data/post_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_post_arch2_biosplit_grade \
  --model_name resnet18
```

#### POST, Resp2

```bash
python architecture2.py \
  --data_dir data/post_files \
  --target_col Resp2 \
  --output_dir runs_post_arch2_biosplit_resp2 \
  --model_name resnet18
```

---

### 3.3 Architecture 3 – 29-channel ResNet (inflated conv1)

**Script**: `architecture3.py`
**Model**: ResNet18/50 with `conv1` modified from `(3,7,7)` → `(29,7,7)` using channel-wise weight replication.

Commands are again the same pattern:

#### PRE, grade

```bash
python architecture3.py \
  --data_dir data/pre_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_pre_arch3_conv29_grade \
  --model_name resnet18
```

#### PRE, Resp2

```bash
python architecture3.py \
  --data_dir data/pre_files \
  --target_col Resp2 \
  --output_dir runs_pre_arch3_conv29_resp2 \
  --model_name resnet18
```

#### POST, grade

```bash
python architecture3.py \
  --data_dir data/post_files \
  --target_col Grade_cis_eq_hg \
  --output_dir runs_post_arch3_conv29_grade \
  --model_name resnet18
```

#### POST, Resp2

```bash
python architecture3.py \
  --data_dir data/post_files \
  --target_col Resp2 \
  --output_dir runs_post_arch3_conv29_resp2 \
  --model_name resnet18
```

---

## 4. Training – Architecture 4 (ResNet50 features + SPCA + SVM)

**Script**: `architecture4.py`
**Model**:

1. For each marker channel (29 total):

   * Treat it as a grayscale image
   * Replicate to 3 channels
   * Feed through a **frozen ResNet50** to get a 2048-D embedding
   * Average over tiles (optional)
2. Concatenate all 29 marker embeddings → **29×2048 features**
3. Run **MiniBatchSparsePCA** (e.g. 29 components)
4. Train **SVM (RBF)** with optional RandomOverSampler

The script has CLI arguments mirroring the CNN scripts:

#### PRE, grade

```bash
python architecture4.py \
  --data_dir data/pre_files \
  --target_col Grade_cis_eq_hg \
  --run_dir runs_pre_arch4_spca_svm_grade
```

#### PRE, Resp2

```bash
python architecture4.py \
  --data_dir data/pre_files \
  --target_col Resp2 \
  --run_dir runs_pre_arch4_spca_svm_resp2
```

#### POST, grade

```bash
python architecture4.py \
  --data_dir data/post_files \
  --target_col Grade_cis_eq_hg \
  --run_dir runs_post_arch4_spca_svm_grade
```

#### POST, Resp2

```bash
python architecture4.py \
  --data_dir data/post_files \
  --target_col Resp2 \
  --run_dir runs_post_arch4_spca_svm_resp2
```

The script writes, per fold:

* `fold_k_train_features.npy`, `fold_k_test_features.npy`
* `fold_k_train_labels.npy`, `fold_k_test_labels.npy`
* `fold_k/spca.joblib`, `fold_k/svm_rbf.joblib`
* `fold_k/metrics.json`
* Global `cv_summary.json`

---

## 5. Evaluation – Architectures 1–3 (CNN runs)

Use `analyze_run_generic` in `IMC_Evaluate.ipynb`.

Example: **POST, grade, Architecture 3 (conv29)**

```python
from eval_cnn_runs import analyze_run_generic

all_true, all_prob, folds_df = analyze_run_generic(
    run_dir   = "runs_post_arch3_conv29_grade",
    data_dir  = "data/post_files",
    label     = "POST – Arch3 conv29 – Grade",
    model_name= "resnet18",
    mode      = "imc29",          # 29-channel IMC
    arch      = "conv29",         # one of: "rgb", "channel_adapter", "conv29", "bio_masked"
    img_size  = 1160,
    patch_size= 448,
    n_folds   = 5,
    batch_size= 64,
    num_workers=4,
    expect_channels=29,
)
```

Examples for other architectures:

* **Architecture 1 (ChannelAdapter):**

```python
analyze_run_generic(
    run_dir   = "runs_post_arch1_grade",
    data_dir  = "data/post_files",
    label     = "POST – Arch1 ChannelAdapter – Grade",
    model_name= "resnet18",
    mode      = "imc29",
    arch      = "channel_adapter",
    img_size  = 1160,
    patch_size= 448,
)
```

* **Architecture 2 (BioSplit / BioMaskedMixer):**

```python
from eval_cnn_runs import analyze_run_generic
from train_arch2_biosplit import EPI, LYM, MYE  # or import from wherever you defined them

analyze_run_generic(
    run_dir   = "runs_post_arch2_biosplit_grade",
    data_dir  = "data/post_files",
    label     = "POST – Arch2 BioSplit – Grade",
    model_name= "resnet18",
    mode      = "imc29",
    arch      = "bio_masked",
    img_size  = 1160,
    patch_size= 448,
    bio_groups=(EPI, LYM, MYE),
)
```

* **RGB H&E baseline (if you have it):**

```python
analyze_run_generic(
    run_dir   = "runs_he_resnet18_grade",
    data_dir  = "data/he_files",
    label     = "H&E RGB – Grade",
    model_name= "resnet18",
    mode      = "rgb",
    arch      = "rgb",
    img_size  = 224,
)
```

`analyze_run_generic` will:

* Read `cv_summary.json` (if present) and plot per-fold AUROC
* Load `fold_k/best.pt` and `fold_k/test_split.csv`
* Compute and plot:

  * Aggregate ROC and AUC
  * Aggregate Precision–Recall and PR-AUC
  * Best F1 threshold on the pooled test predictions

---

## 6. Evaluation – Architecture 4 (SPCA + SVM)

Use `analyze_arch4_spca_svm` from `eval_arch4_spca_svm.py`.

Example: **POST, Resp2, Arch4**

```python
from eval_arch4_spca_svm import analyze_arch4_spca_svm

all_true, all_prob, folds_df = analyze_arch4_spca_svm(
    run_dir = "runs_post_arch4_spca_svm_resp2",
    label   = "POST – Arch4 SPCA+SVM – Resp2",
    n_folds = 5,
)
```

This function:

* Reads `cv_summary.json` and plots per-fold AUROC
* For each fold:

  * Loads `*_test_features.npy`, `*_test_labels.npy`
  * Loads `spca.joblib` and `svm_rbf.joblib`
  * Gets probabilities on test features
* Aggregates across folds and plots:

  * ROC + AUC
  * PR + PR-AUC
  * Prints best F1 threshold

---

## 7. Summary of all runs

You get **16 runs** if you train everything:

| Architecture | Data split | Target | Example `output_dir` / `run_dir` |
| ------------ | ---------: | -----: | -------------------------------- |
| Arch1        |        PRE |  Grade | `runs_pre_arch1_grade`           |
| Arch1        |        PRE |  Resp2 | `runs_pre_arch1_resp2`           |
| Arch1        |       POST |  Grade | `runs_post_arch1_grade`          |
| Arch1        |       POST |  Resp2 | `runs_post_arch1_resp2`          |
| Arch2        |        PRE |  Grade | `runs_pre_arch2_biosplit_grade`  |
| Arch2        |        PRE |  Resp2 | `runs_pre_arch2_biosplit_resp2`  |
| Arch2        |       POST |  Grade | `runs_post_arch2_biosplit_grade` |
| Arch2        |       POST |  Resp2 | `runs_post_arch2_biosplit_resp2` |
| Arch3        |        PRE |  Grade | `runs_pre_arch3_conv29_grade`    |
| Arch3        |        PRE |  Resp2 | `runs_pre_arch3_conv29_resp2`    |
| Arch3        |       POST |  Grade | `runs_post_arch3_conv29_grade`   |
| Arch3        |       POST |  Resp2 | `runs_post_arch3_conv29_resp2`   |
| Arch4        |        PRE |  Grade | `runs_pre_arch4_spca_svm_grade`  |
| Arch4        |        PRE |  Resp2 | `runs_pre_arch4_spca_svm_resp2`  |
| Arch4        |       POST |  Grade | `runs_post_arch4_spca_svm_grade` |
| Arch4        |       POST |  Resp2 | `runs_post_arch4_spca_svm_resp2` |

You can tweak names however you like – the key is to keep **pre vs post** and **grade vs Resp2** clearly separated so you can line them up with the experiments in your report.
