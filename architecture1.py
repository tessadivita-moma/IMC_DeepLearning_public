# ==== IMPORTS ====
import os, random, json, time, copy, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, precision_score, recall_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

# ==== ARGPARSE ====
def parse_args():
    parser = argparse.ArgumentParser(description="IMC 29-channel ResNet classifier with CV")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/pre_files",
        help="Directory containing IMC arrays and metadata.csv",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="Grade_cis_eq_hg",
        help="Name of the target column in metadata.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save runs (default: auto-derived from data_dir + target_col)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="resnet18",
        choices=["resnet18", "resnet50"],
        help="Backbone model to use",
    )
    return parser.parse_args()

args = parse_args()

# ==== CONFIG ====
DATA_DIR   = args.data_dir
TARGET_COL = args.target_col
MODEL_NAME = args.model_name

META_CSV   = str(Path(DATA_DIR) / "metadata.csv")

# If not provided, auto-name the output directory
if args.output_dir is None:
    out_name = f"runs_{Path(DATA_DIR).name}_{TARGET_COL}"
    OUTPUT_DIR = out_name
else:
    OUTPUT_DIR = args.output_dir

IMG_SIZE   = 1190
BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-4
NUM_WORKERS = 1
SEED       = 42

PATIENCE       = 3
MIN_DELTA      = 1e-3
WARMUP_EPOCHS  = 2
RESET_ON_UNFREEZE = True

print(f"Using DATA_DIR={DATA_DIR}")
print(f"Using TARGET_COL={TARGET_COL}")
print(f"Using OUTPUT_DIR={OUTPUT_DIR}")
print(f"Using MODEL_NAME={MODEL_NAME}")

# ==== SEEDING ====
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything()

# ==== LOAD METADATA ====
meta_path = Path(META_CSV)
if not meta_path.exists():
    raise FileNotFoundError(f"metadata.csv not found at {meta_path}. Generate it first.")

df = pd.read_csv(meta_path)

if TARGET_COL not in df.columns:
    raise ValueError(f"'{TARGET_COL}' not found in metadata. Columns: {df.columns.tolist()}")

# ---- Map grade → Low / High (robust to common variants) ----
def map_grade(x):
    s = str(x).strip().lower()
    # ambiguous labels → NaN (drop)
    if s in {"lg/hg", "hg/lg"}:
        return np.nan
    # low grade aliases
    if s in {"lg", "low", "low grade", "grade 1", "g1", "grade1", "grade 2", "g2", "grade2"}:
        return "Low"
    # high grade aliases
    if s in {"hg", "high", "high grade", "grade 3", "g3", "grade3"}:
        return "High"
    return np.nan

# Keep BatchNorms frozen when their params are frozen (call this every epoch after model.train(True))
def freeze_bn_in_frozen_modules(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters(recurse=False))
            if (not params) or all((not p.requires_grad) for p in params):
                m.eval()

df["target_bin"] = df[TARGET_COL].apply(map_grade)

# Keep valid rows only
if "filename" not in df.columns:
    raise ValueError("Expected 'filename' column in metadata.")

df = df.dropna(subset=["filename", "target_bin"]).copy()
df["img_path"] = df["filename"].apply(lambda x: str(Path(DATA_DIR) / x))
df = df[df["img_path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)

# ... everything else in your script stays the same ...

# later, when you first define out_dir:
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
out_dir = Path(OUTPUT_DIR)
out_dir.mkdir(parents=True, exist_ok=True)

# (rest of training loop unchanged)
