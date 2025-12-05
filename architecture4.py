# ==================== CONFIG (via CLI) ====================
import os, json, time, math, warnings, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    precision_score, recall_score, confusion_matrix, classification_report
)
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.svm import SVC

try:
    from imblearn.over_sampling import RandomOverSampler
except Exception:
    RandomOverSampler = None

try:
    import tifffile as tiff
except Exception:
    tiff = None

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_float32_matmul_precision("high")


# -------------------- Argparse --------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Marker-wise ResNet50 feature extraction + SPCA + SVM on 29-channel IMC"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/post_files",
        help="Directory with IMC arrays and metadata.csv",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="Grade_cis_eq_hg",
        help="Target column in metadata.csv (e.g. Grade_cis_eq_hg, Response_2yr)",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Output directory for this run. "
             "If None, will be derived from data_dir and target_col.",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of CV folds (patient-level).",
    )
    return parser.parse_args()


args = parse_args()

# ---- Core experiment config (some via CLI) ----
DATA_DIR   = args.data_dir
TARGET_COL = args.target_col
N_FOLDS    = args.n_folds
SEED       = 42

META_CSV   = str(Path(DATA_DIR) / "metadata.csv")

# If run_dir not provided, build a sensible default
if args.run_dir is None:
    RUN_DIR = f"runs_{Path(DATA_DIR).name}_{TARGET_COL}_markerwise"
else:
    RUN_DIR = args.run_dir

# Feature extraction
EXPECT_CHANNELS = 29
USE_GPU         = True                  # if CUDA is available
BATCH_CHUNK     = 4                     # channels processed per mini-batch (tune for VRAM)
TILE_SIZE       = None                  # e.g., 768 or 1024 to tile huge images; None = whole image
TILE_OVERLAP    = 0                     # pixels overlap between tiles
Z_SCORE_PER_IMG = True                  # per-image, per-channel z-score before feature extraction

# Dimensionality reduction & classifier
SPCA_COMPONENTS = 29
SPCA_BATCH      = 256
SVM_C           = 1.0
SVM_GAMMA       = "scale"
SVM_PROB        = True                  # enable probability (for AUROC)
ROS_ENABLED     = True                  # RandomOverSampler on train

# Output
SAVE_FEATURES   = True                  # cache raw concatenated features (pre-SPCA)

print(f"Using DATA_DIR   = {DATA_DIR}")
print(f"Using TARGET_COL = {TARGET_COL}")
print(f"Using RUN_DIR    = {RUN_DIR}")
print(f"N_FOLDS          = {N_FOLDS}")

# -------------------- Utils --------------------
def seed_everything(seed=SEED):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def map_grade(x):
    s = str(x).strip().lower()
    if s in {"lg/hg", "hg/lg"}:
        return np.nan
    if s in {"lg", "low", "low grade", "grade 1", "g1", "grade1", "grade 2", "g2", "grade2"}:
        return "Low"
    if s in {"hg", "high", "high grade", "grade 3", "g3", "grade3"}:
        return "High"
    return np.nan

def norm_mob(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.extract(r"^(\d+)")[0].fillna("")
    return s.str.lstrip("0").replace("", np.nan)

def load_hwc_array(path: str, expect_channels=EXPECT_CHANNELS) -> np.ndarray:
    """Return float32 HxWxC array."""
    if path.endswith(".npy"):
        arr = np.load(path)
    elif path.endswith(".tif") or path.endswith(".tiff"):
        if tiff is None:
            raise ImportError("tifffile is required for .tiff stacks")
        arr = tiff.imread(path)
        if arr.ndim != 3:
            raise RuntimeError(f"Expected 3D array for {path}, got {arr.shape}")
        # Make HWC if needed
        if arr.shape[0] in (expect_channels, expect_channels + 1) and arr.shape[-1] not in (expect_channels, expect_channels + 1):
            arr = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Unsupported file type: {path}")
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim != 3 or arr.shape[2] != expect_channels:
        raise RuntimeError(f"Expected HxWx{expect_channels}, got {arr.shape} for {path}")
    return arr

def per_image_zscore(x: np.ndarray, eps=1e-6) -> np.ndarray:
    # x: HxWxC
    m = x.mean(axis=(0,1), keepdims=True)
    s = x.std(axis=(0,1), keepdims=True)
    s = np.maximum(s, eps)
    return (x - m) / s

# ------------- ResNet-50 feature extractor -------------
class ResNet50Embedder(nn.Module):
    """Frozen ResNet-50 returning 2048-D vectors from GAP, accepts 3xHxW."""
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        # up to GAP (remove FC)
        self.backbone = nn.Sequential(*(list(resnet.children())[:-1]))
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: Bx3xHxW (float32, unnormalized 0-1 or z-scored arbitrary scale)
        x = (x - self.mean) / self.std
        f = self.backbone(x)         # Bx2048x1x1
        return f.flatten(1)          # Bx2048

def to_rgb_3ch(single_ch: torch.Tensor) -> torch.Tensor:
    # single_ch: Bx1xHxW -> Bx3xHxW (replicate channel)
    return single_ch.repeat(1, 3, 1, 1)

def tile_indices(H: int, W: int, tile: int, overlap: int) -> List[Tuple[int,int,int,int]]:
    if tile is None: return [(0, H, 0, W)]
    stride = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, max(stride, 1)))
    xs = list(range(0, max(W - tile, 0) + 1, max(stride, 1)))
    boxes = []
    for y in ys:
        for x in xs:
            y2 = min(y + tile, H); x2 = min(x + tile, W)
            boxes.append((y, y2, x, x2))
    if (ys[-1] + tile) < H: boxes.append((H - tile, H, 0, W))
    if (xs[-1] + tile) < W: boxes.append((0, H, W - tile, W))
    return boxes

@torch.no_grad()
def embed_core(arr_hwc: np.ndarray, model: ResNet50Embedder, device: str) -> np.ndarray:
    """
    For a single core (HxWxC), compute concatenated channel embeddings:
    For each channel: (optionally tiled) -> mean of tile embeddings -> 2048.
    Returns: (C*2048,) float32
    """
    H, W, C = arr_hwc.shape
    assert C == EXPECT_CHANNELS, f"Expected {EXPECT_CHANNELS} channels, got {C}"
    x = arr_hwc
    if Z_SCORE_PER_IMG:
        x = per_image_zscore(x)

    boxes = tile_indices(H, W, TILE_SIZE, TILE_OVERLAP)

    feats = []
    for c in range(C):
        tile_vecs = []
        for (y1, y2, x1, x2) in boxes:
            patch = x[y1:y2, x1:x2, c]                    # h x w
            t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0)  # 1x1xhxw
            t = t.to(device=device, dtype=torch.float32)
            rgb = to_rgb_3ch(t)                           # 1x3xhxw
            vec = model(rgb)                              # 1x2048
            tile_vecs.append(vec.squeeze(0).cpu().numpy())
        ch_feat = np.mean(np.stack(tile_vecs, axis=0), axis=0).astype(np.float32)  # 2048
        feats.append(ch_feat)
    return np.concatenate(feats, axis=0)  # (C*2048,)

# -------------------- Data loading --------------------
def prepare_dataframe() -> pd.DataFrame:
    meta_path = Path(META_CSV)
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {meta_path}")
    df = pd.read_csv(meta_path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"'{TARGET_COL}' not in metadata. Found: {df.columns.tolist()}")
    if "filename" not in df.columns:
        raise ValueError("Expected 'filename' column in metadata.")

    df["target_bin"] = df[TARGET_COL].apply(map_grade)
    df = df.dropna(subset=["filename", "target_bin"]).copy()
    df["img_path"] = df["filename"].apply(lambda x: str(Path(DATA_DIR) / x))
    df = df[df["img_path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)
    if "mob_norm" not in df.columns:
        if "mob" not in df.columns:
            raise ValueError("Expected a 'mob' column to derive 'mob_norm' for patient-level split.")
        df["mob_norm"] = norm_mob(df["mob"])
    label_map = {"Low":0, "High":1}
    df["y"] = df["target_bin"].map(label_map).astype(int)
    return df

# -------------------- Main CV routine --------------------
def main():
    seed_everything(SEED)
    device = "cuda" if (USE_GPU and torch.cuda.is_available()) else "cpu"
    print("Device:", device)

    out_dir = Path(RUN_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_dataframe()
    print("Label counts:", df["y"].value_counts().to_dict())

    # Patient-level stratification
    pat_series = df["mob_norm"].astype(str)
    pat_label = df.groupby(pat_series)["y"].mean().round().astype(int)
    uniq_pats = pat_label.index.values
    y_pat = pat_label.values

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # Model for embedding
    embedder = ResNet50Embedder(pretrained=True).to(device)
    embedder.eval()

    fold_summaries = []

    # Cache for features to avoid recompute across folds
    feat_cache = {}  # key: img_path -> np.ndarray (C*2048,)

    for fold_idx, (pat_tr, pat_te) in enumerate(skf.split(uniq_pats, y_pat)):
        print(f"\n=== Fold {fold_idx+1}/{N_FOLDS} ===")
        train_pats = set(uniq_pats[pat_tr]); test_pats = set(uniq_pats[pat_te])

        df_train = df[df["mob_norm"].astype(str).isin(train_pats)].reset_index(drop=True)
        df_test  = df[df["mob_norm"].astype(str).isin(test_pats)].reset_index(drop=True)

        # -------- Feature extraction (concat channel embeddings) --------
        def extract_block(frame: pd.DataFrame, split_name: str):
            X_list, y_list, ids = [], [], []
            t0 = time.time()
            for i, row in frame.iterrows():
                p = row["img_path"]
                if p in feat_cache:
                    vec = feat_cache[p]
                else:
                    arr = load_hwc_array(p, expect_channels=EXPECT_CHANNELS)
                    vec = embed_core(arr, embedder, device)
                    feat_cache[p] = vec
                X_list.append(vec); y_list.append(int(row["y"])); ids.append(p)
                if (i+1) % 10 == 0:
                    print(f"[{split_name}] {i+1}/{len(frame)} embedded...")
            X = np.stack(X_list, axis=0).astype(np.float32)
            y = np.asarray(y_list, dtype=np.int64)
            print(f"[{split_name}] done. Time: {time.time()-t0:.1f}s  Shape: {X.shape}")
            if SAVE_FEATURES:
                np.save(out_dir / f"fold_{fold_idx}_{split_name}_features.npy", X)
                np.save(out_dir / f"fold_{fold_idx}_{split_name}_labels.npy", y)
                pd.DataFrame({"path": ids, "y": y}).to_csv(out_dir / f"fold_{fold_idx}_{split_name}_index.csv", index=False)
            return X, y

        X_tr_raw, y_tr = extract_block(df_train, "train")
        X_te_raw, y_te = extract_block(df_test,  "test")

        # -------- Sparse PCA --------
        spca = MiniBatchSparsePCA(
            n_components=SPCA_COMPONENTS,
            batch_size=SPCA_BATCH,
            random_state=SEED
        )
        print("Fitting MiniBatchSparsePCA...")
        X_tr_pc = spca.fit_transform(X_tr_raw)
        X_te_pc = spca.transform(X_te_raw)
        np.save(out_dir / f"fold_{fold_idx}_spca_components.npy", spca.components_)

        # -------- Random over-sampling (train only) --------
        if ROS_ENABLED:
            if RandomOverSampler is None:
                raise RuntimeError("imblearn is not installed, but ROS_ENABLED=True. Install imbalanced-learn.")
            ros = RandomOverSampler(random_state=SEED)
            X_bal, y_bal = ros.fit_resample(X_tr_pc, y_tr)
            print("After ROS:", {k:int(v) for k,v in pd.Series(y_bal).value_counts().to_dict().items()})
        else:
            X_bal, y_bal = X_tr_pc, y_tr

        # -------- SVM (RBF) --------
        clf = SVC(
            kernel="rbf",
            C=SVM_C,
            gamma=SVM_GAMMA,
            probability=SVM_PROB,
            random_state=SEED
        )
        print("Training SVM...")
        clf.fit(X_bal, y_bal)

        # -------- Evaluation --------
        y_pred = clf.predict(X_te_pc)
        if SVM_PROB:
            y_prob = clf.predict_proba(X_te_pc)[:, 1]
        else:
            dfscore = clf.decision_function(X_te_pc)
            r = (dfscore - dfscore.min()) / (dfscore.ptp() + 1e-8)
            y_prob = r

        acc  = accuracy_score(y_te, y_pred)
        f1   = f1_score(y_te, y_pred, average="binary", pos_label=1)
        try:
            auroc = roc_auc_score(y_te, y_prob) if len(np.unique(y_te)) > 1 else float("nan")
        except ValueError:
            auroc = float("nan")
        prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
        rec  = recall_score(y_te, y_pred, pos_label=1, zero_division=0)
        cm   = confusion_matrix(y_te, y_pred, labels=[0,1]).tolist()

        print("\n📊 Fold results:")
        print(f"Acc {acc:.4f} | F1 {f1:.4f} | AUROC {auroc:.4f} | Prec {prec:.4f} | Rec {rec:.4f}")
        print("\nClassification report (test):\n",
              classification_report(y_te, y_pred, target_names=["Low","High"], zero_division=0))

        # Save artifacts
        fold_dir = out_dir / f"fold_{fold_idx}"; fold_dir.mkdir(parents=True, exist_ok=True)
        with open(fold_dir / "metrics.json", "w") as f:
            json.dump({
                "acc": float(acc), "f1": float(f1),
                "auroc": None if not np.isfinite(auroc) else float(auroc),
                "precision": float(prec), "recall": float(rec),
                "confusion_matrix": cm,
                "config": {
                    "n_components": SPCA_COMPONENTS,
                    "svm": {"C": SVM_C, "gamma": SVM_GAMMA, "probability": SVM_PROB},
                    "ros": ROS_ENABLED,
                    "tile_size": TILE_SIZE, "tile_overlap": TILE_OVERLAP,
                }
            }, f, indent=2)
        # Save trained reducers/classifier
        import joblib
        joblib.dump(spca, fold_dir / "spca.joblib")
        joblib.dump(clf,  fold_dir / "svm_rbf.joblib")

        fold_summaries.append({
            "fold": fold_idx, "acc": float(acc),
            "f1": float(f1),
            "auroc": None if not np.isfinite(auroc) else float(auroc)
        })

    with open(Path(RUN_DIR) / "cv_summary.json", "w") as f:
        json.dump({"folds": fold_summaries}, f, indent=2)
    print("\n=== Cross-validation complete ===")
    print(pd.DataFrame(fold_summaries))


if __name__ == "__main__":
    main()
