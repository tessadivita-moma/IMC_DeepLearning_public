#!/usr/bin/env python
"""
Architecture 1:
ChannelAdapter (29 -> 3) + ImageNet-pretrained ResNet (18 or 50)
with 5-fold patient-level cross-validation on IMC tiles.

Usage examples:

# Pre-BCG, grade
python architecture1.py \
    --data_dir data/pre_files \
    --target_col Grade_cis_eq_hg \
    --output_dir runs_pre_arch1_grade \
    --model_name resnet50

# Post-BCG, grade
python architecture1.py \
    --data_dir data/post_files \
    --target_col Grade_cis_eq_hg \
    --output_dir runs_post_arch1_grade \
    --model_name resnet18

# Pre-BCG, response at 2 years (binary col Resp2)
python architecture1.py \
    --data_dir data/pre_files \
    --target_col Resp2 \
    --output_dir runs_pre_arch1_resp2 \
    --model_name resnet50
"""

import os
import json
import time
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, roc_auc_score, confusion_matrix,
    precision_score, recall_score, classification_report
)
from sklearn.utils.class_weight import compute_class_weight

try:
    import tifffile as tiff  # optional, for .tif/.tiff stacks
except Exception:
    tiff = None

from torch.cuda.amp import autocast, GradScaler

# ----------------- CLI -----------------
import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Architecture 1: ChannelAdapter (29→3) + ResNet with 5-fold CV on IMC."
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Directory containing IMC .npy/.tif files and metadata.csv"
    )
    parser.add_argument(
        "--target_col", type=str, required=True,
        help="Name of target column in metadata.csv (e.g. Grade_cis_eq_hg, Resp2)"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory where runs, metrics, and models will be saved"
    )
    parser.add_argument(
        "--model_name", type=str, default="resnet18",
        choices=["resnet18", "resnet50"],
        help="Backbone: resnet18 or resnet50 (default: resnet18)"
    )
    parser.add_argument(
        "--img_size", type=int, default=1190,
        help="Canvas side length before cropping patches (default: 1190)"
    )
    parser.add_argument(
        "--patch_size", type=int, default=448,
        help="Patch size fed to the network (default: 448)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Max epochs per fold (default: 30)"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Initial learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--num_workers", type=int, default=1,
        help="DataLoader workers (default: 1)"
    )
    parser.add_argument(
        "--patience", type=int, default=3,
        help="Early stopping patience (default: 3)"
    )
    parser.add_argument(
        "--min_delta", type=float, default=1e-3,
        help="Minimum AUROC improvement for early stopping (default: 1e-3)"
    )
    parser.add_argument(
        "--warmup_epochs", type=int, default=2,
        help="Epochs before early stopping is allowed (default: 2)"
    )
    parser.add_argument(
        "--reset_on_unfreeze", action="store_true",
        help="Reset patience counter when unfreezing new layers"
    )
    parser.add_argument(
        "--n_folds", type=int, default=5,
        help="Number of CV folds (default: 5)"
    )
    return parser.parse_args()

# ----------------- UTILITIES -----------------

def seed_everything(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def map_grade(x):
    """Map grade-like strings to Low / High for grade targets."""
    s = str(x).strip().lower()
    # ambiguous labels → NaN (drop)
    if s in {"lg/hg", "hg/lg"}:
        return np.nan
    # low grade aliases
    if s in {"lg", "low", "low grade", "grade 1", "g1", "grade1",
             "grade 2", "g2", "grade2"}:
        return "Low"
    # high grade aliases
    if s in {"hg", "high", "high grade", "grade 3", "g3", "grade3"}:
        return "High"
    return np.nan

def norm_mob(series: pd.Series) -> pd.Series:
    """Normalize mob to a patient-level ID (string of digits without leading zeros)."""
    s = series.astype(str).str.strip()
    s = s.str.extract(r"^(\d+)")[0].fillna("")
    return s.str.lstrip("0").replace("", np.nan)

def prepare_dataframe(meta_csv: Path,
                      data_dir: Path,
                      target_col: str) -> tuple[pd.DataFrame, dict]:
    """
    Load metadata, attach img paths, create 'y' labels and 'mob_norm' patient IDs.

    Returns:
        df : filtered DataFrame (filename, img_path, mob_norm, y, etc.)
        label_map : dict mapping human-readable labels -> int
    """
    if not meta_csv.exists():
        raise FileNotFoundError(f"metadata.csv not found at {meta_csv}")
    df = pd.read_csv(meta_csv)

    if target_col not in df.columns:
        raise ValueError(f"'{target_col}' not found in metadata. "
                         f"Columns: {df.columns.tolist()}")

    if "filename" not in df.columns:
        raise ValueError("Expected 'filename' column in metadata.")

    # Build img_path and filter missing files
    df["img_path"] = df["filename"].apply(lambda x: str(data_dir / x))
    df = df[df["img_path"].apply(lambda p: Path(p).is_file())].copy()

    # Patient ID normalization
    if "mob_norm" not in df.columns:
        if "mob" not in df.columns:
            raise ValueError("Expected 'mob' column to derive 'mob_norm' for patient split.")
        df["mob_norm"] = norm_mob(df["mob"])

    # ----- Label handling -----
    col_lower = target_col.lower()

    if "grade" in col_lower:
        # Grade-specific mapping (Low / High)
        df["target_bin"] = df[target_col].apply(map_grade)
        df = df.dropna(subset=["target_bin"]).copy()
        label_map = {"Low": 0, "High": 1}
        df["y"] = df["target_bin"].map(label_map).astype(int)
    else:
        # Generic binary mapping for e.g. Resp2
        df = df.dropna(subset=[target_col]).copy()
        vals = df[target_col]

        if pd.api.types.is_numeric_dtype(vals):
            # Assume already 0/1 or 1/2, etc.
            uniq = np.sort(vals.dropna().unique())
            if len(uniq) != 2:
                raise ValueError(f"Generic binary mapping expects 2 unique values in {target_col}, got {uniq}")
            # Map smallest -> 0, largest -> 1
            label_map = {int(uniq[0]): 0, int(uniq[1]): 1}
            df["y"] = vals.map(label_map).astype(int)
            df["target_bin"] = df["y"].map({0: str(uniq[0]), 1: str(uniq[1])})
        else:
            cats = vals.astype(str)
            uniq = cats.dropna().unique()
            if len(uniq) != 2:
                raise ValueError(f"Generic binary mapping expects 2 unique values in {target_col}, got {uniq}")
            label_map = {uniq[0]: 0, uniq[1]: 1}
            df["target_bin"] = cats
            df["y"] = df["target_bin"].map(label_map).astype(int)

    df = df.dropna(subset=["mob_norm"]).reset_index(drop=True)
    print("Label mapping:", label_map, "| counts:", df["y"].value_counts().to_dict())
    return df, label_map

# ----------------- DATASET -----------------

class IMC29Dataset(Dataset):
    """
    Loads 29-channel IMC stacks, per-image z-score normalizes, pads to IMG_SIZE,
    then returns either a random PATCH_SIZE crop (train) or center crop (eval).
    """

    def __init__(self, frame: pd.DataFrame,
                 augment: bool,
                 target_size: int,
                 patch_size: int,
                 expect_channels: int = 29):
        self.frame = frame.reset_index(drop=True)
        self.augment = augment
        self.target_size = int(target_size)
        self.patch_size = int(patch_size)
        self.expect_channels = int(expect_channels)

    def __len__(self):
        return len(self.frame)

    def _load_array(self, path: str) -> np.ndarray:
        if path.endswith(".npy"):
            arr = np.load(path)  # (H,W,C)
        elif path.endswith(".tif") or path.endswith(".tiff"):
            if tiff is None:
                raise ImportError("tifffile not available to read .tiff")
            arr = tiff.imread(path)  # (H,W,C) or (C,H,W)
            if arr.ndim == 3:
                if (arr.shape[0] in (self.expect_channels, self.expect_channels+1)
                        and arr.shape[-1] not in (self.expect_channels, self.expect_channels+1)):
                    arr = np.transpose(arr, (1, 2, 0))  # to HWC
        else:
            raise ValueError(f"Unsupported IMC file type: {path}")
        return arr

    @staticmethod
    def _pad_to(x: torch.Tensor, size: int) -> torch.Tensor:
        # x: (C,H,W)
        _, h, w = x.shape
        pad_h = max(size - h, 0)
        pad_w = max(size - w, 0)
        pl = pad_w // 2
        pr = pad_w - pl
        pt = pad_h // 2
        pb = pad_h - pt
        return torch.nn.functional.pad(x, (pl, pr, pt, pb), mode="constant", value=0.0)

    @staticmethod
    def _center_crop(x: torch.Tensor, size: int) -> torch.Tensor:
        _, h, w = x.shape
        if h == size and w == size:
            return x
        top = max((h - size) // 2, 0)
        left = max((w - size) // 2, 0)
        return x[:, top:top+size, left:left+size]

    @staticmethod
    def _random_crop(x: torch.Tensor, size: int) -> torch.Tensor:
        _, h, w = x.shape
        if h < size or w < size:
            x = IMC29Dataset._pad_to(x, size)
            _, h, w = x.shape
        top = np.random.randint(0, h - size + 1)
        left = np.random.randint(0, w - size + 1)
        return x[:, top:top+size, left:left+size]

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        path = row["img_path"]
        y = int(row["y"])

        arr = self._load_array(path)
        if arr.ndim != 3:
            raise RuntimeError(f"Expected HWC, got {arr.shape} for {path}")

        x = torch.from_numpy(arr).permute(2, 0, 1).float()  # C,H,W
        C, _, _ = x.shape
        if C != self.expect_channels:
            raise RuntimeError(f"Expected {self.expect_channels} channels, got {C} for {path}")

        # Per-image, per-channel z-score
        eps = 1e-6
        m = x.mean(dim=(1, 2), keepdim=True)
        s = x.std(dim=(1, 2), keepdim=True).clamp_min(eps)
        x = (x - m) / s

        # Pad then crop
        x = self._pad_to(x, self.target_size)
        if self.augment:
            x = self._random_crop(x, self.patch_size)
            # Light flips
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])   # horizontal
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[1])   # vertical
        else:
            x = self._center_crop(x, self.patch_size)

        return x, y, row["mob_norm"]

# ----------------- MODEL: ChannelAdapter + ResNet -----------------

class ChannelAdapter(nn.Module):
    """1x1 conv mixes 29 IMC channels down to 3 pseudo-RGB channels."""
    def __init__(self, in_ch: int, out_ch: int = 3, bn: bool = True):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.proj(x)))

class Normalize(nn.Module):
    """ImageNet-style channel-wise normalization."""
    def __init__(self, mean, std):
        super().__init__()
        m = torch.as_tensor(mean).view(1, -1, 1, 1)
        s = torch.as_tensor(std).view(1, -1, 1, 1)
        self.register_buffer("mean", m)
        self.register_buffer("std", s)

    def forward(self, x):
        return (x - self.mean) / self.std

def make_model(num_classes: int,
               model_name: str,
               in_ch: int = 29,
               pretrained: bool = True) -> nn.Module:
    """Architecture 1: ChannelAdapter(29→3) + ResNet."""
    name = model_name.lower()
    if name == "resnet18":
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
    elif name == "resnet50":
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
    else:
        raise ValueError("model_name must be 'resnet18' or 'resnet50'")

    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)

    adapter = ChannelAdapter(in_ch=in_ch, out_ch=3, bn=True)
    imagenet_norm = Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])

    model = nn.Sequential(
        adapter,
        imagenet_norm,
        backbone
    )
    return model

def get_backbone(m: nn.Module) -> nn.Module:
    """Return the ResNet backbone from Sequential(adapter, norm, backbone)."""
    if isinstance(m, nn.Sequential):
        return list(m.children())[-1]
    return m

# ----------------- FREEZE / UNFREEZE HELPERS -----------------

def freeze_bn_in_frozen_modules(model: nn.Module):
    """Keep BN layers in fully-frozen submodules in eval mode."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters(recurse=False))
            if (not params) or all((not p.requires_grad) for p in params):
                m.eval()

def freeze_all_but_head(model: nn.Module):
    backbone = get_backbone(model)
    for p in model.parameters():
        p.requires_grad = False
    for p in backbone.fc.parameters():
        p.requires_grad = True
    freeze_bn_in_frozen_modules(model)

def unfreeze_last_block(model: nn.Module, block_name: str = "layer4"):
    backbone = get_backbone(model)
    for p in model.parameters():
        p.requires_grad = False
    for name, p in backbone.named_parameters():
        if name.startswith(block_name) or name.startswith("fc."):
            p.requires_grad = True
    for name, m in backbone.named_modules():
        if isinstance(m, nn.BatchNorm2d) and not name.startswith(block_name):
            m.eval()

def unfreeze_more(model: nn.Module, up_to: str = "layer3"):
    backbone = get_backbone(model)
    found = False
    for name, p in backbone.named_parameters():
        if name.startswith(up_to):
            found = True
        if found or name.startswith("layer4") or name.startswith("fc."):
            p.requires_grad = True

def params_to_optimize(model: nn.Module):
    return (p for p in model.parameters() if p.requires_grad)

# ----------------- TRAIN / EVAL -----------------

AMP_ENABLED = torch.cuda.is_available()
scaler = GradScaler(enabled=AMP_ENABLED)

def run_one_epoch(model: nn.Module,
                  loader: DataLoader,
                  criterion: nn.Module,
                  optimizer: torch.optim.Optimizer | None,
                  device: str = "cuda") -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    if is_train:
        freeze_bn_in_frozen_modules(model)

    total_loss, total_correct, total_count = 0.0, 0, 0

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = torch.as_tensor(y, dtype=torch.long, device=device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=AMP_ENABLED):
            logits = model(x)
            loss = criterion(logits, y)

        if is_train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        pred = logits.argmax(dim=1)
        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (pred == y).sum().item()
        total_count += batch_size

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)

@torch.no_grad()
def evaluate(model: nn.Module,
             loader: DataLoader,
             device: str = "cuda",
             criterion: nn.Module | None = None) -> dict:
    model.eval()
    ce = criterion if criterion is not None else nn.CrossEntropyLoss()

    total_loss, total_count = 0.0, 0
    all_y, all_pred, all_prob1 = [], [], []

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        with autocast(enabled=AMP_ENABLED):
            logits = model(x)
            loss = ce(logits, y)
            probs = torch.softmax(logits, dim=1)[:, 1]

        pred = logits.argmax(dim=1)
        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.cpu().numpy().tolist())
        all_prob1.extend(probs.float().cpu().numpy().tolist())

    y_true = np.array(all_y)
    y_pred = np.array(all_pred)
    y_prob = np.array(all_prob1)

    avg_loss = total_loss / max(total_count, 1)
    acc = (y_true == y_pred).mean() if len(y_true) else 0.0
    f1 = f1_score(y_true, y_pred, average="binary", pos_label=1) if len(y_true) else 0.0

    try:
        auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auroc = float("nan")

    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "loss": avg_loss,
        "acc": acc,
        "f1": f1,
        "auroc": auroc,
        "precision": prec,
        "recall": rec,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }

# ----------------- MAIN CV LOOP -----------------

def main():
    args = parse_args()

    seed_everything(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    data_dir = Path(args.data_dir)
    meta_csv = data_dir / "metadata.csv"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, label_map = prepare_dataframe(meta_csv, data_dir, args.target_col)
    num_classes = 2

    # Patient-level stratification
    pat_series = df["mob_norm"].astype(str)
    pat_label = df.groupby(pat_series)["y"].mean().round().astype(int)
    uniq_pats = pat_label.index.values
    y_pat = pat_label.values

    skf = StratifiedKFold(n_splits=args.n_folds,
                          shuffle=True,
                          random_state=args.seed)

    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    fold_summaries = []

    for fold_idx, (pat_tr, pat_te) in enumerate(skf.split(uniq_pats, y_pat)):
        print(f"\n=== Fold {fold_idx+1}/{args.n_folds} ===")
        train_pats = set(uniq_pats[pat_tr])
        test_pats = set(uniq_pats[pat_te])

        df_train = df[df["mob_norm"].astype(str).isin(train_pats)].reset_index(drop=True)
        df_test = df[df["mob_norm"].astype(str).isin(test_pats)].reset_index(drop=True)

        train_ds = IMC29Dataset(df_train, augment=True,
                                target_size=args.img_size,
                                patch_size=args.patch_size)
        test_ds = IMC29Dataset(df_test, augment=False,
                               target_size=args.img_size,
                               patch_size=args.patch_size)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=bool(args.num_workers > 0),
            prefetch_factor=4 if args.num_workers > 0 else None,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=bool(args.num_workers > 0),
            prefetch_factor=4 if args.num_workers > 0 else None,
        )

        model = make_model(
            num_classes=num_classes,
            model_name=args.model_name,
            in_ch=29,
            pretrained=True,
        ).to(device)
        model = model.to(memory_format=torch.channels_last)

        # Class weights (balanced)
        cls_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=df_train["y"].values,
        )
        print("Class weights (0,1):", cls_weights)
        weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        freeze_all_but_head(model)
        current_lr = args.lr
        optimizer = torch.optim.AdamW(
            params=params_to_optimize(model),
            lr=current_lr,
            weight_decay=1e-4,
        )

        best_auc, best_acc = -np.inf, -np.inf
        best_state = None
        best_epoch = 0
        epochs_no_improve = 0

        tr_losses, tr_accs = [], []
        val_losses, val_accs = [], []

        since = time.time()
        for epoch in range(1, args.epochs + 1):
            # Progressive unfreezing
            if epoch == 4:
                unfreeze_last_block(model, "layer4")
                current_lr *= 0.3
                optimizer = torch.optim.AdamW(
                    params=params_to_optimize(model),
                    lr=current_lr,
                    weight_decay=5e-4,
                )
                freeze_bn_in_frozen_modules(model)
                print(f"→ Unfroze layer4 + head; new LR = {current_lr:g}, WD = 5e-4")
                if args.reset_on_unfreeze:
                    epochs_no_improve = 0
                    print("↻ Reset patience after unfreezing layer4.")
            elif epoch == 7:
                unfreeze_more(model, up_to="layer3")
                current_lr *= 0.3
                optimizer = torch.optim.AdamW(
                    params=params_to_optimize(model),
                    lr=current_lr,
                    weight_decay=5e-4,
                )
                freeze_bn_in_frozen_modules(model)
                print(f"→ Unfroze up to layer3; new LR = {current_lr:g}, WD = 5e-4")
                if args.reset_on_unfreeze:
                    epochs_no_improve = 0
                    print("↻ Reset patience after unfreezing up to layer3.")

            print(f"\nEpoch {epoch}/{args.epochs}")
            print("-" * 30)

            tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, optimizer, device)
            tr_losses.append(tr_loss)
            tr_accs.append(tr_acc)

            metrics = evaluate(model, test_loader, device, criterion)
            val_losses.append(metrics["loss"])
            val_accs.append(metrics["acc"])

            auroc_disp = metrics["auroc"] if metrics["auroc"] == metrics["auroc"] else float("nan")
            print(
                f"Train Loss {tr_loss:.4f} | Train Acc {tr_acc:.4f} || "
                f"Val Loss {metrics['loss']:.4f} | Val Acc {metrics['acc']:.4f} | "
                f"F1 {metrics['f1']:.4f} | AUROC {auroc_disp:.4f}"
            )

            print("\n📊 Classification Report (Val):")
            print(
                classification_report(
                    metrics["y_true"],
                    metrics["y_pred"],
                    target_names=["Class0", "Class1"],
                    zero_division=0,
                )
            )

            # Confusion matrix plot
            cm = np.array(metrics["confusion_matrix"])
            fold_out = out_dir / f"fold_{fold_idx}"
            fold_out.mkdir(parents=True, exist_ok=True)
            plt.figure(figsize=(4, 3))
            plt.imshow(cm, cmap="Blues")
            plt.title(f"Confusion Matrix — Fold {fold_idx} Epoch {epoch}")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.xticks([0, 1], ["0", "1"])
            plt.yticks([0, 1], ["0", "1"])
            for i in range(2):
                for j in range(2):
                    plt.text(j, i, int(cm[i, j]), ha="center", va="center")
            plt.tight_layout()
            plt.savefig(fold_out / f"cm_epoch_{epoch}.png", dpi=160)
            plt.close()

            # Save best model by AUROC, tiebreaker Acc
            cur_auc = metrics["auroc"]
            cur_acc = metrics["acc"]
            if not np.isfinite(cur_auc):
                cur_auc = -np.inf
            strict_better = cur_auc > best_auc
            tie_then_better_acc = np.isclose(cur_auc, best_auc) and (cur_acc > best_acc)

            if strict_better or tie_then_better_acc:
                best_state = {
                    "model": copy.deepcopy(model.state_dict()),
                    "epoch": epoch,
                    "metrics": metrics,
                    "label_map": label_map,
                    "config": {
                        "fold": fold_idx,
                        "model_name": args.model_name,
                        "img_size": args.img_size,
                        "patch_size": args.patch_size,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "initial_lr": args.lr,
                        "final_lr": current_lr,
                        "target_col": args.target_col,
                    },
                }
                torch.save(best_state["model"], fold_out / "best.pt")
                print(
                    f"✅ Saved new best (AUROC {metrics['auroc']:.4f}, Acc {cur_acc:.4f}) "
                    f"→ {fold_out / 'best.pt'}"
                )

                improved_enough = (cur_auc > best_auc + args.min_delta)
                best_auc, best_acc = cur_auc, cur_acc
                best_epoch = epoch
                epochs_no_improve = 0 if improved_enough else (epochs_no_improve + 1)
            else:
                epochs_no_improve += 1

            if (epoch >= args.warmup_epochs) and (epochs_no_improve >= args.patience):
                print(
                    f"⛔ Early stopping on epoch {epoch}: no AUROC improvement ≥ {args.min_delta} "
                    f"for {args.patience} epochs (best at epoch {best_epoch}, AUROC {best_auc:.4f})."
                )
                break

        elapsed = time.time() - since
        print(f"\nFold {fold_idx} training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s")
        print(f"🏆 Best Val AUROC (fold {fold_idx}): {best_auc:.4f} | Acc: {best_acc:.4f}")

        # Curves
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(tr_losses, label="Train Loss")
        plt.plot(val_losses, label="Val Loss")
        plt.title(f"Loss Curve — Fold {fold_idx}")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(tr_accs, label="Train Acc")
        plt.plot(val_accs, label="Val Acc")
        plt.title(f"Accuracy Curve — Fold {fold_idx}")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.tight_layout()
        plt.savefig(fold_out / "curves.png", dpi=160)
        plt.close()

        # Save meta & splits
        if best_state is not None:
            torch.save(best_state, fold_out / "best_meta.pt")

        df_train[["filename", "mob_norm", "target_bin", "y"]].to_csv(
            fold_out / "train_split.csv", index=False
        )
        df_test[["filename", "mob_norm", "target_bin", "y"]].to_csv(
            fold_out / "test_split.csv", index=False
        )

        fold_summaries.append(
            {
                "fold": fold_idx,
                "acc": float(best_acc),
                "auroc": None if (not np.isfinite(best_auc)) else float(best_auc),
            }
        )

    # Save CV summary
    cv_summary = {"folds": fold_summaries, "label_map": label_map}
    with open(out_dir / "cv_summary.json", "w") as f:
        json.dump(cv_summary, f, indent=2)

    print("\n=== Cross-validation complete ===")
    print(pd.DataFrame(fold_summaries))


if __name__ == "__main__":
    main()
