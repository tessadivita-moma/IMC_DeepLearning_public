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
from sklearn.metrics import (
    f1_score, roc_auc_score, confusion_matrix,
    precision_score, recall_score, classification_report
)
from sklearn.utils.class_weight import compute_class_weight

# ==== ARGPARSE ====
def parse_args():
    parser = argparse.ArgumentParser(
        description="IMC 29-channel BioMaskedMixer + ResNet (biologically grouped channels) with CV"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/post_files",
        help="Directory containing IMC arrays and metadata.csv",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="Grade_cis_eq_hg",
        help="Target column name in metadata.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for runs "
             "(default: auto from data_dir + target_col + 'BIOSPLIT')",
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

# ==== CONFIG (using CLI args) ====
DATA_DIR   = args.data_dir
TARGET_COL = args.target_col
MODEL_NAME = args.model_name

META_CSV   = str(Path(DATA_DIR) / "metadata.csv")

if args.output_dir is None:
    OUTPUT_DIR = f"runs_{Path(DATA_DIR).name}_{TARGET_COL}_BIOSPLIT"
else:
    OUTPUT_DIR = args.output_dir

IMG_SIZE   = 1160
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
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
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

# Normalize patient id (group key for patient-level splitting)
def norm_mob(s):
    s = s.astype(str).str.strip()
    s = s.str.extract(r"^(\d+)")[0].fillna("")
    return s.str.lstrip("0").replace("", np.nan)

if "mob_norm" not in df.columns:
    if "mob" not in df.columns:
        raise ValueError("Expected a 'mob' column to derive 'mob_norm' for group split.")
    df["mob_norm"] = norm_mob(df["mob"])

# Encode labels: Low=0, High=1 (binary)
label_map = {"Low": 0, "High": 1}
df["y"] = df["target_bin"].map(label_map).astype(int)
num_classes = 2
print("Label mapping:", label_map, "| counts:", df["y"].value_counts().to_dict())

# ==== DATASET ====
try:
    import tifffile as tiff  # optional, only if you have .tiff stacks
except Exception:
    tiff = None

# ---- BioMaskedMixer (biological grouping 29 → 3) ----
class BioMaskedMixer(nn.Module):
    """
    Mixes C=29 → 3 channels using fixed biological masks (no leakage across groups).
    Each group gets a learnable per-channel weight (conv1x1 with masked weights).
    groups: list of 3 lists of channel indices: [EPI_ids, LYM_ids, MYE_ids].
    """
    def __init__(self, in_ch=29, groups=None, out_names=("EPI","LYM","MYE"),
                 use_bn=True, nonneg=True):
        super().__init__()
        assert groups is not None and len(groups) == 3, "groups must be a list of 3 index lists"
        self.groups = [torch.as_tensor(g, dtype=torch.long) for g in groups]
        self.in_ch = in_ch
        self.out_ch = 3
        self.weight = nn.Parameter(torch.zeros(self.out_ch, in_ch, 1, 1))
        nn.init.normal_(self.weight, std=0.01)
        self.bias = nn.Parameter(torch.zeros(self.out_ch))
        self.bn = nn.BatchNorm2d(self.out_ch) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.nonneg = nonneg

        mask = torch.zeros(self.out_ch, in_ch, 1, 1)
        for o, g in enumerate(self.groups):
            mask[o, g, 0, 0] = 1.0
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        w = self.weight * self.mask
        if self.nonneg:
            w = torch.relu(w)
        y = torch.conv2d(x, w, bias=self.bias, stride=1, padding=0)
        y = self.bn(y)
        return self.act(y)

MARKERS = ['CD14(ND143)','EPCAM(ND144)','CD11B(ND146)','CD16(SM147)','PANCYTOKERATIN(ND148)',
           'XCR1(SM149)','HLAE(EU151)','GZMB(SM152)','TIM3(SM154)','FOXP3(GD155)','CD4(GD156)',
           'HLAC(GD158)','CD68(TB159)','NKG2A(GD160)','NKP46(DY161)','CD8A(DY162)','ZM008LLT1(DY163)',
           'IFGAMMA(DY164)','PD1(HO165)','PDL1(ER166)','CD39(ER167)','KI67(ER168)','CD73(TM169)',
           'CD3(YB170)','GATA3(YB171)','CXCL13(YB172)','CD103(YB173)','CD66B(YB174)','DNA1(IR191)']
IDX = {m:i for i,m in enumerate(MARKERS)}

EPI = [IDX['EPCAM(ND144)'], IDX['PANCYTOKERATIN(ND148)']]
LYM = [IDX['CD3(YB170)'], IDX['CD4(GD156)'], IDX['CD8A(DY162)'], IDX['FOXP3(GD155)'],
       IDX['GZMB(SM152)'], IDX['PD1(HO165)'], IDX['TIM3(SM154)'], IDX['CD103(YB173)'],
       IDX['GATA3(YB171)'], IDX['CXCL13(YB172)'], IDX['NKP46(DY161)'], IDX['NKG2A(GD160)'],
       IDX['IFGAMMA(DY164)']]
MYE = [IDX['CD14(ND143)'], IDX['CD11B(ND146)'], IDX['CD16(SM147)'], IDX['CD68(TB159)'],
       IDX['XCR1(SM149)'], IDX['CD66B(YB174)'], IDX['HLAE(EU151)'], IDX['HLAC(GD158)']]
REG = [IDX['CD39(ER167)'], IDX['CD73(TM169)'], IDX['PDL1(ER166)']]
DNA = [IDX['DNA1(IR191)']]
PROLIF = [IDX['KI67(ER168)']]

# ==== EXTRA CONFIG ====
PATCH_SIZE = 448   # network sees PATCH_SIZE x PATCH_SIZE patches
NUM_WORKERS = 1
PREFETCH = 4

from torch.cuda.amp import autocast, GradScaler
AMP_ENABLED = (torch.cuda.is_available())

# ==== DATASET (pad-to-IMG_SIZE + crop-to-PATCH_SIZE) ====
class IMC29Dataset(Dataset):
    """
    Loads 29-channel IMC stacks, per-image z-score normalizes, pads to IMG_SIZE (never crop underlying),
    then returns either a random PATCH_SIZE crop (train) or center crop (eval).
    """
    def __init__(self, frame, augment=False, target_size=IMG_SIZE,
                 patch_size=PATCH_SIZE, expect_channels=29):
        self.frame = frame.reset_index(drop=True)
        self.augment = augment
        self.target_size = int(target_size)
        self.patch_size = int(patch_size)
        self.expect_channels = int(expect_channels)

    def __len__(self):
        return len(self.frame)

    def _load_array(self, path):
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
            raise ValueError(f"Unsupported file type for 29-ch input: {path}")
        return arr

    @staticmethod
    def _pad_to(x: torch.Tensor, size: int) -> torch.Tensor:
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

        arr = self._load_array(path)  # HWC
        if arr.ndim != 3:
            raise RuntimeError(f"Expected (H,W,C) got {arr.shape} for {path}")

        x = torch.from_numpy(arr).permute(2, 0, 1).float()  # C,H,W
        C, H, W = x.shape
        if C != self.expect_channels:
            raise RuntimeError(f"Expected {self.expect_channels} channels but got {C} for {path}")

        eps = 1e-6
        m = x.mean(dim=(1, 2), keepdim=True)
        s = x.std(dim=(1, 2), keepdim=True).clamp_min(eps)
        x = (x - m) / s

        x = self._pad_to(x, self.target_size)

        if self.augment:
            x = self._random_crop(x, self.patch_size)
            if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[2])   # H flip
            if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[1])   # V flip
        else:
            x = self._center_crop(x, self.patch_size)

        return x, y, row["mob_norm"]

# ==== MODEL FACTORY (BioMaskedMixer + ResNet) ====
class Normalize(nn.Module):
    """Channel-wise (per-image) normalization: (x - mean)/std."""
    def __init__(self, mean, std):
        super().__init__()
        m = torch.as_tensor(mean).view(1, -1, 1, 1)
        s = torch.as_tensor(std).view(1, -1, 1, 1)
        self.register_buffer("mean", m)
        self.register_buffer("std", s)
    def forward(self, x):
        return (x - self.mean) / self.std

def make_model(num_classes, model_name=MODEL_NAME, pretrained=True, in_ch=29):
    if model_name.lower() == "resnet18":
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
    elif model_name.lower() == "resnet50":
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
    else:
        raise ValueError("MODEL_NAME must be 'resnet18' or 'resnet50'")

    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)

    # BioMaskedMixer: 29 → 3 biologically grouped channels
    adapter = BioMaskedMixer(in_ch=in_ch, groups=[EPI, LYM, MYE])
    imagenet_norm = Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225])
    model = nn.Sequential(
        adapter,          # 29xHxW -> 3xHxW (EPI, LYM, MYE)
        imagenet_norm,    # match pretrained stats
        backbone
    )
    return model

def get_backbone(m: nn.Module) -> nn.Module:
    if isinstance(m, nn.Sequential):
        return list(m.children())[-1]
    return m

# ==== FREEZE / UNFREEZE HELPERS ====
def freeze_all_but_head(model):
    backbone = get_backbone(model)
    for p in model.parameters():
        p.requires_grad = False
    for p in backbone.fc.parameters():
        p.requires_grad = True
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            params = list(m.parameters(recurse=False))
            if (not params) or all((not p.requires_grad) for p in params):
                m.eval()

def unfreeze_last_block(model, block_name="layer4"):
    backbone = get_backbone(model)
    for p in model.parameters():
        p.requires_grad = False
    for name, p in backbone.named_parameters():
        if name.startswith(block_name) or name.startswith("fc."):
            p.requires_grad = True
    for name, m in backbone.named_modules():
        if isinstance(m, nn.BatchNorm2d) and not name.startswith(block_name):
            m.eval()

def unfreeze_more(model, up_to="layer3"):
    backbone = get_backbone(model)
    found = False
    for name, p in backbone.named_parameters():
        if name.startswith(up_to):
            found = True
        if found or name.startswith("layer4") or name.startswith("fc."):
            p.requires_grad = True

def params_to_optimize(model):
    return (p for p in model.parameters() if p.requires_grad)

# ==== SPEED-UP: channels-last + AMP + better DataLoader ====
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
out_dir = Path(OUTPUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

pat_series = df["mob_norm"].astype(str)
pat_label = df.groupby(pat_series)["y"].mean().round().astype(int)
uniq_pats = pat_label.index.values
y_pat = pat_label.values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scaler = GradScaler(enabled=AMP_ENABLED)

def run_one_epoch(model, loader, criterion, optimizer=None, device="cuda"):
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
        total_loss += loss.item() * x.size(0)
        total_correct += (pred == y).sum().item()
        total_count += x.size(0)

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)

@torch.no_grad()
def evaluate(model, loader, device="cuda", criterion=None):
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
        total_loss += loss.item() * x.size(0)
        total_count += x.size(0)
        all_y.extend(y.cpu().numpy().tolist())
        all_pred.extend(pred.cpu().numpy().tolist())
        all_prob1.extend(probs.float().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_count, 1)
    y_true = np.array(all_y); y_pred = np.array(all_pred); y_prob = np.array(all_prob1)
    acc = (y_true == y_pred).mean() if len(y_true) else 0.0
    f1  = f1_score(y_true, y_pred, average="binary", pos_label=1) if len(y_true) else 0.0
    try:
        auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
    except ValueError:
        auroc = np.nan
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec  = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred, labels=[0,1]).tolist()

    return {"loss": avg_loss, "acc": acc, "f1": f1, "auroc": auroc,
            "precision": prec, "recall": rec, "confusion_matrix": cm,
            "y_true": y_true, "y_pred": y_pred}

# ==== TRAINING LOOP ====
torch.set_float32_matmul_precision("high")

fold_summaries = []
for fold_idx, (pat_tr, pat_te) in enumerate(skf.split(uniq_pats, y_pat)):
    print(f"\n=== Fold {fold_idx+1}/5 ===")
    train_pats = set(uniq_pats[pat_tr]); test_pats = set(uniq_pats[pat_te])

    df_train = df[df["mob_norm"].astype(str).isin(train_pats)].reset_index(drop=True)
    df_test  = df[df["mob_norm"].astype(str).isin(test_pats)].reset_index(drop=True)

    train_ds = IMC29Dataset(df_train, augment=True,  target_size=IMG_SIZE, patch_size=PATCH_SIZE)
    test_ds  = IMC29Dataset(df_test,  augment=False, target_size=IMG_SIZE, patch_size=PATCH_SIZE)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
        persistent_workers=True, prefetch_factor=PREFETCH
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
        persistent_workers=True, prefetch_factor=PREFETCH
    )

    model = make_model(num_classes, MODEL_NAME, pretrained=True, in_ch=29).to(device)
    model = model.to(memory_format=torch.channels_last)

    cls_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0,1]), y=df_train["y"].values
    )
    print("Class weights (Low, High):", cls_weights)
    weight_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    freeze_all_but_head(model)
    current_lr = LR
    optimizer = torch.optim.AdamW(
        params=params_to_optimize(model), lr=current_lr, weight_decay=1e-4
    )

    best_auc, best_acc = -np.inf, -np.inf
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    tr_losses, tr_accs = [], []
    val_losses, val_accs = [], []

    since = time.time()
    for epoch in range(1, EPOCHS+1):
        if epoch == 4:
            unfreeze_last_block(model, "layer4")
            current_lr *= 0.3
            optimizer = torch.optim.AdamW(
                params=params_to_optimize(model),
                lr=current_lr, weight_decay=5e-4
            )
            freeze_bn_in_frozen_modules(model)
            print(f"→ Unfroze layer4 + head; new LR = {current_lr:g}, WD=5e-4")
        elif epoch == 7:
            unfreeze_more(model, up_to="layer3")
            current_lr *= 0.3
            optimizer = torch.optim.AdamW(
                params=params_to_optimize(model),
                lr=current_lr, weight_decay=5e-4
            )
            freeze_bn_in_frozen_modules(model)
            print(f"→ Unfroze up to layer3; new LR = {current_lr:g}, WD=5e-4")

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 25)

        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, optimizer, device)
        tr_losses.append(tr_loss); tr_accs.append(tr_acc)

        metrics = evaluate(model, test_loader, device, criterion)
        val_losses.append(metrics["loss"]); val_accs.append(metrics["acc"])

        auroc_disp = metrics['auroc'] if metrics['auroc'] == metrics['auroc'] else float('nan')
        print(
            f"Train Loss {tr_loss:.4f} | Train Acc {tr_acc:.4f} || "
            f"Val Loss {metrics['loss']:.4f} | Val Acc {metrics['acc']:.4f} | "
            f"F1 {metrics['f1']:.4f} | AUROC {auroc_disp:.4f}"
        )

        print("\n📊 Classification Report (Val):")
        print(classification_report(
            metrics["y_true"], metrics["y_pred"],
            target_names=["Low", "High"], zero_division=0
        ))

        cm = np.array(metrics["confusion_matrix"])
        plt.figure(figsize=(4, 3))
        plt.imshow(cm, cmap="Blues")
        plt.title(f"Confusion Matrix — Fold {fold_idx} Epoch {epoch}")
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.xticks([0, 1], ["Low", "High"]); plt.yticks([0, 1], ["Low", "High"])
        for i in range(2):
            for j in range(2):
                plt.text(j, i, int(cm[i, j]), ha="center", va="center")
        (out_dir / f"fold_{fold_idx}").mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(out_dir / f"fold_{fold_idx}" / f"cm_epoch_{epoch}.png", dpi=160)
        plt.close()

        cur_auc = metrics["auroc"]; cur_acc = metrics["acc"]
        if not np.isfinite(cur_auc): cur_auc = -np.inf
        strict_better = cur_auc > best_auc
        tie_then_better_acc = np.isclose(cur_auc, best_auc) and (cur_acc > best_acc)
        if strict_better or tie_then_better_acc:
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "metrics": metrics,
                "label_map": {"Low": 0, "High": 1},
                "config": {
                    "fold": fold_idx, "model_name": MODEL_NAME,
                    "img_size": IMG_SIZE, "patch_size": PATCH_SIZE,
                    "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                    "initial_lr": LR, "final_lr": current_lr,
                    "target_col": TARGET_COL
                }
            }
            torch.save(best_state["model"], out_dir / f"fold_{fold_idx}" / "best.pt")
            print(
                f"✅ Saved new best (AUROC {metrics['auroc']:.4f}, Acc {cur_acc:.4f}) "
                f"→ {out_dir / f'fold_{fold_idx}' / 'best.pt'}"
            )

            improved_enough = (cur_auc > best_auc + MIN_DELTA)
            best_auc, best_acc = cur_auc, cur_acc
            best_epoch = epoch
            epochs_no_improve = 0 if improved_enough else (epochs_no_improve + 1)
        else:
            epochs_no_improve += 1

        if RESET_ON_UNFREEZE and (epoch in (4, 7)):
            epochs_no_improve = 0
            print("↻ Reset early-stopping patience due to unfreezing.")

        if (epoch >= WARMUP_EPOCHS) and (epochs_no_improve >= PATIENCE):
            print(
                f"⛔ Early stopping on epoch {epoch}: "
                f"no AUROC improvement ≥ {MIN_DELTA} for {PATIENCE} epochs "
                f"(best at epoch {best_epoch}, AUROC {best_auc:.4f})."
            )
            break

    elapsed = time.time() - since
    print(f"\nFold {fold_idx} training complete in {elapsed//60:.0f}m {elapsed%60:.0f}s")
    print(f"🏆 Best Val AUROC (fold {fold_idx}): {best_auc:.4f} | Acc: {best_acc:.4f}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1); plt.plot(tr_losses, label="Train Loss"); plt.plot(val_losses, label="Val Loss")
    plt.title(f"Loss Curve — Fold {fold_idx}"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(tr_accs, label="Train Acc"); plt.plot(val_accs, label="Val Acc")
    plt.title(f"Accuracy Curve — Fold {fold_idx}"); plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir / f"fold_{fold_idx}" / "curves.png", dpi=160); plt.close()

    fold_dir = out_dir / f"fold_{fold_idx}"; fold_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        torch.save(best_state, fold_dir / "best_meta.pt")
    df_train[["filename","mob_norm","target_bin","y"]].to_csv(fold_dir / "train_split.csv", index=False)
    df_test[["filename","mob_norm","target_bin","y"]].to_csv(fold_dir / "test_split.csv", index=False)

    fold_summaries.append({
        "fold": fold_idx, "acc": float(best_acc),
        "auroc": None if (not np.isfinite(best_auc)) else float(best_auc)
    })

with open(out_dir / "cv_summary.json", "w") as f:
    json.dump({"folds": fold_summaries, "label_map": {"Low":0,"High":1}}, f, indent=2)

print("\n=== Cross-validation complete ===")
print(pd.DataFrame(fold_summaries))
