import sys
import os
import json
import math
import random
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    import optuna
except ImportError:
    optuna = None


# =====================================================
# GLOBAL CONFIG
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PIN_MEMORY = torch.cuda.is_available()

max_n = None
num_epochs = 70
RANDOM_SEED = 65

# =====================================================
# TARGET SETTINGS
# =====================================================
# Predict Formation_Redshift_z50 in log10(x) space.
TARGET_RAW_COL = "Formation_Redshift_z50"
TARGET_COL = "log_Formation_Redshift_z50"
TARGET_LABEL = "log10(Formation_Redshift_z50)"
TARGET_TAG = "z50_log10"

CV_FOLDS = int(os.environ.get("CV_FOLDS", 5))
CV_NUM_EPOCHS = int(os.environ.get("CV_NUM_EPOCHS", num_epochs))

TUNING_NUM_EPOCHS = int(os.environ.get("TUNING_NUM_EPOCHS", 20))
OPTUNA_N_TRIALS = int(os.environ.get("OPTUNA_N_TRIALS", 50))

best_arch_path = "best_optuna_arch_z50_log10.json"
best_params_path = "best_optuna_params_z50_log10.json"
best_sampler_path = "best_optuna_params_z50_log10.json"  # same final file, updated after sampler tuning

AVAILABLE_CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))
AVAILABLE_CPUS = max(1, AVAILABLE_CPUS)

n_workers = int(os.environ.get("DATALOADER_WORKERS", min(8, max(1, AVAILABLE_CPUS - 2))))
n_workers = max(0, min(n_workers, AVAILABLE_CPUS))

print(f"device = {device}", flush=True)
print(f"AVAILABLE_CPUS = {AVAILABLE_CPUS}", flush=True)
print(f"DATALOADER_WORKERS = {n_workers}", flush=True)
print(f"TUNING_NUM_EPOCHS = {TUNING_NUM_EPOCHS}", flush=True)
print(f"OPTUNA_N_TRIALS = {OPTUNA_N_TRIALS}", flush=True)
print(f"TARGET_RAW_COL = {TARGET_RAW_COL}", flush=True)
print(f"TARGET_COL = {TARGET_COL}", flush=True)
print("TARGET_TRANSFORM = log10(x)", flush=True)


# =====================================================
# DATASET PATHS
# =====================================================
data_dir = os.environ.get("TNG_DATA_DIR", "data")
image_path_300 = os.environ.get("TNG300_IMAGE_DIR", os.path.join(data_dir, "300-1"))
image_path_cluster = os.environ.get("TNG_CLUSTER_IMAGE_DIR", os.path.join(data_dir, "cluster"))
label_300 = os.environ.get("TNG300_LABEL_CSV", os.path.join(data_dir, "dataset_300_final_strongest_disturbance.csv"))
label_cluster = os.environ.get("TNG_CLUSTER_LABEL_CSV", os.path.join(data_dir, "dataset_cluster_final_strongest_disturbance.csv"))


g_min = None
g_max = None
meta_mean = None
meta_std = None


# =====================================================
# REPRODUCIBILITY
# =====================================================
def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================
# DATA LOADING HELPERS
# =====================================================
def dataset_name_from_base(base):
    return "tng300" if base == image_path_300 else "tngcluster"


def find_image(base, hid, view):
    candidates = [f"{base}/sim_img_{hid}_{view}_corr.fits"]

    if view == "z":
        candidates += [f"{base}/sim_img_{hid}_corr.fits"]
    if view == "x":
        candidates += [f"{base}/sim_img_{hid}_x_corr.fits"]
    if view == "y":
        candidates += [f"{base}/sim_img_{hid}_y_corr.fits"]

    for p in candidates:
        if p is not None and os.path.exists(p):
            return p
    return None


def is_valid_fits(path: str) -> bool:
    try:
        with fits.open(path, memmap=False, ignore_missing_end=True) as hdul:
            data = hdul[0].data
            if data is None:
                return False
        return True
    except Exception:
        return False


def process_catalog_row(args):
    r_dict, base = args
    dataset_name = dataset_name_from_base(base)

    hid = int(r_dict["GroupID"])
    raw_target = r_dict.get(TARGET_RAW_COL, np.nan)

    # log10(x) is only defined for positive x.
    if pd.isna(raw_target) or not np.isfinite(raw_target) or float(raw_target) <= 0.0:
        return []

    raw_target = float(raw_target)
    target_value = float(np.log10(raw_target))
    global_halo_id = f"{dataset_name}_{hid}"

    local_rows = []
    for view in ["x", "y", "z"]:
        img_p = find_image(base, hid, view)
        if img_p:
            local_rows.append({
                "halo_id": hid,
                "global_halo_id": global_halo_id,
                "view": view,
                TARGET_RAW_COL: raw_target,
                TARGET_COL: target_value,
                "R200c_Mpc": r_dict.get("R200c_Mpc", np.nan),
                "Current_M200c_Msun": r_dict.get("Current_M200c_Msun", np.nan),
                "image_path": img_p,
                "dataset": dataset_name,
            })
    return local_rows


def add_rows_from_df_parallel(df0, base, nproc=n_workers):
    records = df0.to_dict("records")
    if nproc <= 0:
        nested_rows = [process_catalog_row((r, base)) for r in records]
    else:
        with Pool(processes=nproc) as pool:
            nested_rows = pool.map(process_catalog_row, [(r, base) for r in records])

    rows = []
    for item in nested_rows:
        rows.extend(item)
    return rows


def validate_paths_parallel(paths, nproc=None):
    if nproc is None:
        nproc = n_workers
    if nproc <= 0:
        return [is_valid_fits(p) for p in paths]
    with Pool(processes=nproc) as pool:
        valid_flags = pool.map(is_valid_fits, paths)
    return valid_flags


# =====================================================
# SCALING
# =====================================================
def scale_target(x, g_min_val, g_max_val):
    x = x.astype(np.float32)
    denom = g_max_val - g_min_val
    if denom == 0 or not np.isfinite(denom):
        denom = 1.0
    return 2.0 * (x - g_min_val) / denom - 1.0


def unscale_target(x_scaled, g_min_val, g_max_val):
    return (x_scaled + 1.0) * (g_max_val - g_min_val) / 2.0 + g_min_val


def unscale_sigma_target(sigma_scaled, g_min_val, g_max_val):
    return sigma_scaled * (g_max_val - g_min_val) / 2.0


# =====================================================
# AUGMENTATION
# =====================================================
def augment_90(img: torch.Tensor) -> torch.Tensor:
    k = random.randint(0, 3)
    img = torch.rot90(img, k, dims=(-2, -1))
    if random.random() < 0.5:
        img = torch.flip(img, dims=(-1,))
    if random.random() < 0.5:
        img = torch.flip(img, dims=(-2,))
    return img


# =====================================================
# DATASET
# =====================================================
class Images(Dataset):
    def __init__(self, df, mode, random_seed=42, max_n=None):
        self.mode = mode
        np.random.seed(random_seed)

        if max_n is not None and max_n < len(df):
            idx = np.random.choice(np.arange(len(df)), size=max_n, replace=False)
            df = df.iloc[idx].reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)

        g_raw = df[TARGET_COL].values.astype(np.float32)
        g_scaled = scale_target(g_raw, g_min, g_max)

        mask = np.isfinite(g_scaled)
        self.df = df.iloc[np.where(mask)[0]].reset_index(drop=True)
        self.labels = g_scaled[mask][:, None].astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_np = fits.getdata(row["image_path"]).astype(np.float32)
        img_np = np.nan_to_num(img_np, nan=0.0, posinf=0.0, neginf=0.0)

        img_np = np.clip(img_np, a_min=1e-12, a_max=None)
        log_img = np.log10(img_np)

        # Local per-image min-max normalization, same as your latest script.
        img_min, img_max = log_img.min(), log_img.max()
        if img_max > img_min:
            img_np = (log_img - img_min) / (img_max - img_min)
        else:
            img_np = np.zeros_like(log_img)

        img = torch.from_numpy(img_np).float().unsqueeze(0)
        img = F.interpolate(
            img.unsqueeze(0),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        if self.mode == "train":
            img = augment_90(img)

        meta = np.array([
            np.log10(float(row["R200c_Mpc"])),
            np.log10(float(row["Current_M200c_Msun"])),
        ], dtype=np.float32)

        meta = (np.nan_to_num(meta) - meta_mean) / meta_std

        return (
            img,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(meta, dtype=torch.float32),
        )


# =====================================================
# MODEL BLOCKS
# =====================================================
class ResidualBlockA(nn.Module):
    def __init__(self, in_channels, f=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, f, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(f)
        self.act1 = nn.LeakyReLU(0.1)

        self.conv2 = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(f)
        self.act2 = nn.LeakyReLU(0.1)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + x)


class ResidualBlockB(nn.Module):
    def __init__(self, in_channels, f=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, f, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(f)
        self.act1 = nn.LeakyReLU(0.1)

        self.conv2 = nn.Conv2d(f, f, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(f)

        self.skip = nn.Conv2d(in_channels, f, kernel_size=1)
        self.act2 = nn.LeakyReLU(0.1)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + self.skip(x))


# =====================================================
# DYNAMIC ARCHITECTURE
# =====================================================
class ConvNet(nn.Module):
    def __init__(
        self,
        n_meta=2,
        n_classes=2,
        dropout=0.11,
        n_blocks=16,
        total_hidden=128,
        meta_hidden=16,
        fc_depth=1,
        fc_width=32,
    ):
        super().__init__()

        if meta_hidden >= total_hidden:
            raise ValueError("meta_hidden must be smaller than total_hidden")
        if n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        if fc_depth < 1:
            raise ValueError("fc_depth must be >= 1")

        img_hidden = total_hidden - meta_hidden

        self.arch_config = {
            "n_blocks": n_blocks,
            "total_hidden": total_hidden,
            "meta_hidden": meta_hidden,
            "img_hidden": img_hidden,
            "fc_depth": fc_depth,
            "fc_width": fc_width,
        }

        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = nn.LeakyReLU(0.1)

        self.pool1 = nn.AvgPool2d(3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        pattern = self.make_block_pattern(n_blocks)
        blocks = []
        for b in pattern:
            if b == "A":
                blocks.append(ResidualBlockA(64))
            else:
                blocks.append(ResidualBlockB(64))
        self.res_blocks = nn.Sequential(*blocks)

        self.pool2 = nn.AvgPool2d(2, stride=2)

        # 256x256 input -> conv stride 2 -> 128 -> pool stride 2 -> 64 -> pool2 -> 32
        self.fg_img = nn.Linear(64 * 32 * 32, img_hidden)
        self.fg_meta = nn.Linear(n_meta, meta_hidden)

        # Dynamic FC head after image/meta concatenation.
        layers = []
        in_dim = total_hidden
        for _ in range(fc_depth):
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(in_dim, fc_width))
            layers.append(nn.LeakyReLU(0.1))
            in_dim = fc_width

        layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_dim, n_classes))
        self.head = nn.Sequential(*layers)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def make_block_pattern(n_blocks):
        # Preserves your old/deep pattern behavior when n_blocks=16:
        # A A A B A A A B A A A A A B A A
        pattern = []
        for i in range(n_blocks):
            if i in [3, 7, 13]:
                pattern.append("B")
            else:
                pattern.append("A")
        return pattern

    def forward(self, x, meta):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.bn2(self.pool1(x))
        x = self.res_blocks(x)

        x = self.pool2(x)
        x = torch.flatten(x, 1)

        img_feat = self.fg_img(self.dropout(x))
        meta_feat = F.leaky_relu(self.fg_meta(meta), negative_slope=0.1)

        x = torch.cat([img_feat, meta_feat], dim=1)
        x = F.leaky_relu(x, negative_slope=0.1)

        out = self.head(x)

        mean = out[:, 0:1]
        log_var = torch.clamp(out[:, 1:2], min=-6.0, max=2.0)

        return torch.cat([mean, log_var], dim=1)


# =====================================================
# LOSSES
# =====================================================
def tilt_penalized_loss(y_pred, y_true, alpha=1):
    pred = y_pred[:, 0:1]
    base = F.smooth_l1_loss(pred, y_true, reduction="none")
    weights = 1.0 + alpha * torch.abs(y_true)
    mse_part = (weights * base).mean()

    pred_c = pred - pred.mean()
    true_c = y_true - y_true.mean()
    slope = (pred_c * true_c).sum() / (true_c.pow(2).sum() + 1e-8)
    slope_penalty = (slope - 1.0) ** 2

    return mse_part + 0.5 * slope_penalty


def gaussian_nll_logvar(y_pred, y_true):
    mean, log_var = y_pred[:, 0:1], y_pred[:, 1:2]
    var = torch.exp(log_var).clamp(min=1e-6)
    return (
        0.5 * (
            (mean - y_true) ** 2 / var
            + log_var
            + math.log(2.0 * math.pi)
        )
    ).mean()


def combined_loss(y_pred, y_true, l1_w=1.5):
    return gaussian_nll_logvar(y_pred, y_true) + l1_w * F.smooth_l1_loss(y_pred[:, 0:1], y_true)


loss_function = combined_loss


# =====================================================
# DATALOADER / SAMPLER
# =====================================================
def make_loader_kwargs():
    loader_kwargs = dict(
        num_workers=n_workers,
        pin_memory=USE_PIN_MEMORY,
    )
    if n_workers > 0:
        loader_kwargs.update(
            persistent_workers=False,
            prefetch_factor=1,
        )
    return loader_kwargs


def build_sampler(train_dataset, sampler_bins, sampler_alpha):
    g_train_vals = train_dataset.labels[:, 0]

    counts, bins = np.histogram(g_train_vals, bins=sampler_bins)
    bin_indices = np.digitize(g_train_vals, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(counts) - 1)

    bin_weights = 1.0 / ((counts + 1.0) ** sampler_alpha)
    sample_weights = bin_weights[bin_indices]
    sampler_weights = torch.DoubleTensor(sample_weights)

    return WeightedRandomSampler(
        sampler_weights,
        num_samples=len(sampler_weights),
        replacement=True,
    )


# =====================================================
# HYPERPARAMETERS
# =====================================================
def default_arch_params():
    # Default = your old/deep, image-heavy head:
    # n_blocks=16 and 112 image + 16 meta = total 128.
    return {
        "n_blocks": 16,
        "total_hidden": 128,
        "meta_hidden": 16,
        "fc_depth": 1,
        "fc_width": 32,
    }


def default_training_params():
    return {
        "lr": 1.15e-05,
        "dropout": 0.11,
        "weight_decay": 0.00086,
        "sampler_alpha": 1.0,
        "sampler_bins": 20,
        "batch_size": 16,
    }


def load_arch_params_or_default():
    hparams = default_arch_params()
    if os.path.exists(best_arch_path):
        with open(best_arch_path, "r") as f:
            best_arch = json.load(f)
        hparams.update(best_arch)
        print(f"Loaded best architecture params from {best_arch_path}")
    else:
        print("No architecture params found. Using default 16-block image-heavy architecture.")
    return hparams


def load_best_params_or_default():
    hparams = {}
    hparams.update(default_training_params())
    hparams.update(load_arch_params_or_default())

    if os.path.exists(best_params_path):
        with open(best_params_path, "r") as f:
            best_params = json.load(f)
        hparams.update(best_params)
        print(f"Loaded best training params from {best_params_path}")
    else:
        print("No full training params found. Using defaults + best/default architecture.")

    return hparams


def make_model_from_hparams(hparams):
    return ConvNet(
        n_meta=2,
        n_classes=2,
        dropout=hparams.get("dropout", 0.11),
        n_blocks=hparams.get("n_blocks", 16),
        total_hidden=hparams.get("total_hidden", 128),
        meta_hidden=hparams.get("meta_hidden", 16),
        fc_depth=hparams.get("fc_depth", 1),
        fc_width=hparams.get("fc_width", 32),
    ).to(device)


# =====================================================
# TRAIN / EVALUATE CORE
# =====================================================
def train_epoch(model, train_loader, optimizer, epoch, device):
    model.train()
    losses = []

    for data, target, meta in train_loader:
        data, target, meta = data.to(device), target.to(device), meta.to(device)

        optimizer.zero_grad()
        loss = loss_function(model(data, meta), target)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


def evaluate(model, loader, verbose=True, device=device, return_predictions=False):
    model.eval()
    losses, preds, sigmas, targets = [], [], [], []

    with torch.no_grad():
        for data, target, meta in loader:
            data, target, meta = data.to(device), target.to(device), meta.to(device)

            y_pred = model(data, meta)
            losses.append(loss_function(y_pred, target).item())
            preds.append(y_pred[:, 0:1].cpu().numpy())
            sigmas.append(torch.exp(0.5 * y_pred[:, 1:2]).cpu().numpy())
            targets.append(target.cpu().numpy())

    avg_loss = float(np.mean(losses))
    if verbose:
        print(f"Evaluation Loss: {avg_loss:.6f}")

    if return_predictions:
        return avg_loss, np.vstack(preds), np.vstack(sigmas), np.vstack(targets)
    return avg_loss


def train(model, train_loader, val_loader, hparams, num_epochs, device,early_stopping_patience=10, min_delta=1e-4,):

    optimizer = optim.Adam(
        model.parameters(),
        lr=hparams["lr"],
        weight_decay=hparams["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=3)

    best_val = np.inf
    patience_reference = np.inf
    patience_counter = 0
    t_losses, v_losses = [], []

    def create_ckpt(state_dict):
        return {
            "state_dict": state_dict,
            "g_min": g_min,
            "g_max": g_max,
            "target_scaling": "minmax_minus1_1",
            "meta_mean": meta_mean,
            "meta_std": meta_std,
            "hparams": hparams,
            "target_name": TARGET_RAW_COL,
            "target_transform": "log10",
            "target_col": TARGET_COL,
        }

    for epoch in range(1, num_epochs + 1):
        t_loss = train_epoch(model, train_loader, optimizer, epoch, device)
        v_loss = evaluate(model, val_loader, device=device)

        t_losses.append(t_loss)
        v_losses.append(v_loss)
        scheduler.step(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            torch.save(create_ckpt(model.state_dict()), "best_model_z50_log10.pt")
            print(f"*** New best model saved! (Val Loss: {best_val:.6f}) ***")

        if v_loss < patience_reference - min_delta:
            patience_reference = v_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print(
                f"No validation improvement for "
                f"{patience_counter}/{early_stopping_patience} epochs."
            )

        torch.save(create_ckpt(model.state_dict()), "latest_model_z50_log10.pt")
        print(f"Epoch {epoch} | Train: {t_loss:.4f} | Val: {v_loss:.4f}")
        
        
        if patience_counter >= early_stopping_patience:
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best validation loss: {best_val:.6f}"
            )
            break

    pd.DataFrame({
        "epoch": np.arange(1, len(t_losses) + 1),
        "train_loss": t_losses,
        "val_loss": v_losses,
    }).to_csv("loss_history_z50_log10.csv", index=False)

    save_loss_curve(t_losses, v_losses, "loss_curve_z50_log10.png")
    return t_losses, v_losses


# =====================================================
# OPTUNA OBJECTIVES
# =====================================================
def require_optuna():
    if optuna is None:
        raise ImportError("Optuna is not installed in this environment.")


def objective_architecture(trial, train_dataset, val_dataset):
    # Fixed training parameters here. Architecture only.
    base_train = default_training_params()

    n_blocks = trial.suggest_categorical("n_blocks", [8, 12, 16])
    total_hidden = trial.suggest_categorical("total_hidden", [128, 256, 512])
    meta_hidden = trial.suggest_categorical("meta_hidden", [16, 32, 64])
    fc_depth = trial.suggest_categorical("fc_depth", [1, 2])
    fc_width = trial.suggest_categorical("fc_width", [32, 64])

    if meta_hidden >= total_hidden:
        raise optuna.exceptions.TrialPruned()

    hparams = {}
    hparams.update(base_train)
    hparams.update({
        "n_blocks": n_blocks,
        "total_hidden": total_hidden,
        "meta_hidden": meta_hidden,
        "fc_depth": fc_depth,
        "fc_width": fc_width,
    })

    train_sampler = build_sampler(
        train_dataset,
        sampler_bins=hparams["sampler_bins"],
        sampler_alpha=hparams["sampler_alpha"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=hparams["batch_size"],
        sampler=train_sampler,
        **make_loader_kwargs(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=hparams["batch_size"],
        shuffle=False,
        **make_loader_kwargs(),
    )

    model = make_model_from_hparams(hparams)
    optimizer = optim.Adam(
        model.parameters(),
        lr=hparams["lr"],
        weight_decay=hparams["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=3)

    best_val_loss = np.inf
    print(f"Trial {trial.number} ARCH hparams: {hparams}", flush=True)

    for epoch in range(1, TUNING_NUM_EPOCHS + 1):
        _ = train_epoch(model, train_loader, optimizer, epoch, device)
        val_loss = evaluate(model, val_loader, verbose=False, device=device)
        scheduler.step(val_loss)
        best_val_loss = min(best_val_loss, val_loss)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_loss


def objective_dynamics(trial, train_dataset, val_dataset):
    # Fixed architecture here. Training dynamics only.
    arch = load_arch_params_or_default()

    lr = trial.suggest_float("lr", 1e-5, 3e-4, log=True)
    dropout_rate = trial.suggest_float("dropout", 0.05, 0.35)
    weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-4, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    hparams = {}
    hparams.update(default_training_params())
    hparams.update(arch)
    hparams.update({
        "lr": lr,
        "dropout": dropout_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "sampler_alpha": 0.4,
        "sampler_bins": 30,
    })

    train_sampler = build_sampler(
        train_dataset,
        sampler_bins=hparams["sampler_bins"],
        sampler_alpha=hparams["sampler_alpha"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        **make_loader_kwargs(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **make_loader_kwargs(),
    )

    model = make_model_from_hparams(hparams)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=3)

    best_val_loss = np.inf
    print(f"Trial {trial.number} DYNAMICS hparams: {hparams}", flush=True)

    for epoch in range(1, TUNING_NUM_EPOCHS + 1):
        _ = train_epoch(model, train_loader, optimizer, epoch, device)
        val_loss = evaluate(model, val_loader, verbose=False, device=device)
        scheduler.step(val_loss)
        best_val_loss = min(best_val_loss, val_loss)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_loss


def objective_sampler(trial, train_dataset, val_dataset):
    # Fixed architecture + dynamics here. Sampler only.
    base_hparams = load_best_params_or_default()

    sampler_alpha = trial.suggest_float("sampler_alpha", 0.0, 1.0)
    sampler_bins = trial.suggest_int("sampler_bins", 10, 50)

    hparams = dict(base_hparams)
    hparams["sampler_alpha"] = sampler_alpha
    hparams["sampler_bins"] = sampler_bins

    train_sampler = build_sampler(
        train_dataset,
        sampler_bins=sampler_bins,
        sampler_alpha=sampler_alpha,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=hparams["batch_size"],
        sampler=train_sampler,
        **make_loader_kwargs(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=hparams["batch_size"],
        shuffle=False,
        **make_loader_kwargs(),
    )

    model = make_model_from_hparams(hparams)
    optimizer = optim.Adam(
        model.parameters(),
        lr=hparams["lr"],
        weight_decay=hparams["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=3)

    best_val_loss = np.inf
    print(f"Trial {trial.number} SAMPLER hparams: {hparams}", flush=True)

    for epoch in range(1, TUNING_NUM_EPOCHS + 1):
        _ = train_epoch(model, train_loader, optimizer, epoch, device)
        val_loss = evaluate(model, val_loader, verbose=False, device=device)
        scheduler.step(val_loss)
        best_val_loss = min(best_val_loss, val_loss)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_loss


# =====================================================
# PLOTS / METRICS
# =====================================================
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def mae_score(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse_score(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def save_loss_curve(train_losses, val_losses, out_png):
    epochs = np.arange(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train loss")
    plt.plot(epochs, val_losses, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_true_pred_with_residuals(
    t_vals,
    p_vals,
    sig_vals,
    color_vals,
    color_label,
    title,
    out_png,
    x_label="True log10(Formation_Redshift_z50)",
    y_label="Predicted log10(Formation_Redshift_z50)",
):
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(7, 10),
        gridspec_kw={"height_ratios": [2, 1]},
    )

    valid = (
        np.isfinite(t_vals)
        & np.isfinite(p_vals)
        & np.isfinite(sig_vals)
        & np.isfinite(color_vals)
    )

    t_vals = t_vals[valid]
    p_vals = p_vals[valid]
    sig_vals = sig_vals[valid]
    color_vals = color_vals[valid]

    if len(t_vals) == 0:
        print(f"Skipping {out_png}: no finite plotting values.")
        return

    ax1.errorbar(
        t_vals,
        p_vals,
        yerr=sig_vals,
        fmt="none",
        ecolor="gray",
        alpha=0.3,
        zorder=1,
    )

    sc1 = ax1.scatter(
        t_vals,
        p_vals,
        s=18,
        c=color_vals,
        cmap="viridis",
        alpha=0.85,
        zorder=2,
    )

    lo = min(t_vals.min(), p_vals.min())
    hi = max(t_vals.max(), p_vals.max())
    ax1.plot([lo, hi], [lo, hi], "r--")

    ax1.set_title(
        f"{title}\n"
        f"R2: {r2_score(t_vals, p_vals):.3f} | "
        f"MAE: {mae_score(t_vals, p_vals):.3f} | "
        f"RMSE: {rmse_score(t_vals, p_vals):.3f}"
    )
    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)

    cbar = plt.colorbar(sc1, ax=ax1)
    cbar.set_label(color_label)

    residuals = p_vals - t_vals
    ax2.scatter(
        t_vals,
        residuals,
        s=18,
        c=color_vals,
        cmap="viridis",
        alpha=0.65,
    )
    ax2.axhline(0, color="black", linestyle="--")
    ax2.set_xlabel(x_label)
    ax2.set_ylabel("Residual")

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_lin_ratio_error(t_lin, p_lin, color_vals, color_label, title, out_png):
    valid = (
        np.isfinite(t_lin)
        & np.isfinite(p_lin)
        & np.isfinite(color_vals)
        & (t_lin > 0)
        & (p_lin > 0)
    )

    t_lin = t_lin[valid]
    p_lin = p_lin[valid]
    color_vals = color_vals[valid]

    if len(t_lin) == 0:
        print(f"Skipping {out_png}: no positive finite values.")
        return

    t_log10 = np.log10(t_lin)
    p_log10 = np.log10(p_lin)

    plt.figure(figsize=(7, 5))
    sc = plt.scatter(
        t_log10,
        p_log10 - t_log10,
        s=15,
        c=color_vals,
        cmap="viridis",
        alpha=0.7,
    )

    plt.axhline(0, color="black", linestyle="--")
    plt.axhline(0.301, color="red", linestyle=":")
    plt.axhline(-0.301, color="red", linestyle=":")
    plt.xlabel("True log10(Formation_Redshift_z50)")
    plt.ylabel("log10(pred / true)")
    plt.title(title)

    cbar = plt.colorbar(sc)
    cbar.set_label(color_label)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def aggregate_per_halo(group_ids, t_vals, p_vals, s_vals):
    df_tmp = pd.DataFrame({
        "global_halo_id": group_ids,
        "t": t_vals,
        "p": p_vals,
        "s": s_vals,
    })
    g = df_tmp.groupby("global_halo_id", sort=False)
    return (
        g["t"].first().values,
        g["p"].mean().values,
        g["s"].mean().values,
        g.size().index.values,
    )


def fit_linear_calibration(y_true, y_pred):
    a, b = np.polyfit(y_pred, y_true, deg=1)
    return float(a), float(b)


def apply_linear_calibration(y_pred, a, b):
    return a * y_pred + b


# =====================================================
# CROSS-VALIDATION
# =====================================================
def set_fold_scaling_from_train_df(train_part_df):
    global g_min, g_max, meta_mean, meta_std

    m_cols = ["log_R200c_Mpc", "log_Current_M200c_Msun"]

    meta_mean = train_part_df[m_cols].mean().values.astype(np.float32)
    meta_std = train_part_df[m_cols].std().values.astype(np.float32)
    meta_std = np.where(meta_std == 0, 1.0, meta_std).astype(np.float32)

    g_train_raw = train_part_df[TARGET_COL].values.astype(np.float32)
    g_min = float(np.min(g_train_raw))
    g_max = float(np.max(g_train_raw))
    if g_max == g_min:
        g_max = g_min + 1.0


def make_halo_folds(halo_ids, n_splits, seed):
    halo_ids = np.array(halo_ids)
    rng = np.random.default_rng(seed)
    shuffled = halo_ids.copy()
    rng.shuffle(shuffled)
    return np.array_split(shuffled, n_splits)


def train_cv_model(model, train_loader, val_loader, hparams, cv_epochs, device, best_path, latest_path, prefix=""):
    optimizer = optim.Adam(
        model.parameters(),
        lr=hparams["lr"],
        weight_decay=hparams["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=3)

    best_val = np.inf
    t_losses, v_losses = [], []

    def create_ckpt(state_dict):
        return {
            "state_dict": state_dict,
            "g_min": g_min,
            "g_max": g_max,
            "target_scaling": "minmax_minus1_1",
            "meta_mean": meta_mean,
            "meta_std": meta_std,
            "hparams": hparams,
            "target_name": TARGET_RAW_COL,
            "target_transform": "log10",
            "target_col": TARGET_COL,
            "cv_checkpoint": True,
        }

    for epoch in range(1, cv_epochs + 1):
        t_loss = train_epoch(model, train_loader, optimizer, epoch, device)
        v_loss = evaluate(model, val_loader, device=device)

        t_losses.append(t_loss)
        v_losses.append(v_loss)
        scheduler.step(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            torch.save(create_ckpt(model.state_dict()), best_path)
            print(f"{prefix}*** New best CV model saved to {best_path}! (Val Loss: {best_val:.6f}) ***")

        torch.save(create_ckpt(model.state_dict()), latest_path)
        print(f"{prefix}Epoch {epoch} | Train: {t_loss:.4f} | Val: {v_loss:.4f}")

    return t_losses, v_losses, best_val


def evaluate_cv_checkpoint(ckpt_path, df_split, out_prefix, hparams_fallback=None):
    global g_min, g_max, meta_mean, meta_std

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hparams = ckpt.get("hparams", hparams_fallback if hparams_fallback is not None else load_best_params_or_default())

    g_min = ckpt["g_min"]
    g_max = ckpt["g_max"]
    meta_mean = ckpt["meta_mean"]
    meta_std = ckpt["meta_std"]

    model = make_model_from_hparams(hparams)
    model.load_state_dict(ckpt["state_dict"])

    loader = DataLoader(
        Images(df_split, "test"),
        batch_size=64,
        shuffle=False,
        **make_loader_kwargs(),
    )

    _, p_s, s_s, t_s = evaluate(model, loader, return_predictions=True, device=device)

    t_log = unscale_target(t_s[:, 0], g_min, g_max)
    p_log = unscale_target(p_s[:, 0], g_min, g_max)
    sig_log = unscale_sigma_target(s_s[:, 0], g_min, g_max)

    group_ids = loader.dataset.df["global_halo_id"].values
    halo_ids = loader.dataset.df["halo_id"].values
    log_m200c = np.log10(loader.dataset.df["Current_M200c_Msun"].values.astype(float))

    r2 = r2_score(t_log, p_log)
    mae = mae_score(t_log, p_log)
    rmse = rmse_score(t_log, p_log)

    pd.DataFrame({
        "global_halo_id": group_ids,
        "halo_id": halo_ids,
        "dataset": loader.dataset.df["dataset"].values,
        "view": loader.dataset.df["view"].values,
        "true_log10_z50": t_log,
        "pred_log10_z50_raw": p_log,
        "sigma_log10_z50_raw": sig_log,
        "true_z50_linear": np.power(10.0, t_log),
        "pred_z50_linear_raw": np.power(10.0, p_log),
        "log_Current_M200c_Msun": log_m200c,
    }).to_csv(f"{out_prefix}_eval_table.csv", index=False)

    plot_true_pred_with_residuals(
        t_log,
        p_log,
        sig_log,
        log_m200c,
        r"$\log_{10}(M_{200c}/M_\odot)$",
        f"{out_prefix} Log Space Raw",
        f"{out_prefix}_true_pred_residuals.png",
        x_label="True log10(Formation_Redshift_z50)",
        y_label="Predicted log10(Formation_Redshift_z50)",
    )

    plot_lin_ratio_error(
        t_log,
        p_log,
        log_m200c,
        r"$\log_{10}(M_{200c}/M_\odot)$",
        f"{out_prefix} Log Residual Raw",
        f"{out_prefix}_logratio_raw.png",
    )

    return {
        "checkpoint": ckpt_path,
        "n_rows": len(df_split),
        "n_halos": df_split["global_halo_id"].nunique(),
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
    }


def run_cross_validation(df, train_df, val_df, test_df):
    print("Starting cross-validation mode.")
    print(f"CV_FOLDS={CV_FOLDS}, CV_NUM_EPOCHS={CV_NUM_EPOCHS}")
    print("Using fixed best/default hyperparameters, not re-tuning inside folds.")

    hparams = load_best_params_or_default()
    print("Final CV hparams:")
    print(json.dumps(hparams, indent=2))

    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    trainval_halos = trainval_df["global_halo_id"].unique()
    folds = make_halo_folds(trainval_halos, CV_FOLDS, RANDOM_SEED)

    cv_rows = []

    for fold_idx, val_halos in enumerate(folds, start=1):
        print(f"\n================ CV FOLD {fold_idx}/{CV_FOLDS} ================")

        val_halos = set(val_halos.tolist())
        fold_train_df = trainval_df[~trainval_df["global_halo_id"].isin(val_halos)].reset_index(drop=True)
        fold_val_df = trainval_df[trainval_df["global_halo_id"].isin(val_halos)].reset_index(drop=True)

        set_fold_scaling_from_train_df(fold_train_df)

        fold_train_dataset = Images(fold_train_df, "train")
        fold_val_dataset = Images(fold_val_df, "test")

        fold_sampler = build_sampler(
            fold_train_dataset,
            sampler_bins=hparams["sampler_bins"],
            sampler_alpha=hparams["sampler_alpha"],
        )

        fold_train_loader = DataLoader(
            fold_train_dataset,
            batch_size=hparams["batch_size"],
            sampler=fold_sampler,
            **make_loader_kwargs(),
        )
        fold_val_loader = DataLoader(
            fold_val_dataset,
            batch_size=hparams["batch_size"],
            shuffle=False,
            **make_loader_kwargs(),
        )

        set_seed(RANDOM_SEED + fold_idx)
        model = make_model_from_hparams(hparams)

        best_path = f"best_model_cv_fold{fold_idx}_z50_log10.pt"
        latest_path = f"latest_model_cv_fold{fold_idx}_z50_log10.pt"

        t_losses, v_losses, best_val = train_cv_model(
            model,
            fold_train_loader,
            fold_val_loader,
            hparams,
            CV_NUM_EPOCHS,
            device,
            best_path=best_path,
            latest_path=latest_path,
            prefix=f"[Fold {fold_idx}] ",
        )

        save_loss_curve(t_losses, v_losses, f"loss_curve_cv_fold{fold_idx}_z50_log10.png")

        metrics = evaluate_cv_checkpoint(
            best_path,
            fold_val_df,
            out_prefix=f"cv_fold{fold_idx}_val_z50_log10",
            hparams_fallback=hparams,
        )
        metrics["fold"] = fold_idx
        metrics["best_val_loss"] = best_val
        cv_rows.append(metrics)

        print(
            f"FOLD {fold_idx} | "
            f"best_val_loss={best_val:.6f} | "
            f"R2={metrics['r2']:.4f} | "
            f"MAE={metrics['mae']:.4f} | "
            f"RMSE={metrics['rmse']:.4f}"
        )

    cv_df = pd.DataFrame(cv_rows)
    cv_df = cv_df[["fold", "checkpoint", "best_val_loss", "r2", "mae", "rmse", "n_halos", "n_rows"]]
    cv_df.to_csv("cross_validation_results_z50_log10.csv", index=False)

    print("\n================ CROSS-VALIDATION SUMMARY ================")
    print(cv_df[["fold", "best_val_loss", "r2", "mae", "rmse", "n_halos", "n_rows"]])
    print(f"Mean R2:   {cv_df['r2'].mean():.4f} +/- {cv_df['r2'].std(ddof=1):.4f}")
    print(f"Mean MAE:  {cv_df['mae'].mean():.4f} +/- {cv_df['mae'].std(ddof=1):.4f}")
    print(f"Mean RMSE: {cv_df['rmse'].mean():.4f} +/- {cv_df['rmse'].std(ddof=1):.4f}")
    print("Saved cross_validation_results_z50_log10.csv")


# =====================================================
# DATA PREPARATION
# =====================================================
def prepare_data():
    global g_min, g_max, meta_mean, meta_std

    for directory in (image_path_300, image_path_cluster):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Missing image directory: {directory}. See README for input paths.")
    df0_300 = pd.read_csv(label_300)
    df0_cl = pd.read_csv(label_cluster)
    rows = (
        add_rows_from_df_parallel(df0_300, image_path_300)
        + add_rows_from_df_parallel(df0_cl, image_path_cluster)
    )
    df = pd.DataFrame(rows)

    if len(df) == 0:
        raise RuntimeError("No rows found. Check paths, label columns, and image names.")

    valid = validate_paths_parallel(df["image_path"].tolist())
    df = df[np.array(valid)].reset_index(drop=True)
    df = df[np.isfinite(df[TARGET_COL])].reset_index(drop=True)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[
        "global_halo_id",
        TARGET_COL,
        "R200c_Mpc",
        "Current_M200c_Msun",
        "image_path",
    ]).reset_index(drop=True)

    # Metadata columns, computed before splitting diagnostics/scaling.
    df["log_R200c_Mpc"] = np.log10(df["R200c_Mpc"].astype(float))
    df["log_Current_M200c_Msun"] = np.log10(df["Current_M200c_Msun"].astype(float))
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["log_R200c_Mpc", "log_Current_M200c_Msun"]).reset_index(drop=True)

    unique_halos = df["global_halo_id"].unique()
    print(f"Usable clusters after preprocessing: {len(unique_halos)}")
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(unique_halos)

    n_train = int(len(unique_halos) * 0.70)
    n_val = int(len(unique_halos) * 0.15)

    halo_split = {}
    for i, ghid in enumerate(unique_halos):
        if i < n_train:
            halo_split[ghid] = "train"
        elif i < n_train + n_val:
            halo_split[ghid] = "val"
        else:
            halo_split[ghid] = "test"

    df["split"] = df["global_halo_id"].map(halo_split)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    m_cols = ["log_R200c_Mpc", "log_Current_M200c_Msun"]
    meta_mean = train_df[m_cols].mean().values.astype(np.float32)
    meta_std = train_df[m_cols].std().values.astype(np.float32)
    meta_std = np.where(meta_std == 0, 1.0, meta_std).astype(np.float32)

    g_train_raw = train_df[TARGET_COL].values.astype(np.float32)
    g_min = float(np.min(g_train_raw))
    g_max = float(np.max(g_train_raw))
    if g_max == g_min:
        g_max = g_min + 1.0

    print("\n================ SPLIT DIAGNOSTICS ================")
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n{name}")
        print("n rows:", len(d))
        print("n halos:", d["global_halo_id"].nunique())
        print("dataset halo counts:")
        print(d.groupby("dataset")["global_halo_id"].nunique())
    print("===================================================\n")

    return df, train_df, val_df, test_df


# =====================================================
# EVAL MODE
# =====================================================
def run_eval(train_df, val_df, test_df, ckpt_path="best_model_z50_log10.pt", calibration_mode="none"):
    global g_min, g_max, meta_mean, meta_std

    if calibration_mode not in ["val", "none"]:
        raise ValueError("Calibration mode must be one of: val, none")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hparams = ckpt.get("hparams", load_best_params_or_default())

    model = make_model_from_hparams(hparams)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    g_min = ckpt["g_min"]
    g_max = ckpt["g_max"]
    meta_mean = ckpt["meta_mean"]
    meta_std = ckpt["meta_std"]

    if calibration_mode == "val":
        val_loader_for_cal = DataLoader(
            Images(val_df, "test"),
            batch_size=64,
            shuffle=False,
            **make_loader_kwargs(),
        )
        _, val_p_s, _val_s_s, val_t_s = evaluate(model, val_loader_for_cal, return_predictions=True)
        val_t_log = unscale_target(val_t_s[:, 0], g_min, g_max)
        val_p_log = unscale_target(val_p_s[:, 0], g_min, g_max)
        cal_a, cal_b = fit_linear_calibration(val_t_log, val_p_log)

        print("Linear calibration fitted on val set:")
        print(f"  calibrated_pred = {cal_a:.4f} * pred + {cal_b:.4f}")
        print(f"  VAL raw R2: {r2_score(val_t_log, val_p_log):.4f}")
        print(f"  VAL calibrated R2: {r2_score(val_t_log, apply_linear_calibration(val_p_log, cal_a, cal_b)):.4f}")
    else:
        cal_a, cal_b = 1.0, 0.0
        print("Calibration disabled.")

    for split_name, df_split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        loader = DataLoader(
            Images(df_split, "test"),
            batch_size=64,
            shuffle=False,
            **make_loader_kwargs(),
        )
        _, p_s, s_s, t_s = evaluate(model, loader, return_predictions=True)

        t_log = unscale_target(t_s[:, 0], g_min, g_max)
        p_log_raw = unscale_target(p_s[:, 0], g_min, g_max)
        sig_log_raw = unscale_sigma_target(s_s[:, 0], g_min, g_max)

        p_log_cal = apply_linear_calibration(p_log_raw, cal_a, cal_b)
        sig_log_cal = np.abs(cal_a) * sig_log_raw

        group_ids = loader.dataset.df["global_halo_id"].values
        halo_ids = loader.dataset.df["halo_id"].values
        log_m200c = np.log10(loader.dataset.df["Current_M200c_Msun"].values.astype(float))

        raw_r2 = r2_score(t_log, p_log_raw)
        raw_mae = mae_score(t_log, p_log_raw)
        raw_rmse = rmse_score(t_log, p_log_raw)

        cal_r2 = r2_score(t_log, p_log_cal)
        cal_mae = mae_score(t_log, p_log_cal)
        cal_rmse = rmse_score(t_log, p_log_cal)

        coverage_1sigma = np.mean(np.abs(t_log - p_log_raw) <= sig_log_raw)
        coverage_2sigma = np.mean(np.abs(t_log - p_log_raw) <= 2.0 * sig_log_raw)

        print(
            f"{split_name.upper()} | "
            f"Raw R2: {raw_r2:.4f}, Raw MAE: {raw_mae:.4f}, Raw RMSE: {raw_rmse:.4f} | "
            f"Cal R2: {cal_r2:.4f}, Cal MAE: {cal_mae:.4f}, Cal RMSE: {cal_rmse:.4f} | "
            f"1sigma coverage: {coverage_1sigma:.3f}, "
            f"2sigma coverage: {coverage_2sigma:.3f}"
        )

        pd.DataFrame({
            "global_halo_id": group_ids,
            "halo_id": halo_ids,
            "dataset": loader.dataset.df["dataset"].values,
            "view": loader.dataset.df["view"].values,
            "true_log10_z50": t_log,
            "pred_log10_z50_raw": p_log_raw,
            "pred_log10_z50_cal": p_log_cal,
            "sigma_log10_z50_raw": sig_log_raw,
            "sigma_log10_z50_cal": sig_log_cal,
            "true_z50_linear": np.power(10.0, t_log),
            "pred_z50_linear_raw": np.power(10.0, p_log_raw),
            "pred_z50_linear_cal": np.power(10.0, p_log_cal),
            "log_Current_M200c_Msun": log_m200c,
        }).to_csv(f"eval_table_{split_name}_{calibration_mode}_cal_z50_log10.csv", index=False)

        plot_true_pred_with_residuals(
            t_log,
            p_log_raw,
            sig_log_raw,
            log_m200c,
            r"$\log_{10}(M_{200c}/M_\odot)$",
            f"{split_name.upper()} Log Space Raw",
            f"eval_{split_name}_log_raw_z50_log10.png",
        )

        plot_true_pred_with_residuals(
            t_log,
            p_log_cal,
            sig_log_cal,
            log_m200c,
            r"$\log_{10}(M_{200c}/M_\odot)$",
            f"{split_name.upper()} Log Space {calibration_mode.upper()} Calibrated",
            f"eval_{split_name}_log_{calibration_mode}_calibrated_z50_log10.png",
        )

        plot_lin_ratio_error(
            t_log,
            p_log_raw,
            log_m200c,
            r"$\log_{10}(M_{200c}/M_\odot)$",
            f"{split_name.upper()} Log Residual Raw",
            f"eval_logratio_{split_name}_raw_z50_log10.png",
        )

        # Halo averaged raw predictions.
        t_h, p_h, s_h, ghids = aggregate_per_halo(group_ids, t_log, p_log_raw, sig_log_raw)
        halo_mass = pd.DataFrame({
            "global_halo_id": group_ids,
            "log_m200c": log_m200c,
        }).groupby("global_halo_id", sort=False)["log_m200c"].first().values

        plot_true_pred_with_residuals(
            t_h,
            p_h,
            s_h,
            halo_mass,
            r"$\log_{10}(M_{200c}/M_\odot)$",
            f"{split_name.upper()} Halo-Averaged Log Space Raw",
            f"eval_{split_name}_halo_log_raw_z50_log10.png",
        )


# =====================================================
# MAIN
# =====================================================
def main():
    set_seed(RANDOM_SEED)

    df, train_df, val_df, test_df = prepare_data()

    train_dataset = Images(train_df, "train", max_n=max_n)
    val_dataset = Images(val_df, "test", max_n=max_n)
    _test_dataset = Images(test_df, "test", max_n=max_n)

    if len(sys.argv) == 1:
        print("Starting regular training with best/default params...")
        hparams = load_best_params_or_default()
        print("Training hparams:")
        print(json.dumps(hparams, indent=2))

        train_sampler = build_sampler(
            train_dataset,
            sampler_bins=hparams["sampler_bins"],
            sampler_alpha=hparams["sampler_alpha"],
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=hparams["batch_size"],
            sampler=train_sampler,
            **make_loader_kwargs(),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=hparams["batch_size"],
            shuffle=False,
            **make_loader_kwargs(),
        )

        model = make_model_from_hparams(hparams)
        train(model, train_loader, val_loader, hparams, num_epochs, device, early_stopping_patience=10, min_delta=1e-4,)

    elif sys.argv[1] == "tune_arch":
        require_optuna()
        print("Starting STAGE 1: architecture tuning only.")
        print("Tuning: n_blocks, total_hidden, meta_hidden, fc_depth, fc_width.")
        print("Fixed: lr/dropout/weight_decay/batch_size/sampler.")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        )
        study.optimize(
            lambda trial: objective_architecture(trial, train_dataset, val_dataset),
            n_trials=OPTUNA_N_TRIALS,
        )

        print("Architecture tuning complete.")
        print("Best validation loss:", study.best_value)
        print("Best architecture parameters:", study.best_params)

        with open(best_arch_path, "w") as f:
            json.dump(study.best_params, f, indent=2)
        print(f"Saved best architecture parameters to {best_arch_path}")

    elif sys.argv[1] == "tune":
        require_optuna()
        print("Starting STAGE 2: training dynamics tuning only.")
        print("Tuning: lr, dropout, weight_decay, batch_size.")
        print("Fixed architecture from best_arch_path/default.")
        print("Fixed sampler_alpha=0.4, sampler_bins=30.")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        )
        study.optimize(
            lambda trial: objective_dynamics(trial, train_dataset, val_dataset),
            n_trials=OPTUNA_N_TRIALS,
        )

        print("Dynamics tuning complete.")
        print("Best validation loss:", study.best_value)
        print("Best dynamics parameters:", study.best_params)

        hparams = {}
        hparams.update(default_training_params())
        hparams.update(load_arch_params_or_default())
        hparams.update({
            "lr": study.best_params["lr"],
            "dropout": study.best_params["dropout"],
            "weight_decay": study.best_params["weight_decay"],
            "batch_size": study.best_params["batch_size"],
            "sampler_alpha": 0.4,
            "sampler_bins": 30,
        })

        with open(best_params_path, "w") as f:
            json.dump(hparams, f, indent=2)
        print(f"Saved architecture + dynamics parameters to {best_params_path}")

    elif sys.argv[1] == "tune_sampler":
        require_optuna()
        print("Starting STAGE 3: sampler tuning only.")
        print("Using fixed architecture + dynamics from best params file/default.")
        print("Tuning: sampler_alpha, sampler_bins.")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        )
        study.optimize(
            lambda trial: objective_sampler(trial, train_dataset, val_dataset),
            n_trials=OPTUNA_N_TRIALS,
        )

        print("Sampler tuning complete.")
        print("Best validation loss:", study.best_value)
        print("Best sampler parameters:", study.best_params)

        hparams = load_best_params_or_default()
        hparams["sampler_alpha"] = study.best_params["sampler_alpha"]
        hparams["sampler_bins"] = study.best_params["sampler_bins"]

        with open(best_params_path, "w") as f:
            json.dump(hparams, f, indent=2)
        print(f"Saved final architecture + dynamics + sampler parameters to {best_params_path}")

    elif sys.argv[1] == "cv":
        run_cross_validation(df, train_df, val_df, test_df)

    elif sys.argv[1] == "eval":
        calibration_mode = "none"
        ckpt_path = "best_model_z50_log10.pt"

        # Usage:
        # python script.py eval
        # python script.py eval val
        # python script.py eval none best_model_z50.pt
        # python script.py eval val best_model_z50.pt
        if len(sys.argv) > 2:
            calibration_mode = sys.argv[2].lower()
        if len(sys.argv) > 3:
            ckpt_path = sys.argv[3]

        run_eval(train_df, val_df, test_df, ckpt_path=ckpt_path, calibration_mode=calibration_mode)

    else:
        raise ValueError(
            "Unknown mode. Use one of: no args, tune_arch, tune, tune_sampler, cv, eval."
        )


if __name__ == "__main__":
    main()
