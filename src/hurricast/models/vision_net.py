"""Two-stream Synoptic-Vision CNN for HurriCast tiers H1, H2, and H3.

Predicts simultaneously across all 5 forecast horizons (24, 48, 72, 96, 120h):
  1. Track displacement (dlat, dlon) + heteroscedastic uncertainty (sigma_lat, sigma_lon)
  2. All-Basin and US landfall probabilities
  3. 32-dim learned synoptic visual embedding z_vis for downstream H4 dynamic-cone fusion

ZERO-LEAKAGE GUARANTEE:
  - Per-channel normalizers and storm-state scalers are fit strictly on each Train fold.
  - Conformal 67% uncertainty calibration factors q_67(tau) are fit strictly on Train OOF residuals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from hurricast.data.geo import haversine_km
from hurricast.data.imagery import (
    GRID_H,
    GRID_W,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    TARGET_LATS,
    TARGET_LONS,
    extract_storm_crop,
)
from hurricast.models.features import LEADS_H, STORM_STATE_COLS, YearlyImageryStore

# Precomputed normalized latitude/longitude grids
_LAT_GRID = np.broadcast_to(TARGET_LATS[:, None], (GRID_H, GRID_W)).astype(np.float32)
_LON_GRID = np.broadcast_to(TARGET_LONS[None, :], (GRID_H, GRID_W)).astype(np.float32)

# Chronological 4-year folds strictly inside Train (2001-2016)
TRAIN_YEAR_FOLDS = (
    (2001, 2002, 2003, 2004),
    (2005, 2006, 2007, 2008),
    (2009, 2010, 2011, 2012),
    (2013, 2014, 2015, 2016),
)


@dataclass
class ChannelScaler:
    mean: np.ndarray  # (C,)
    std: np.ndarray   # (C,)
    state_mean: np.ndarray  # (S,)
    state_std: np.ndarray   # (S,)

    @classmethod
    def fit(
        cls,
        df_train: pd.DataFrame,
        store: YearlyImageryStore,
        channels: tuple[int, ...],
        max_frames: int = 1200,
    ) -> "ChannelScaler":
        uniq_ts = sorted(df_train["t0_utc"].unique())
        step = max(1, len(uniq_ts) // max_frames)
        sample_ts = uniq_ts[::step]
        ch_idx = list(channels)
        sums = np.zeros(len(ch_idx), dtype=np.float64)
        sq_sums = np.zeros(len(ch_idx), dtype=np.float64)
        cnts = np.zeros(len(ch_idx), dtype=np.float64)
        for ts in sample_ts:
            arr = store.get(ts)[ch_idx].astype(np.float32)
            for k in range(len(ch_idx)):
                m = np.isfinite(arr[k])
                if m.any():
                    v = arr[k][m]
                    sums[k] += float(v.sum())
                    sq_sums[k] += float((v * v).sum())
                    cnts[k] += float(len(v))
        mean = (sums / np.maximum(cnts, 1.0)).astype(np.float32)
        var = np.maximum(sq_sums / np.maximum(cnts, 1.0) - mean.astype(np.float64) ** 2, 1e-4)
        std = np.sqrt(var).astype(np.float32)

        st = df_train[list(STORM_STATE_COLS)].to_numpy(dtype=np.float32)
        st = np.where(np.isfinite(st), st, 0.0)
        st_mean = st.mean(axis=0).astype(np.float32)
        st_std = np.maximum(st.std(axis=0), 1e-4).astype(np.float32)
        return cls(mean=mean, std=std, state_mean=st_mean, state_std=st_std)

    def normalize_image(self, x_chw: np.ndarray) -> np.ndarray:
        x = x_chw.astype(np.float32)
        # Replace NaNs with channel mean before standardization -> 0.0
        m = np.isfinite(x)
        x = np.where(m, (x - self.mean[:, None, None]) / self.std[:, None, None], 0.0)
        return np.clip(x, -6.0, 6.0).astype(np.float32)

    def normalize_state(self, s: np.ndarray) -> np.ndarray:
        s = np.where(np.isfinite(s), s, self.state_mean)
        return np.clip((s - self.state_mean) / self.state_std, -6.0, 6.0).astype(np.float32)


class SynopticDataset(Dataset):
    """Fast in-memory dataset returning (hemi_tensor, local_crop, storm_state, targets)."""

    def __init__(
        self,
        df: pd.DataFrame,
        store: YearlyImageryStore,
        channels: tuple[int, ...],
        scaler: ChannelScaler,
    ):
        self.df = df.reset_index(drop=True)
        self.store = store
        self.channels = list(channels)
        self.scaler = scaler

        self.t0_list = list(self.df["t0_utc"])
        self.lat0 = self.df["lat0"].to_numpy(dtype=np.float32)
        self.lon0 = self.df["lon0"].to_numpy(dtype=np.float32)

        raw_state = self.df[list(STORM_STATE_COLS)].to_numpy(dtype=np.float32)
        self.state = scaler.normalize_state(raw_state)

        # Targets: dlat, dlon (5 leads), valid_mask (5 leads), y_lf (5 leads), y_us_lf (5 leads)
        n = len(self.df)
        self.dlat = np.zeros((n, len(LEADS_H)), dtype=np.float32)
        self.dlon = np.zeros((n, len(LEADS_H)), dtype=np.float32)
        self.mask = np.zeros((n, len(LEADS_H)), dtype=np.float32)
        self.y_lf = np.zeros((n, len(LEADS_H)), dtype=np.float32)
        self.y_us = np.zeros((n, len(LEADS_H)), dtype=np.float32)

        for k, tau in enumerate(LEADS_H):
            lt = self.df[f"lat_{tau}h"].to_numpy(dtype=np.float32)
            ln = self.df[f"lon_{tau}h"].to_numpy(dtype=np.float32)
            m = np.isfinite(lt) & np.isfinite(ln)
            self.mask[:, k] = m.astype(np.float32)
            self.dlat[:, k] = np.where(m, lt - self.lat0, 0.0)
            self.dlon[:, k] = np.where(m, ln - self.lon0, 0.0)
            self.y_lf[:, k] = self.df[f"y_lf_{tau}h"].to_numpy(dtype=np.float32)
            self.y_us[:, k] = self.df[f"y_us_lf_{tau}h"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        raw = self.store.get(self.t0_list[idx])[self.channels]
        norm = self.scaler.normalize_image(raw)
        lat0 = float(self.lat0[idx])
        lon0 = float(self.lon0[idx])

        # Storm-relative coordinate & spotlight channels for Hemisphere CNN
        dlat_map = (_LAT_GRID - lat0) / 25.0
        dlon_map = (_LON_GRID - lon0) / 40.0
        spot = np.exp(-((_LAT_GRID - lat0) ** 2 + (_LON_GRID - lon0) ** 2) / 25.0).astype(np.float32)
        hemi = np.concatenate([norm, dlat_map[None], dlon_map[None], spot[None]], axis=0)

        crop = extract_storm_crop(norm, lat0, lon0, crop_size=16, half_deg=12.0)

        return (
            torch.from_numpy(hemi),
            torch.from_numpy(crop),
            torch.from_numpy(self.state[idx]),
            torch.from_numpy(self.dlat[idx]),
            torch.from_numpy(self.dlon[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.from_numpy(self.y_lf[idx]),
            torch.from_numpy(self.y_us[idx]),
        )


class SynopticVisionNet(nn.Module):
    """Compact two-stream CNN fusing Northern Hemisphere synoptic vision + storm-centered crop."""

    def __init__(self, in_channels: int, state_dim: int = len(STORM_STATE_COLS), emb_dim: int = 32):
        super().__init__()
        self.hemi_enc = nn.Sequential(
            nn.Conv2d(in_channels + 3, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.GELU(),  # 32x64
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),  # 16x32
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),  # 8x16
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),  # 64 * 8 = 512
        )
        self.hemi_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.crop_enc = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(24, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.MaxPool2d(2),  # 4x4
            nn.Conv2d(40, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(48, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(64 + 32 + state_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

        # Multi-horizon heads (5 leads)
        n_leads = len(LEADS_H)
        self.track_mu = nn.Linear(emb_dim, n_leads * 2)        # dlat, dlon
        self.track_logstd = nn.Linear(emb_dim, n_leads * 2)    # log_sigma_lat, log_sigma_lon
        self.lf_head = nn.Linear(emb_dim, n_leads)             # all-basin landfall logits
        self.us_lf_head = nn.Linear(emb_dim, n_leads)          # US landfall logits

        # Initialize logstd bias to reasonable lead-scaled degrees (~0.8 to 4.0 deg)
        with torch.no_grad():
            init_sig = torch.tensor([0.8, 1.5, 2.3, 3.2, 4.2], dtype=torch.float32)
            init_ls = torch.log(init_sig).repeat_interleave(2)
            self.track_logstd.bias.copy_(init_ls)

    def forward(self, hemi: torch.Tensor, crop: torch.Tensor, state: torch.Tensor):
        h = self.hemi_proj(self.hemi_enc(hemi))
        c = self.crop_enc(crop)
        z = self.fusion(torch.cat([h, c, state], dim=-1))

        mu = self.track_mu(z).view(-1, len(LEADS_H), 2)
        logstd = torch.clamp(self.track_logstd(z).view(-1, len(LEADS_H), 2), min=-1.5, max=2.8)
        lf_logits = self.lf_head(z)
        us_logits = self.us_lf_head(z)
        return mu, logstd, lf_logits, us_logits, z


def compute_multitask_loss(
    mu: torch.Tensor,
    logstd: torch.Tensor,
    lf_logits: torch.Tensor,
    us_logits: torch.Tensor,
    dlat: torch.Tensor,
    dlon: torch.Tensor,
    mask: torch.Tensor,
    y_lf: torch.Tensor,
    y_us: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL + SmoothL1 track loss + All-Basin & US landfall BCE."""
    # Scale-normalize by lead (24h..120h) so short & long leads balance cleanly
    lead_scale = torch.tensor([1.0, 1.8, 2.7, 3.7, 4.8], device=mu.device, dtype=mu.dtype)[None, :]
    target = torch.stack([dlat, dlon], dim=-1)
    std = torch.exp(logstd)
    nll = 0.5 * (((target - mu) / std) ** 2 + 2.0 * logstd)  # (B, 5, 2)
    nll_lead = nll.mean(dim=-1)  # (B, 5)

    huber = F.smooth_l1_loss(mu / lead_scale[:, :, None], target / lead_scale[:, :, None], reduction="none").mean(dim=-1)
    m_sum = mask.sum().clamp_min(1.0)
    track_loss = ((0.6 * nll_lead + 1.2 * huber) * mask).sum() / m_sum

    lf_loss = F.binary_cross_entropy_with_logits(lf_logits, y_lf)
    us_loss = F.binary_cross_entropy_with_logits(us_logits, y_us)
    return track_loss + 0.8 * lf_loss + 0.8 * us_loss


def sigma_deg_to_raw_radius_km(
    lat_pred: np.ndarray,
    sigma_lat_deg: np.ndarray,
    sigma_lon_deg: np.ndarray,
) -> np.ndarray:
    """Convert predicted (sigma_lat, sigma_lon) degrees to uncalibrated 67% Rayleigh radius (km)."""
    sig_y = sigma_lat_deg * 111.32
    cos_lat = np.cos(np.radians(np.clip(lat_pred, -60.0, 75.0)))
    sig_x = sigma_lon_deg * 111.32 * np.maximum(cos_lat, 0.25)
    # 2D isotropic equivalent std * sqrt(-2 ln(1 - 0.67)) = 1.4891
    sig_iso = np.sqrt(0.5 * (sig_x ** 2 + sig_y ** 2))
    return (sig_iso * math.sqrt(-2.0 * math.log(1.0 - 0.67))).astype(np.float32)


def fit_conformal_67_multipliers(
    df_oof: pd.DataFrame,
    pred_lat: np.ndarray,
    pred_lon: np.ndarray,
    raw_radius_km: np.ndarray,
    target_capture: float = 0.68,
) -> dict[int, float]:
    """Fit split-conformal 67% uncertainty multipliers strictly on Train OOF residuals."""
    lat0 = df_oof["lat0"].to_numpy(dtype=np.float64)
    q_map: dict[int, float] = {}
    for k, tau in enumerate(LEADS_H):
        true_lat = df_oof[f"lat_{tau}h"].to_numpy(dtype=np.float64)
        true_lon = df_oof[f"lon_{tau}h"].to_numpy(dtype=np.float64)
        m = np.isfinite(true_lat) & np.isfinite(true_lon) & np.isfinite(pred_lat[:, k]) & (raw_radius_km[:, k] > 1.0)
        err = haversine_km(pred_lat[m, k], pred_lon[m, k], true_lat[m], true_lon[m])
        ratios = err / np.maximum(raw_radius_km[m, k], 1.0)
        n = len(ratios)
        level = min(1.0, math.ceil((n + 1) * target_capture) / max(n, 1))
        q_map[int(tau)] = float(np.quantile(ratios, level))
    return q_map


@torch.no_grad()
def predict_dataset(model: SynopticVisionNet, ds: SynopticDataset, batch_size: int = 128) -> dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    mus, stds, lfs, uss, zs = [], [], [], [], []
    for hemi, crop, st, *_ in loader:
        mu, logstd, lf_l, us_l, z = model(hemi, crop, st)
        mus.append(mu.numpy())
        stds.append(torch.exp(logstd).numpy())
        lfs.append(torch.sigmoid(lf_l).numpy())
        uss.append(torch.sigmoid(us_l).numpy())
        zs.append(z.numpy())
    mu_arr = np.concatenate(mus, axis=0)
    std_arr = np.concatenate(stds, axis=0)
    lat_pred = ds.lat0[:, None] + mu_arr[:, :, 0]
    lon_pred = ds.lon0[:, None] + mu_arr[:, :, 1]
    raw_r = sigma_deg_to_raw_radius_km(lat_pred, std_arr[:, :, 0], std_arr[:, :, 1])
    return {
        "pred_lat": lat_pred.astype(np.float32),
        "pred_lon": lon_pred.astype(np.float32),
        "sigma_lat": std_arr[:, :, 0].astype(np.float32),
        "sigma_lon": std_arr[:, :, 1].astype(np.float32),
        "raw_radius_km": raw_r.astype(np.float32),
        "prob_lf": np.concatenate(lfs, axis=0).astype(np.float32),
        "prob_us_lf": np.concatenate(uss, axis=0).astype(np.float32),
        "embedding": np.concatenate(zs, axis=0).astype(np.float32),
    }


def train_vision_tier_cv(
    tier_name: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    store: YearlyImageryStore,
    channels: tuple[int, ...],
    save_dir: str | Path,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2.0e-3,
    seed: int = 42,
) -> dict:
    """Train 4-fold chronological year-blocked CV inside Train (2001-2016) & ensemble on Val (2017-2020)."""
    torch.set_num_threads(8)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    n_tr = len(df_train)
    n_va = len(df_val)
    n_leads = len(LEADS_H)
    emb_dim = 32

    oof = {
        "pred_lat": np.zeros((n_tr, n_leads), dtype=np.float32),
        "pred_lon": np.zeros((n_tr, n_leads), dtype=np.float32),
        "raw_radius_km": np.zeros((n_tr, n_leads), dtype=np.float32),
        "prob_lf": np.zeros((n_tr, n_leads), dtype=np.float32),
        "prob_us_lf": np.zeros((n_tr, n_leads), dtype=np.float32),
        "embedding": np.zeros((n_tr, emb_dim), dtype=np.float32),
    }
    val_fold_preds = []
    ckpt_paths = []

    for f_idx, val_years in enumerate(TRAIN_YEAR_FOLDS):
        torch.manual_seed(seed + f_idx * 101)
        np.random.seed(seed + f_idx * 101)

        is_oof = df_train["year"].isin(val_years).to_numpy()
        tr_sub = df_train.loc[~is_oof].reset_index(drop=True)
        oof_sub = df_train.loc[is_oof].reset_index(drop=True)

        # Fit normalizer strictly on tr_sub
        scaler = ChannelScaler.fit(tr_sub, store, channels)
        ds_tr = SynopticDataset(tr_sub, store, channels, scaler)
        ds_oof = SynopticDataset(oof_sub, store, channels, scaler)
        ds_va = SynopticDataset(df_val, store, channels, scaler)

        loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
        model = SynopticVisionNet(in_channels=len(channels), emb_dim=emb_dim)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_loss = float("inf")
        best_state = None
        for ep in range(epochs):
            model.train()
            tr_loss_sum = 0.0
            n_b = 0
            for hemi, crop, st, dlat, dlon, mask, y_lf, y_us in loader:
                opt.zero_grad(set_to_none=True)
                mu, logstd, lf_l, us_l, _ = model(hemi, crop, st)
                loss = compute_multitask_loss(mu, logstd, lf_l, us_l, dlat, dlon, mask, y_lf, y_us)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                tr_loss_sum += float(loss.item())
                n_b += 1
            sched.step()

            # Check OOF fold loss (still strictly inside Train 2001-2016!)
            model.eval()
            with torch.no_grad():
                oof_loader = DataLoader(ds_oof, batch_size=128, shuffle=False)
                v_sum, v_n = 0.0, 0
                for hemi, crop, st, dlat, dlon, mask, y_lf, y_us in oof_loader:
                    mu, logstd, lf_l, us_l, _ = model(hemi, crop, st)
                    v_sum += float(compute_multitask_loss(mu, logstd, lf_l, us_l, dlat, dlon, mask, y_lf, y_us).item())
                    v_n += 1
                v_loss = v_sum / max(v_n, 1)
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        ckpt_fp = save_path / f"{tier_name}_fold{f_idx}.pt"
        torch.save(
            {
                "tier": tier_name,
                "fold": f_idx,
                "oof_years": list(val_years),
                "channels": list(channels),
                "state_dict": best_state,
                "scaler": {
                    "mean": scaler.mean,
                    "std": scaler.std,
                    "state_mean": scaler.state_mean,
                    "state_std": scaler.state_std,
                },
            },
            ckpt_fp,
        )
        ckpt_paths.append(str(ckpt_fp))

        p_oof = predict_dataset(model, ds_oof)
        for k in oof:
            oof[k][is_oof] = p_oof[k]

        p_va = predict_dataset(model, ds_va)
        val_fold_preds.append(p_va)
        print(
            f"[{tier_name}] fold {f_idx} (OOF {val_years[0]}-{val_years[-1]}): best_oof_loss={best_loss:.4f}",
            flush=True,
        )

    val_ens = {
        k: np.mean([fp[k] for fp in val_fold_preds], axis=0).astype(np.float32)
        for k in ("pred_lat", "pred_lon", "raw_radius_km", "prob_lf", "prob_us_lf", "embedding")
    }

    q67 = fit_conformal_67_multipliers(df_train, oof["pred_lat"], oof["pred_lon"], oof["raw_radius_km"])
    oof["cal_radius_km"] = np.stack(
        [oof["raw_radius_km"][:, k] * q67[tau] for k, tau in enumerate(LEADS_H)], axis=1
    ).astype(np.float32)
    val_ens["cal_radius_km"] = np.stack(
        [val_ens["raw_radius_km"][:, k] * q67[tau] for k, tau in enumerate(LEADS_H)], axis=1
    ).astype(np.float32)

    np.savez_compressed(save_path / f"{tier_name}_oof.npz", **oof)
    np.savez_compressed(save_path / f"{tier_name}_val.npz", **val_ens)
    return {
        "tier": tier_name,
        "channels": list(channels),
        "conformal_q67": q67,
        "checkpoints": ckpt_paths,
        "oof": oof,
        "val": val_ens,
    }
