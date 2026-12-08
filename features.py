"""
E-Nose Signal Lab V2.0 — Preprocessing + Features
==================================================
Pipeline WAJIB sesuai Modul SPS Bab 1 Pers. 1.1:

    y[n] = (c*h)[n] + d[n] + v[n] + s[n]

    c*h[n] : sinyal informasi sensor
    d[n]   : drift baseline lambat
    v[n]   : noise derau cepat
    s[n]   : spike / dropout / saturasi

Urutan pembersihan (WAJIB):
    1. clean_spike_saturation   -> buang s[n]
    2. correct_baseline         -> buang d[n]
    3. smooth_signal            -> buang v[n]
    4. normalize_signal         -> skala antar-kanal beda satuan
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d, gaussian_filter1d
from scipy.signal import savgol_filter, detrend, welch


# ---------------------------------------------------------------------------
# Step 1: Spike / saturation / dropout
# ---------------------------------------------------------------------------
def _hampel_filter(x: np.ndarray, window: int = 7, n_sigmas: float = 3.0) -> np.ndarray:
    """Hampel: ganti outlier > n_sigmas dari rolling median."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    if len(x) < 3:
        return out
    s = pd.Series(x)
    med = s.rolling(window=window, center=True, min_periods=1).median().to_numpy()
    mad = pd.Series(np.abs(x - med)).rolling(window=window, center=True, min_periods=1).median().to_numpy()
    sigma = 1.4826 * mad
    sigma[sigma == 0] = 1e-12
    outlier = np.abs(x - med) > (n_sigmas * sigma)
    out[outlier] = med[outlier]
    return out


def clean_spike_saturation(
    x,
    sat_value: float | None = None,
    sat_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Median(5) + Hampel(3σ). Nilai saturasi dipaksa NaN (JANGAN difilter).
    Return (x_clean, sat_mask).
    """
    x = np.asarray(x, dtype=float).copy()
    sat_mask = np.zeros(len(x), dtype=bool)

    # 1a. Deteksi saturasi eksplisit / ambang
    if sat_value is not None:
        sat_mask |= np.isclose(x, sat_value, atol=1e-9)
    if sat_threshold is not None:
        sat_mask |= np.abs(x) > sat_threshold
    x[sat_mask] = np.nan

    # 1b. Interpolasi NaN dulu (Hampel tidak handle NaN)
    if np.isnan(x).any():
        x = pd.Series(x).interpolate(limit_direction="both").to_numpy()

    # 1c. Median filter → spike removal
    x_med = median_filter(x, size=5, mode="nearest")

    # 1d. Hampel → outlier halus
    x_hampel = _hampel_filter(x_med, window=7, n_sigmas=3.0)

    # 1e. NaN lagi di posisi saturasi asli
    x_hampel[sat_mask] = np.nan
    return x_hampel, sat_mask


# ---------------------------------------------------------------------------
# Step 2: Baseline correction
# ---------------------------------------------------------------------------
def correct_baseline(x, method: str = "none", window: int = 51) -> np.ndarray:
    """
    Buang drift d[n].
      'none'    : no-op
      'median'  : rolling median window 51 (aman untuk Beef – tren pembusukan
                  lambat tetap terlihat, hanya baseline bergeser yang dibuang)
      'detrend' : detrend linear (agresif; HATI-HATI di Beef karena tren
                  pembusukan ikut hilang)
    """
    x = np.asarray(x, dtype=float).copy()
    if method == "none" or len(x) == 0:
        return x
    if method == "median":
        baseline = pd.Series(x).rolling(
            window=window, center=True, min_periods=1
        ).median().to_numpy()
        return x - baseline
    if method == "detrend":
        mask = ~np.isnan(x)
        if mask.sum() < 2:
            return x
        y = x.copy()
        y[mask] = detrend(x[mask], type="linear")
        return y
    raise ValueError(f"Unknown baseline method: {method}")


# ---------------------------------------------------------------------------
# Step 3: Smoothing (zero-phase)
# ---------------------------------------------------------------------------
def smooth_signal(
    x, method: str = "none", window: int = 21, polyorder: int = 3
) -> np.ndarray:
    """
    Buang derau cepat v[n].
      'moving_average': uniform_filter1d (simetris → fasa nol, delay = M/2 sampel
                        saat dipakai online, tapi zero-phase saat offline)
      'savgol'        : Savitzky-Golay, mempertahankan peak
      'gaussian'      : Gaussian, sigma = window/6

    Kenapa zero-phase? Karena analisis offline (file), bukan streaming. Kalau
    dipakai online, MA(21) di Beef (fs = 1/60 Hz) delay = 10 menit.
    """
    x = np.asarray(x, dtype=float).copy()
    if method == "none" or len(x) < 3:
        return x

    if np.isnan(x).any():
        x = pd.Series(x).interpolate(limit_direction="both").to_numpy()

    if method == "moving_average":
        return uniform_filter1d(x, size=window, mode="nearest")

    if method == "savgol":
        w = min(window, len(x) if len(x) % 2 == 1 else len(x) - 1)
        if w < 3:
            return x
        if w % 2 == 0:
            w += 1
        return savgol_filter(x, window_length=w, polyorder=min(polyorder, w - 1))

    if method == "gaussian":
        sigma = max(1.0, window / 6.0)
        return gaussian_filter1d(x, sigma=sigma, mode="nearest")

    raise ValueError(f"Unknown smoothing method: {method}")


# ---------------------------------------------------------------------------
# Step 4: Normalize
# ---------------------------------------------------------------------------
def normalize_signal(x, method: str = "none") -> np.ndarray:
    """
    Normalisasi antar-kanal beda satuan.
      'minmax'            : (x-min)/(max-min)
      'zscore'            : (x-mean)/std
      'baseline_relative' : (x - mean(10 awal)) / mean(10 awal)
    """
    x = np.asarray(x, dtype=float).copy()
    if method == "none" or len(x) == 0:
        return x
    if method == "minmax":
        lo, hi = np.nanmin(x), np.nanmax(x)
        if hi - lo < 1e-12:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)
    if method == "zscore":
        mu, sd = np.nanmean(x), np.nanstd(x)
        if sd < 1e-12:
            return np.zeros_like(x)
        return (x - mu) / sd
    if method == "baseline_relative":
        base = np.nanmean(x[: min(10, len(x))])
        if abs(base) < 1e-12:
            return x - base
        return (x - base) / base
    raise ValueError(f"Unknown normalize method: {method}")


# ---------------------------------------------------------------------------
# Full pipeline (4 langkah wajib)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: dict = {
    "clean":     {"enabled": True, "sat_value": None, "sat_threshold": None},
    "baseline":  {"enabled": True, "method": "median", "window": 51},
    "smooth":    {"enabled": True, "method": "savgol", "window": 21, "polyorder": 3},
    "normalize": {"enabled": True, "method": "zscore"},
}


def preprocess_pipeline(x, config: dict | None = None):
    """
    y[n] = (c*h)[n]  setelah s[n] dibuang (clean), d[n] dibuang (baseline),
    v[n] dibuang (smooth), lalu diskalakan (normalize).
    Return (y_clean, sat_mask).
    """
    cfg = config or DEFAULT_CONFIG
    x = np.asarray(x, dtype=float)

    sat_mask = np.zeros(len(x), dtype=bool)

    if cfg["clean"]["enabled"]:
        x, sat_mask = clean_spike_saturation(
            x,
            sat_value=cfg["clean"].get("sat_value"),
            sat_threshold=cfg["clean"].get("sat_threshold"),
        )
    if cfg["baseline"]["enabled"]:
        x = correct_baseline(
            x, method=cfg["baseline"].get("method", "median"),
            window=int(cfg["baseline"].get("window", 51)),
        )
    if cfg["smooth"]["enabled"]:
        x = smooth_signal(
            x, method=cfg["smooth"].get("method", "savgol"),
            window=int(cfg["smooth"].get("window", 21)),
            polyorder=int(cfg["smooth"].get("polyorder", 3)),
        )
    if cfg["normalize"]["enabled"]:
        x = normalize_signal(x, method=cfg["normalize"].get("method", "zscore"))

    return x, sat_mask


# ---------------------------------------------------------------------------
# Feature extraction — diambil dari SINYAL BERSIH
# ---------------------------------------------------------------------------
def compute_features(df: pd.DataFrame, channels: list[str] | None = None) -> pd.DataFrame:
    """
    Tabel fitur: Mean, Max, Min, Std, Area untuk setiap channel.
    Return DataFrame index = channel.
    """
    if channels is None:
        channels = [c for c in df.columns if df[c].dtype.kind in "if"]
    rows = {}
    for ch in channels:
        if ch not in df.columns:
            continue
        x = pd.to_numeric(df[ch], errors="coerce").to_numpy(dtype=float)
        x = x[~np.isnan(x)]
        if len(x) == 0:
            rows[ch] = {"Mean": np.nan, "Max": np.nan, "Min": np.nan,
                        "Std": np.nan, "Area": np.nan}
            continue
        rows[ch] = {
            "Mean": float(np.mean(x)),
            "Max":  float(np.max(x)),
            "Min":  float(np.min(x)),
            "Std":  float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
            "Area": float(np.sum(np.abs(x))),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------
# Welch PSD (window Hann)
# ---------------------------------------------------------------------------
def welch_psd(x, fs: float = 1.0, nperseg: int | None = None):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 8:
        return np.array([]), np.array([])
    if nperseg is None:
        nperseg = min(256, len(x))
    freqs, psd = welch(x, fs=fs, window="hann", nperseg=nperseg,
                       noverlap=nperseg // 2, detrend="constant")
    return freqs, psd


# ---------------------------------------------------------------------------
# Decimation for plot (BUKAN potong data — supaya 5k titik max)
# ---------------------------------------------------------------------------
def decimate_for_plot(x, max_points: int = 5000):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n <= max_points:
        return np.arange(n), x
    step = int(np.ceil(n / max_points))
    idx = np.arange(0, n, step)
    return idx, x[idx]