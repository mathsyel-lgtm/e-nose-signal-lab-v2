"""
E-Nose Signal Lab V2.0 — Dataset Loaders
========================================
Memuat 8 dataset valid menjadi dict RecordingV2 (Modul 1):

    {
        "dataset_name": str,
        "data":         pd.DataFrame,
        "x_axis_name":  str,
        "x_axis_unit":  str,
        "fs_or_dv":     float | None,   # Hz untuk time-series, DV untuk staircase
        "gas_channels": list[str],
        "env_channels": list[str],
        "labels":       list,
        "provenance":   dict,            # termasuk flag "blocks" BLOCK
    }

Sumber kebenaran struktur: HEADERS.txt (7 file) + zip (kalibrasi).
Nama file di app diasumsikan sesuai daftar VALID; fallback nama sample
(asli di HEADERS.txt) otomatis dipakai bila app-name tidak ketemu.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Direktori sample
# ---------------------------------------------------------------------------
DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "SAMPLES_FOR_DEEPSEEK"


def _sample_dir() -> Path:
    env = os.environ.get("ENOSE_SAMPLE_DIR")
    return Path(env) if env else DEFAULT_SAMPLE_DIR


def _find_any(patterns: list[str]) -> Path:
    """Cari file pertama yang match (literal path, lalu glob)."""
    base = _sample_dir()
    for pat in patterns:
        p = base / pat
        if p.exists():
            return p
    for pat in patterns:
        for p in base.glob(pat):
            if p.is_file():
                return p
    raise FileNotFoundError(f"Tidak ada file cocok: {patterns} (dir: {base})")


def _make_recording(
    dataset_name: str,
    data: pd.DataFrame,
    x_axis_name: str,
    x_axis_unit: str,
    fs_or_dv: Any,
    gas_channels: list[str],
    env_channels: list[str],
    labels: list,
    provenance: dict,
) -> dict:
    return {
        "dataset_name": dataset_name,
        "data": data,
        "x_axis_name": x_axis_name,
        "x_axis_unit": x_axis_unit,
        "fs_or_dv": fs_or_dv,
        "gas_channels": list(gas_channels),
        "env_channels": list(env_channels),
        "labels": labels,
        "provenance": provenance,
    }


# ===========================================================================
# 1. BEEF — 12 beef cuts, x=Minute (menit), fs dari median ΔMinute
# ===========================================================================
def load_beef() -> dict:
    path = _find_any([
        "e-nose_dataset_12_beef_cuts.xlsx",
        "Beef.xlsx",
    ])
    xls = pd.ExcelFile(path)
    frames = []
    for sheet in xls.sheet_names:
        df = xls.parse(sheet)
        df["__cut"] = sheet
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)

    # Normalisasi kolom target Label (formula Excel mungkin tak ter-cache)
    if "Label" in data.columns and "TVC" in data.columns:
        lab = pd.to_numeric(data["Label"], errors="coerce")
        tvc = pd.to_numeric(data["TVC"], errors="coerce")
        derived = np.where(tvc < 3, 1, np.where(tvc < 4, 2, np.where(tvc < 5, 3, 4)))
        lab = lab.where(~lab.isna(), pd.Series(derived, index=lab.index))
        data["Label"] = lab.astype("Int64")

    gas_channels = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2",
                    "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9"]
    env_channels = ["TVC"]  # referensi mikrobiologi (target biner/regresi)

    labels = (
        data["Label"].dropna().astype(int).tolist()
        if "Label" in data.columns else []
    )

    # fs dari interval Minute (detik)
    minute = pd.to_numeric(data["Minute"], errors="coerce").dropna().to_numpy()
    if minute.size > 1:
        dt_min = float(np.median(np.diff(np.unique(np.sort(minute)))))
        fs_or_dv = 1.0 / (dt_min * 60.0) if dt_min > 0 else None
    else:
        fs_or_dv = None

    return _make_recording(
        dataset_name="Beef_12_Cuts",
        data=data,
        x_axis_name="Minute",
        x_axis_unit="min",
        fs_or_dv=fs_or_dv,
        gas_channels=gas_channels,
        env_channels=env_channels,
        labels=labels,
        provenance={
            "file": str(path),
            "sheets": xls.sheet_names,
            "n_rows": int(len(data)),
            "notes": "TVC = Total Viable Count (referensi). Label = bin TVC (<3→1,<4→2,<5→3,≥5→4).",
            "blocks": {"visualization": False, "fft_global": False},
        },
    )


# ===========================================================================
# 2. EXPLOSIVES — H5 (420,7,300). HANYA VISUALISASI. BLOCK klasifikasi/training.
# ===========================================================================
def load_explosives() -> dict:
    path = _find_any([
        "sensors_data_augmented.h5",
        "Explosives.h5",
    ])

    arr = None
    h5_key = "dataset_1"
    try:
        with pd.HDFStore(path, mode="r") as store:
            keys = [k.lstrip("/") for k in store.keys()]
            h5_key = next((k for k in keys if k.startswith("dataset_1")),
                          keys[0] if keys else "dataset_1")
            arr = store.get(h5_key)
    except Exception:
        # fallback: file HDF5 murni (h5py)
        import h5py
        with h5py.File(path, "r") as f:
            h5_key = next((k for k in f.keys() if k.startswith("dataset_1")),
                          list(f.keys())[0])
            arr = f[h5_key][...]

    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Shape tak terduga: {arr.shape} (harap (N,7,300))")

    n_samples, n_sensors, n_time = arr.shape
    gas_channels = [f"Sensor_{i+1}" for i in range(n_sensors)]

    # Wide: tiap kolom = 1 sensor × 1 time-step
    cols = [f"{ch}_t{t+1}" for ch in gas_channels for t in range(n_time)]
    flat = arr.reshape(n_samples, -1)
    df = pd.DataFrame(flat, columns=cols)

    return _make_recording(
        dataset_name="Explosives",
        data=df,
        x_axis_name="Sample time-step index",
        x_axis_unit="index",
        fs_or_dv=1.0,          # tidak ada Hz; hanya index visual
        gas_channels=gas_channels,
        env_channels=[],
        labels=list(range(n_samples)),
        provenance={
            "file": str(path),
            "h5_key": h5_key,
            "raw_shape": tuple(arr.shape),
            "notes": "BLOCK: HANYA visualisasi. DILARANG klasifikasi / training.",
            "blocks": {"visualization_only": True,
                       "block_classification": True,
                       "block_training": True,
                       "block_fft": False},
        },
    )


# ===========================================================================
# 3. FRUIT — AS7263 NIR (6 kanal). x=Wavelength. BLOCK FFT global.
# ===========================================================================
def load_fruit_sample() -> dict:
    path = _find_any([
        "as7263-nir-apple.csv",
        "Fruit.csv",
    ])
    raw = pd.read_csv(path)

    # value = "apple1:v1,v2,v3,v4,v5,v6"
    def _parse(v: Any):
        if not isinstance(v, str):
            return [np.nan] * 6, None
        prefix, nums = (v.split(":", 1) + [None])[:2] if ":" in v else (None, v)
        parts = [p.strip() for p in nums.split(",") if p.strip() != ""]
        try:
            return [float(p) for p in parts], prefix
        except ValueError:
            return [np.nan] * len(parts), prefix

    parsed = raw["value"].apply(_parse)
    nir = np.array([p[0] for p in parsed], dtype=float)
    sample_ids = [p[1] for p in parsed]

    n_ch = nir.shape[1]
    # AS7263 default 6-band NIR
    wavelengths = [610, 680, 730, 760, 810, 860] if n_ch == 6 else \
                  [f"ch{i+1}" for i in range(n_ch)]
    nir_cols = [f"NIR_{w}" for w in wavelengths]

    df = pd.DataFrame(nir, columns=nir_cols)
    df["sample_id"] = sample_ids
    if "feed_id" in raw.columns:
        df["feed_id"] = raw["feed_id"].values
    if "created_at" in raw.columns:
        df["created_at"] = raw["created_at"].values

    labels = raw["label"].astype(str).tolist() if "label" in raw.columns else []

    return _make_recording(
        dataset_name="Fruit_Apple_NIR",
        data=df,
        x_axis_name="Wavelength",
        x_axis_unit="nm",
        fs_or_dv=None,       # bukan time series
        gas_channels=nir_cols,
        env_channels=[],
        labels=labels,
        provenance={
            "file": str(path),
            "wavelengths_nm": wavelengths,
            "n_channels": n_ch,
            "notes": "BLOCK FFT GLOBAL. Jika perlu FFT, lakukan PER-WINDOW.",
            "blocks": {"fft_global": True,
                       "fft_per_window_allowed": True,
                       "is_time_series": False},
        },
    )


# ===========================================================================
# 4. POLYMER — Multi-task, 8 blok × 7 sensor (header 2 baris)
# ===========================================================================
def load_polymer() -> dict:
    path = _find_any([
        "Multi-Task*.xlsx",
        "Multi-Task*.xls",
        "Polymer*.xlsx",
    ])

    # Baca mentah tanpa header untuk menangkap 2 baris header
    xls = pd.ExcelFile(path)
    sheet = "Raw Data" if "Raw Data" in xls.sheet_names else xls.sheet_names[0]
    raw = xls.parse(sheet, header=None)

    block_row  = raw.iloc[0].tolist()   # ['IDA #1', 'Unnamed: 1', ..., 'IDA #2', ...]
    sensor_row = raw.iloc[1].tolist()   # ['Sensor 1', ..., 'Sensor 7', ...]

    # Bangun nama kolom: IDA1_S1, ..., IDA8_S7
    current_block = None
    col_names: list[str | None] = []
    for b, s in zip(block_row, sensor_row):
        if isinstance(b, str) and b.startswith("IDA"):
            current_block = b.replace(" ", "").replace("#", "")   # "IDA1"
        if current_block is None or not isinstance(s, str):
            col_names.append(None)
            continue
        sensor_name = s.replace(" ", "")                          # "Sensor1"
        col_names.append(f"{current_block}_{sensor_name}")

    data = raw.iloc[2:].copy()
    data.columns = [c if c is not None else f"__drop_{i}"
                    for i, c in enumerate(col_names)]
    keep = [c for c in data.columns if not c.startswith("__drop_")]
    data = data[keep].reset_index(drop=True)
    for c in data.columns:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(how="all").reset_index(drop=True)

    gas_channels = list(data.columns)
    env_channels: list[str] = []
    labels = list(range(len(data)))    # tidak ada label di file sample

    return _make_recording(
        dataset_name="Polymer_MultiTask",
        data=data,
        x_axis_name="Sample index",
        x_axis_unit="sample",
        fs_or_dv=1.0,
        gas_channels=gas_channels,
        env_channels=env_channels,
        labels=labels,
        provenance={
            "file": str(path),
            "sheet": sheet,
            "blocks": [f"IDA{i}" for i in range(1, 9)],
            "sensors_per_block": 7,
            "notes": "56 kanal = 8 blok × 7 sensor. Label tak tersedia di sample.",
        },
    )


# ===========================================================================
# 5. NH3H2 — x = KONSENTRASI (ppm), BUKAN waktu. BLOCK filter Hz.
# ===========================================================================
def load_nh3h2() -> dict:
    path = _find_any([
        "Private Dataset mix NH3H2.csv",
        "NH3H2*.csv",
    ])
    df = pd.read_csv(path)

    feature_cols = [c for c in df.columns if str(c).startswith("feature")]
    env_cols     = [c for c in df.columns if c in ("Gas A", "Gas B")]
    labels       = df["Label"].tolist() if "Label" in df.columns else []

    return _make_recording(
        dataset_name="NH3H2",
        data=df,
        x_axis_name="Gas concentration (Gas A)",
        x_axis_unit="ppm",
        fs_or_dv=None,          # BUKAN time-series
        gas_channels=feature_cols,
        env_channels=env_cols,
        labels=labels,
        provenance={
            "file": str(path),
            "n_rows": int(len(df)),
            "notes": ("BLOCK filter Hz. Sumbu-x = KONSENTRASI (Gas A/B, ppm), "
                      "BUKAN waktu. Jangan pakai fs/FFT."),
            "blocks": {"block_hz_filter": True,
                       "block_fft": True,
                       "x_is_concentration": True,
                       "is_time_series": False},
        },
    )


# ===========================================================================
# 6. STAIRCASE — x = heater-voltage DV, BUKAN waktu.
# ===========================================================================
def load_staircase() -> dict:
    path = _find_any([
        "data.xlsx",
        "Staircase.xlsx",
    ])
    xls = pd.ExcelFile(path)
    sheet = "Sheet1" if "Sheet1" in xls.sheet_names else xls.sheet_names[0]
    df = xls.parse(sheet, header=0)          # baris 0 = sumbu heater-voltage

    # Ambil sumbu DV dari nama kolom (float)
    voltage_axis = []
    for c in df.columns:
        try:
            voltage_axis.append(float(c))
        except (ValueError, TypeError):
            voltage_axis.append(np.nan)
    voltage_axis = np.array(voltage_axis, dtype=float)

    sweeps = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_sweeps, n_points = sweeps.shape

    dv = (float(np.nanmedian(np.diff(voltage_axis)))
          if n_points > 1 else None)

    cols = [f"DV_{v:.4f}" if not np.isnan(v) else f"DV_idx{j}"
            for j, v in enumerate(voltage_axis)]
    out = pd.DataFrame(sweeps, columns=cols)
    out.insert(0, "Sweep", np.arange(n_sweeps))

    return _make_recording(
        dataset_name="Staircase",
        data=out,
        x_axis_name="Heater Voltage (DV)",
        x_axis_unit="V",
        fs_or_dv=dv,            # DV (ΔV per step), BUKAN Hz
        gas_channels=cols,
        env_channels=[],
        labels=list(range(n_sweeps)),
        provenance={
            "file": str(path),
            "sheet": sheet,
            "voltage_axis": voltage_axis.tolist(),
            "n_sweeps": n_sweeps,
            "n_points": n_points,
            "notes": "Sumbu-x = heater-voltage (DV), BUKAN waktu. Jangan pakai fs Hz.",
            "blocks": {"x_is_heater_voltage": True,
                       "no_fs_hz": True,
                       "is_time_series": False},
        },
    )


# ===========================================================================
# 7. PORK — kolom: '197','257','265','285','269','806','348','130','27.50','89.20'
# ===========================================================================
def load_pork() -> dict:
    path = _find_any([
        "S000_1.csv",
        "Pork.csv",
    ])
    df = pd.read_csv(path)
    all_cols = list(df.columns)

    # Heuristik: env = nama kolom ber-titik dengan nilai < 100 (Suhu/RH)
    def _is_env(c: Any) -> bool:
        s = str(c)
        if "." not in s:
            return False
        try:
            return float(s) < 100.0
        except ValueError:
            return False

    env_cols = [c for c in all_cols if _is_env(c)]
    gas_cols = [c for c in all_cols if c not in env_cols]

    # Fallback: dua kolom terakhir sebagai env
    if not env_cols and len(all_cols) >= 2:
        env_cols = all_cols[-2:]
        gas_cols = all_cols[:-2]

    return _make_recording(
        dataset_name="Pork_S000_1",
        data=df,
        x_axis_name="Sample index",
        x_axis_unit="sample",
        fs_or_dv=1.0,
        gas_channels=gas_cols,
        env_channels=env_cols,
        labels=list(range(len(df))),
        provenance={
            "file": str(path),
            "raw_columns": all_cols,
            "env_hint": "Kolom '27.50' = Suhu (°C), '89.20' = RH (%)",
        },
    )


# ===========================================================================
# 8. CALIBRATION — semua .txt di dalam zip, cache parquet, label = ppm
# ===========================================================================
def load_calibration() -> dict:
    """
    Baca SEMUA .txt di data.zip/code.zip (bisa > 200 file).
    Label ppm dari regex (\\d+)ppm di nama file.
    Pakai cache parquet agar load berikutnya cepat.
    Sampling nrows per file (default 2000) supaya tidak lag walau 200 file.
    """
    import re
    base = _sample_dir()
    zips = [p for p in (base / "data.zip", base / "code.zip") if p.exists()]
    if not zips:
        zips = list(base.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"Tidak ada data.zip di {base}")

    cache_dir = Path(tempfile.gettempdir()) / "enose_v2_calib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "calibration_cache.parquet"

    # ---------- 1) Coba cache ----------
    if cache_file.exists():
        try:
            cached = pd.read_parquet(cache_file)
            if "__ppm" in cached.columns and "__file" in cached.columns:
                gas_cols = [c for c in cached.columns
                            if c not in ("__ppm", "__file")]
                return _make_recording(
                    dataset_name="Calibration",
                    data=cached,
                    x_axis_name="Sample index",
                    x_axis_unit="sample",
                    fs_or_dv=1.0,
                    gas_channels=gas_cols,
                    env_channels=[],
                    labels=cached["__ppm"].tolist(),
                    provenance={
                        "zips": [str(z) for z in zips],
                        "n_files": int(cached["__file"].nunique()),
                        "n_rows": int(len(cached)),
                        "notes": f"Cache hit: {cached['__file'].nunique()} .txt, "
                                 f"{len(cached)} rows. Kolom: {gas_cols}.",
                        "blocks": {"is_time_series": True},
                    },
                )
        except Exception:
            pass  # cache korup / pyarrow tidak ada → parse ulang

    # ---------- 2) Parse fresh dari zip ----------
    max_rows_per_file = 2000
    frames: list[pd.DataFrame] = []

    for z in zips:
        with zipfile.ZipFile(z, "r") as zf:
            txt_names = sorted(n for n in zf.namelist()
                               if n.lower().endswith(".txt"))
            for name in txt_names:
                m = re.search(r"(\d+)ppm", name.lower())
                ppm = int(m.group(1)) if m else -1
                try:
                    with zf.open(name) as f:
                        df_one = pd.read_csv(
                            f, sep=r"\s+", header=None,
                            engine="python", on_bad_lines="skip",
                            nrows=max_rows_per_file,
                        )
                except Exception:
                    continue
                if df_one.empty:
                    continue
                df_one["__ppm"] = ppm
                df_one["__file"] = Path(name).name
                frames.append(df_one)

    if not frames:
        raise FileNotFoundError("Tidak ada .txt valid di dalam zip")

    data = pd.concat(frames, ignore_index=True)
    gas_cols = [c for c in data.columns if c not in ("__ppm", "__file")]

    # ---------- 3) Simpan cache ----------
    try:
        data.to_parquet(cache_file)
    except Exception:
        pass  # pyarrow tidak tersedia → skip

    return _make_recording(
        dataset_name="Calibration",
        data=data,
        x_axis_name="Sample index",
        x_axis_unit="sample",
        fs_or_dv=1.0,
        gas_channels=gas_cols,
        env_channels=[],
        labels=data["__ppm"].tolist(),
        provenance={
            "zips": [str(z) for z in zips],
            "n_files": int(data["__file"].nunique()),
            "n_rows": int(len(data)),
            "notes": f"Loaded {data['__file'].nunique()} .txt × ≤{max_rows_per_file} rows. "
                     f"Label ppm dari regex (\\d+)ppm.",
            "blocks": {"is_time_series": True},
        },
    )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def load_all() -> dict[str, dict]:
    return {
        "beef":        load_beef(),
        "explosives":  load_explosives(),
        "fruit":       load_fruit_sample(),
        "polymer":     load_polymer(),
        "nh3h2":       load_nh3h2(),
        "staircase":   load_staircase(),
        "pork":        load_pork(),
        "calibration": load_calibration(),
    }