"""
E-Nose Signal Lab V2.0 — Dashboard Final
=========================================
8 dataset · 4 langkah preprocessing (Modul SPS Pers 1.1) · 5 tab.
Block rules ditegakkan di UI:
  · Explosives  → FFT global OFF + Train OFF (banner merah)
  · Fruit       → FFT global OFF (per-window saja)
  · NH3H2       → x = ppm, tidak ada Hz/FFT
  · Staircase   → x = DV, tidak ada fs Hz
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import linregress

from loaders import (
    load_beef, load_explosives, load_fruit_sample, load_polymer,
    load_nh3h2, load_staircase, load_pork, load_calibration,
)
from features import (
    preprocess_pipeline, compute_features, welch_psd,
    decimate_for_plot,
)

st.set_page_config(page_title="E-Nose Signal Lab V2.0", layout="wide")
st.title("🧪 E-Nose Signal Lab V2.0")
st.caption("Pipeline: `y[n] = (c·h)[n] + d[n] + v[n] + s[n]` → clean → baseline → smooth → normalize")

LOADERS = {
    "Beef (12 Cuts)":              load_beef,
    "Explosives (H5)":             load_explosives,
    "Fruit Apple NIR":             load_fruit_sample,
    "Polymer Multi-Task":          load_polymer,
    "NH3H2 (Konsentrasi)":         load_nh3h2,
    "Staircase (Heater-Voltage)":  load_staircase,
    "Pork S000_1":                 load_pork,
    "Calibration (TXT)":           load_calibration,
}


# ============ Cache ============
@st.cache_data(show_spinner="Memuat dataset...")
def get_recording(name: str):
    return LOADERS[name]()


@st.cache_data(show_spinner="Preprocessing channel...")
def preprocess_channel(dataset_name: str, channel: str, cfg_json: str):
    cfg = json.loads(cfg_json)
    rec = get_recording(dataset_name)
    df = rec["data"]
    if channel not in df.columns:
        return None, None
    x = pd.to_numeric(df[channel], errors="coerce").to_numpy(dtype=float)
    return preprocess_pipeline(x, cfg)


# ============ Sidebar ============
with st.sidebar:
    st.header("⚙️ Konfigurasi")
    choice = st.selectbox("Pilih Dataset", list(LOADERS.keys()))
    rec = get_recording(choice)
    df = rec["data"]
    blocks = rec["provenance"].get("blocks", {}) or {}

    # HANYA gas_channels yang boleh di-plot, bukan Minute/TVC/Label
    gas_list = [c for c in rec["gas_channels"] if c in df.columns]
    numeric_cols = gas_list if gas_list else df.select_dtypes(include="number").columns.tolist()
    all_channels = list(numeric_cols)

    st.markdown("---")
    st.subheader("📊 Channel")
    select_all = st.checkbox(f"Pilih SEMUA channel ({len(all_channels)})", value=False)
    if select_all:
        selected_channels = all_channels
        st.caption(f"→ {len(all_channels)} channel terpilih (SEMUA)")
    else:
        selected_channels = st.multiselect(
            "Pilih Channel (search-able)",
            options=all_channels,
            default=all_channels[:3],
            key=f"channels_{choice}",
        )

    if len(selected_channels) > 10:
        st.warning(
            f"⚠️ {len(selected_channels)} channel dipilih. "
            f"Plot menampilkan 10 pertama untuk performa; fitur tetap dihitung "
            f"untuk semua di tab Analysis."
        )

    st.markdown("---")
    st.subheader("🔧 Preprocessing Pipeline")
    st.caption("Urutan: Clean → Baseline → Smooth → Normalize")

    with st.expander("1️⃣ Clean Spike & Saturation", expanded=False):
        enable_clean = st.checkbox("Median(5) + Hampel(3σ)", value=True, key="en_clean")
        sat_value = st.number_input(
            "Nilai saturasi eksplisit (opsional, mis. -5000)",
            value=None, format="%f", key="sat_val",
        )
        sat_thresh = st.number_input(
            "Ambang |x| saturasi (opsional)", value=None, format="%f", key="sat_thr",
        )

    with st.expander("2️⃣ Baseline Correction", expanded=False):
        enable_baseline = st.checkbox("Aktifkan", value=True, key="en_base")
        baseline_method = st.selectbox(
            "Metode", ["none", "median", "detrend"], index=1, key="base_m"
        )
        baseline_window = st.number_input(
            "Window median", value=51, min_value=3, max_value=501, key="base_w"
        )
        if choice.startswith("Beef"):
            st.caption("💡 Beef: tren pembusukan adalah informasi. Pakai 'median' "
                       "dengan window besar, hindari 'detrend'.")

    with st.expander("3️⃣ Smoothing", expanded=False):
        enable_smooth = st.checkbox("Aktifkan", value=True, key="en_sm")
        smooth_method = st.selectbox(
            "Metode", ["none", "moving_average", "savgol", "gaussian"],
            index=2, key="sm_m",
        )
        smooth_window = st.number_input(
            "Window", value=21, min_value=3, max_value=501, key="sm_w"
        )
        smooth_poly = st.number_input(
            "Polyorder (savgol)", value=3, min_value=1, max_value=7, key="sm_p"
        )
        if smooth_method == "moving_average":
            st.caption(f"ℹ️ MA M={int(smooth_window)} → delay "
                       f"{(int(smooth_window)-1)//2} sampel saat streaming. "
                       f"Offline: zero-phase (uniform_filter1d).")

    with st.expander("4️⃣ Normalization", expanded=False):
        enable_normalize = st.checkbox("Aktifkan", value=True, key="en_norm")
        normalize_method = st.selectbox(
            "Metode", ["none", "minmax", "zscore", "baseline_relative"],
            index=2, key="norm_m",
        )

    cfg = {
        "clean": {
            "enabled": enable_clean,
            "sat_value": sat_value,
            "sat_threshold": sat_thresh,
        },
        "baseline": {
            "enabled": enable_baseline,
            "method": baseline_method,
            "window": int(baseline_window),
        },
        "smooth": {
            "enabled": enable_smooth,
            "method": smooth_method,
            "window": int(smooth_window),
            "polyorder": int(smooth_poly),
        },
        "normalize": {
            "enabled": enable_normalize,
            "method": normalize_method,
        },
    }
    cfg_json = json.dumps(cfg, sort_keys=True)


# ============ Global banners ============
if isinstance(blocks, dict):
    if blocks.get("visualization_only"):
        st.error("⛔ BLOCK DOSEN: HANYA untuk VISUALISASI. DILARANG klasifikasi / training.")
    if blocks.get("fft_global"):
        st.warning("⚠️ BLOCK FFT GLOBAL: FFT hanya boleh per-window, jangan global.")
    if blocks.get("block_hz_filter") or blocks.get("x_is_concentration"):
        st.warning("⚠️ Sumbu-X = KONSENTRASI (ppm), BUKAN waktu. Jangan pakai filter Hz / FFT.")
    if blocks.get("x_is_heater_voltage"):
        st.warning("⚠️ Sumbu-X = Heater-Voltage (DV), BUKAN waktu. Jangan pakai fs Hz.")


# ============ Tabs ============
tab_overview, tab_rawclean, tab_analysis, tab_class, tab_calib = st.tabs([
    "📊 Overview", "📈 Raw vs Clean", "🔬 Analysis",
    "🤖 Classification", "🧪 Calibration",
])


# ---------------------------------------------------------------------------
# Tab Overview
# ---------------------------------------------------------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Channels", len(numeric_cols))
    c3.metric("X-Axis", f"{rec['x_axis_name']} ({rec['x_axis_unit']})")
    n_labels = len(set(rec["labels"])) if rec["labels"] else 0
    c4.metric("Label Unik", n_labels)

    st.write("**Gas Channels (10 pertama):**",
             ", ".join(map(str, rec["gas_channels"][:10]))
             + (f"  … (+{len(rec['gas_channels']) - 10} lain)"
                if len(rec["gas_channels"]) > 10 else ""))
    st.write("**Env Channels:**", rec["env_channels"])
    st.write("**Provenance:**", rec["provenance"].get("notes", ""))

    st.subheader("Preview Data (5 baris pertama)")
    st.dataframe(df.head(5), use_container_width=True)


# ---------------------------------------------------------------------------
# Tab Raw vs Clean
# ---------------------------------------------------------------------------
with tab_rawclean:
    if not selected_channels:
        st.info("Pilih minimal 1 channel di sidebar.")
    else:
        plot_channels = selected_channels[:10]
        if len(selected_channels) > 10:
            st.warning(
                f"Menampilkan 10 channel pertama untuk performa. "
                f"({len(selected_channels)} terpilih; fitur dihitung untuk semua di Analysis.)"
            )

        n_rows = st.slider(
            "Tampilkan N baris", min_value=100, max_value=5000,
            value=500, step=100, key="n_rows_plot",
        )

        # -------- ATAS: RAW --------
        st.subheader("🔴 Sinyal Mentah (Raw)")
        st.caption("Berisik + drift baseline + spike — inilah yang harus dibersihkan.")
        fig_raw = go.Figure()
        for ch in plot_channels:
            x = pd.to_numeric(df[ch], errors="coerce").to_numpy(dtype=float)[:n_rows]
            idx, x_d = decimate_for_plot(x, 5000)
            fig_raw.add_trace(go.Scatter(x=idx, y=x_d, name=str(ch), mode="lines"))
        fig_raw.update_layout(
            height=420,
            xaxis_title="Sample index",
            yaxis_title="Raw value (satuan campur)",
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_raw, use_container_width=True)

        # -------- BAWAH: CLEAN --------
        st.subheader("🟢 Sinyal Bersih (Clean Pipeline)")
        st.caption("Setelah: clean → baseline → smooth → normalize.")
        fig_clean = go.Figure()
        sat_reports = []
        for ch in plot_channels:
            y_clean, sat = preprocess_channel(choice, ch, cfg_json)
            if y_clean is None:
                continue
            sat_reports.append((ch, int(sat.sum())))
            y_plot = y_clean[:n_rows]
            idx, y_d = decimate_for_plot(y_plot, 5000)
            fig_clean.add_trace(go.Scatter(x=idx, y=y_d, name=str(ch), mode="lines"))
        fig_clean.update_layout(
            height=420,
            xaxis_title="Sample index",
            yaxis_title="Clean value (normalized)",
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_clean, use_container_width=True)

        # Status saturasi
        if any(n > 0 for _, n in sat_reports):
            st.info("Titik saturasi (di-NaN): " +
                    ", ".join(f"{ch}={n}" for ch, n in sat_reports if n > 0))
        else:
            st.caption("Tidak ada titik saturasi eksplisit terdeteksi.")


# ---------------------------------------------------------------------------
# Tab Analysis
# ---------------------------------------------------------------------------
with tab_analysis:
    if not selected_channels:
        st.info("Pilih minimal 1 channel di sidebar.")
    else:
        # Bangun dataframe bersih untuk SEMUA channel terpilih
        with st.spinner("Menghitung fitur dari sinyal bersih..."):
            clean_data = {}
            for ch in selected_channels:
                y_clean, _ = preprocess_channel(choice, ch, cfg_json)
                if y_clean is not None and len(y_clean) == len(df):
                    clean_data[ch] = y_clean
            clean_df = pd.DataFrame(clean_data)

        st.subheader("📋 Fitur Statistik (dari sinyal BERSIH)")
        if clean_df.empty:
            st.error("Tidak ada channel yang berhasil dipreprocess.")
        else:
            feats = compute_features(clean_df, list(clean_df.columns))
            st.dataframe(
                feats.style.format("{:.4f}"),
                use_container_width=True,
            )

        # ------------------ FFT / PSD ------------------
        st.subheader("🔬 FFT / PSD Welch (window Hann)")
        fft_disabled = bool(blocks.get("fft_global") or blocks.get("block_fft")
                            or blocks.get("x_is_concentration"))

        if fft_disabled:
            if blocks.get("fft_global"):
                st.error("⛔ FFT Global DISABLE untuk dataset ini (BLOCK dosen). "
                         "Gunakan 'FFT Per-Window' di bawah.")
                if st.button("🔁 FFT Per-Window"):
                    ch_fft = st.selectbox("Channel", list(clean_df.columns),
                                          key="ch_fft_w")
                    y = clean_df[ch_fft].to_numpy(dtype=float)
                    win = 64
                    fig_w = go.Figure()
                    for start in range(0, max(1, len(y) - win), win):
                        f, p = welch_psd(y[start:start + win])
                        if len(f):
                            fig_w.add_trace(go.Scatter(
                                x=f, y=p, mode="lines",
                                opacity=0.4, showlegend=False,
                            ))
                    fig_w.update_layout(
                        xaxis_title="Frequency (cycles/sample, per-window)",
                        yaxis_title="PSD",
                        height=380,
                    )
                    st.plotly_chart(fig_w, use_container_width=True)
            elif blocks.get("x_is_concentration"):
                st.warning("⚠️ Sumbu-X = KONSENTRASI (ppm), bukan waktu. "
                           "FFT tidak berlaku.")
            else:
                st.error("⛔ FFT di-disable untuk dataset ini.")
        elif clean_df.empty:
            pass
        else:
            # Tentukan fs & unit
            if choice.startswith("Beef"):
                fs, f_unit = 1.0 / 60.0, "cycles/min"
            elif blocks.get("x_is_heater_voltage"):
                fs, f_unit = 1.0, "cycles/sample (DV step)"
            elif blocks.get("is_time_series") and rec.get("fs_or_dv"):
                try:
                    fs = float(rec["fs_or_dv"])
                except (TypeError, ValueError):
                    fs = 1.0
                f_unit = "Hz"
            else:
                fs, f_unit = 1.0, "cycles/sample"

            ch_fft = st.selectbox("Channel untuk FFT",
                                  list(clean_df.columns), key="ch_fft")
            y_fft = clean_df[ch_fft].to_numpy(dtype=float)
            freqs, psd = welch_psd(y_fft, fs=fs)

            if len(freqs):
                fig_fft = go.Figure()
                fig_fft.add_trace(go.Scatter(
                    x=freqs, y=psd, mode="lines", name="PSD (Welch, Hann)",
                ))
                fig_fft.update_layout(
                    xaxis_title=f"Frequency ({f_unit})",
                    yaxis_title="PSD",
                    height=380,
                )
                st.plotly_chart(fig_fft, use_container_width=True)
            else:
                st.warning("Sinyal terlalu pendek untuk PSD.")


# ---------------------------------------------------------------------------
# Tab Classification
# ---------------------------------------------------------------------------
with tab_class:
    if blocks.get("block_training"):
        st.error("⛔ Dataset ini TIDAK boleh untuk training (BLOCK dosen).")
    else:
        # Tentukan target
        target_col = None
        if "Label" in df.columns:
            target_col = "Label"
        elif "label" in df.columns:
            target_col = "label"
        elif "__ppm" in df.columns:
            target_col = "__ppm"

        if target_col is None:
            st.warning("Dataset ini tidak punya label untuk klasifikasi terawasi.")
        elif not selected_channels:
            st.info("Pilih channel dulu di sidebar.")
        else:
            # ----- Bangun X dari sinyal bersih -----
            X_cols = {}
            for ch in selected_channels:
                y_clean, _ = preprocess_channel(choice, ch, cfg_json)
                if y_clean is not None and len(y_clean) == len(df):
                    X_cols[ch] = y_clean
            if not X_cols:
                st.error("Tidak ada channel yang berhasil dipreprocess.")
            else:
                X = pd.DataFrame(X_cols).to_numpy(dtype=float)

                y_raw = df[target_col]
                if y_raw.dtype == object or str(y_raw.dtype) == "category":
                    y_all = y_raw.astype(str).to_numpy()
                    valid = np.ones(len(df), dtype=bool)
                else:
                    y_all = pd.to_numeric(y_raw, errors="coerce").to_numpy()
                    valid = ~np.isnan(y_all)

                row_valid = valid & ~np.any(np.isnan(X), axis=1)
                X = X[row_valid]
                y = y_all[row_valid]

                if len(X) < 10 or len(set(map(str, y))) < 2:
                    st.warning(f"Data tidak cukup / hanya 1 kelas "
                               f"(N={len(X)}, kelas={len(set(map(str, y)))}).")
                else:
                    # ----- Groups -----
                    groups = None
                    if "__cut" in df.columns:
                        groups = df["__cut"].astype(str).to_numpy()[row_valid]
                        cv_label = f"Leave-One-Cut-Out ({len(np.unique(groups))} cuts)"
                    elif "__file" in df.columns:
                        groups = df["__file"].astype(str).to_numpy()[row_valid]
                        cv_label = f"Leave-One-File-Out ({len(np.unique(groups))} files)"
                    elif "sample_id" in df.columns:
                        groups = df["sample_id"].astype(str).to_numpy()[row_valid]
                        cv_label = f"Leave-One-Sample-Out ({len(np.unique(groups))} samples)"
                    else:
                        cv_label = "Stratified 5-Fold"

                    st.info(f"**Validasi yang dipakai:** {cv_label}")
                    st.caption(
                        f"Data: {len(X)} baris × {X.shape[1]} fitur (dari sinyal bersih). "
                        f"Untuk Beef ini jujur — bukan random split."
                    )

                    model_name = st.radio(
                        "Model", ["RandomForest", "KNN"], horizontal=True,
                        key="model_pick",
                    )
                    do_train = st.button("🚀 Train Model", key="btn_train")

                    if do_train:
                        from sklearn.ensemble import RandomForestClassifier
                        from sklearn.neighbors import KNeighborsClassifier
                        from sklearn.model_selection import (
                            LeaveOneGroupOut, StratifiedKFold,
                        )
                        from sklearn.metrics import (
                            accuracy_score, confusion_matrix,
                        )
                        from sklearn.preprocessing import StandardScaler

                        X_fit = X
                        if model_name == "KNN":
                            X_fit = StandardScaler().fit_transform(X)

                        # encode y
                        classes = np.unique(y.astype(str))
                        y_enc = np.searchsorted(classes, y.astype(str))

                        if groups is not None and len(np.unique(groups)) >= 2:
                            splitter = LeaveOneGroupOut().split(X_fit, y_enc, groups)
                        else:
                            k = min(5, len(classes))
                            splitter = StratifiedKFold(
                                n_splits=k, shuffle=True, random_state=42,
                            ).split(X_fit, y_enc)

                        y_pred_all = np.full(len(y_enc), -1, dtype=int)
                        fold_accs = []
                        with st.spinner("Training & cross-validation..."):
                            for tr, te in splitter:
                                if model_name == "RandomForest":
                                    clf = RandomForestClassifier(
                                        n_estimators=100, n_jobs=-1,
                                        random_state=42,
                                    )
                                else:
                                    clf = KNeighborsClassifier(n_neighbors=5)
                                clf.fit(X_fit[tr], y_enc[tr])
                                pred = clf.predict(X_fit[te])
                                y_pred_all[te] = pred
                                fold_accs.append(accuracy_score(y_enc[te], pred))

                        mask = y_pred_all >= 0
                        acc = accuracy_score(y_enc[mask], y_pred_all[mask])
                        cm = confusion_matrix(y_enc[mask], y_pred_all[mask])

                        m1, m2 = st.columns(2)
                        m1.metric("Akurasi (CV)", f"{acc*100:.2f}%")
                        m2.metric("Jumlah Fold", len(fold_accs))

                        st.subheader("Confusion Matrix")
                        cm_df = pd.DataFrame(
                            cm,
                            index=[f"True {c}" for c in classes],
                            columns=[f"Pred {c}" for c in classes],
                        )
                        st.dataframe(cm_df, use_container_width=True)

                        st.subheader("Akurasi per Fold")
                        fig_fold = go.Figure()
                        fig_fold.add_trace(go.Bar(
                            x=[f"Fold {i+1}" for i in range(len(fold_accs))],
                            y=fold_accs,
                        ))
                        fig_fold.update_layout(
                            yaxis=dict(range=[0, 1], title="Accuracy"),
                            height=320,
                        )
                        st.plotly_chart(fig_fold, use_container_width=True)

                        st.caption(
                            "ℹ️ Beef: random split bisa inflasi akurasi jadi 97.5%. "
                            "Leave-one-cut-out mengukur generalisasi ke potongan yang "
                            "belum pernah dilihat sensor (≈68.6% di baseline jujur)."
                        )


# ---------------------------------------------------------------------------
# Tab Calibration
# ---------------------------------------------------------------------------
with tab_calib:
    if "Calibration" not in choice:
        st.info("Tab ini hanya muncul untuk dataset **Calibration (TXT)**. "
                "Pilih dataset itu di sidebar untuk melihat kurva kalibrasi.")
    else:
        st.subheader("🧪 Kalibrasi: ppm vs Respon Sensor (sinyal bersih)")
        if not selected_channels:
            st.info("Pilih channel dulu di sidebar.")
        elif "__ppm" not in df.columns:
            st.error("Kolom '__ppm' tidak ditemukan di data kalibrasi.")
        else:
            ch_cal = st.selectbox("Channel kalibrasi",
                                  list(selected_channels), key="ch_cal")
            y_clean, _ = preprocess_channel(choice, ch_cal, cfg_json)
            if y_clean is None:
                st.error("Gagal preprocess channel ini.")
            else:
                df_work = pd.DataFrame({
                    "ppm": df["__ppm"].to_numpy(),
                    "resp": y_clean,
                })
                df_work = df_work[(df_work["ppm"] > 0) & df_work["resp"].notna()]
                if df_work.empty:
                    st.warning("Tidak ada ppm > 0.")
                else:
                    per_ppm = df_work.groupby("ppm", as_index=False)["resp"].mean()
                    if len(per_ppm) < 2:
                        st.warning("Butuh minimal 2 konsentrasi ppm.")
                    else:
                        x = per_ppm["ppm"].to_numpy(dtype=float)
                        yv = per_ppm["resp"].to_numpy(dtype=float)
                        slope, intercept, r, _p, _se = linregress(x, yv)
                        r2 = r * r

                        fig_cal = go.Figure()
                        fig_cal.add_trace(go.Scatter(
                            x=x, y=yv, mode="markers",
                            marker=dict(size=10), name="Mean respon",
                        ))
                        x_line = np.linspace(x.min(), x.max(), 100)
                        fig_cal.add_trace(go.Scatter(
                            x=x_line, y=slope * x_line + intercept,
                            mode="lines", name="Linear fit",
                        ))
                        fig_cal.update_layout(
                            xaxis_title="Konsentrasi (ppm)",
                            yaxis_title=f"Mean respon bersih ({ch_cal})",
                            height=440,
                        )
                        st.plotly_chart(fig_cal, use_container_width=True)

                        c1, c2, c3 = st.columns(3)
                        c1.metric("R²", f"{r2:.4f}")
                        c2.metric("Slope (a)", f"{slope:.4f}")
                        c3.metric("Intercept (b)", f"{intercept:.4f}")
                        st.code(f"y = {slope:.4f}·x + {intercept:.4f}   (R² = {r2:.4f})",
                                language="text")