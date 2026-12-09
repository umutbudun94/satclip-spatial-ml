"""Interactive 4-Tab LinkedIn Demo Dashboard for SatCLIP + TabPFN v2 + Conformal Prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"

st.set_page_config(page_title="Adres Değil Manzara | SatCLIP Spatial ML", layout="wide")

st.title("🌍 Adres Değil Manzara: SatCLIP + TabPFN v2 + Conformal Belirsizlik")
st.caption(
    "Tek bir uydu görüntüsü indirmeden `(enlem, boylam)` → SatCLIP 256-d çevre vektörü | "
    "Rastgele CV vs Mekânsal Blok CV Sızıntı Deneyi, Boyut Laneti (p>n) & %90 Conformal Belirsizlik"
)

csv_files = sorted(REPORTS_DIR.glob("benchmark_*.csv")) + sorted(REPORTS_DIR.glob("*_benchmark_results.csv"))
if not csv_files:
    st.info(
        "Henüz benchmark sonucu bulunamadı. Colab'dan indirdiğin `turkey_benchmark_results.csv` dosyasını "
        "`reports/` klasörüne koy veya `scripts/run_benchmark.py` çalıştır."
    )
    st.stop()

selected_csv = st.sidebar.selectbox("Benchmark Raporu Seç", csv_files, format_func=lambda p: p.name)
results_df = pd.read_csv(selected_csv)
split_col = "split_type" if "split_type" in results_df.columns else "split"
mode_col = "feature_mode" if "feature_mode" in results_df.columns else "mode"
mae_col = "mae" if "mae" in results_df.columns else "MAE"

tab1, tab2, tab3, tab4 = st.tabs([
    "📉 1. Mekânsal Veri Sızıntısı",
    "🗺️ 2. Yan Yana Harita & Belirsizlik",
    "🔍 3. Uydudan Benzer Şehir Bul",
    "⚠️ 4. Hata Analizi (Nerede Çuvalladı?)",
])

with tab1:
    st.subheader("Rastgele CV Ne Kadar Yalan Söylüyor?")
    fig_leak = px.bar(
        results_df,
        x=mode_col,
        y=mae_col,
        color=split_col,
        facet_col="model",
        barmode="group",
        title="Rastgele CV vs Mekânsal Blok CV — MAE (Düşük Daha İyi)",
    )
    fig_leak.update_layout(height=460, margin=dict(t=85))
    st.plotly_chart(fig_leak, use_container_width=True)
    st.dataframe(results_df.round(4), use_container_width=True)

with tab2:
    st.subheader("Yan Yana Harita: Ham Koordinat vs SatCLIP (Eşit Zoom)")
    map_files = sorted(REPORTS_DIR.glob("map_predictions_*.parquet"))
    if map_files:
        preds_df = pd.read_parquet(map_files[0])
        chosen_model = st.selectbox("Model Seç", sorted(preds_df["model"].unique()))
        sub = preds_df[preds_df["model"] == chosen_model]
        m_col = "feature_mode" if "feature_mode" in sub.columns else "mode"
        modes = ["raw_coords", "satclip_plus_features"]
        cmax = float(sub["abs_error"].max()) + 1e-6

        fig2 = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "map"}, {"type": "map"}]],
            subplot_titles=[f"Ham (lat, lon) — {chosen_model}", f"SatCLIP + Özellikler — {chosen_model}"],
        )
        for i, m in enumerate(modes, 1):
            d = sub[sub[m_col] == m]
            fig2.add_trace(
                go.Scattermap(
                    lat=d["Latitude"], lon=d["Longitude"], mode="markers",
                    marker=dict(
                        size=7 + 20 * d["abs_error"] / cmax,
                        color=d["abs_error"], colorscale="Turbo",
                        cmin=0, cmax=cmax, showscale=(i == 2),
                    ),
                ),
                row=1, col=i,
            )
        center_lat, center_lon = float(sub["Latitude"].mean()), float(sub["Longitude"].mean())
        fig2.update_layout(
            map=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=4.5),
            map2=dict(style="carto-positron", center=dict(lat=center_lat, lon=center_lon), zoom=4.5),
            height=540, showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Harita verisi (`reports/map_predictions_*.parquet`) bulunamadı.")

with tab3:
    st.subheader("SatCLIP Kosinüs Benzerliği: Uydudan En Çok Benzeyen Bölgeler")
    emb_files = sorted(PROCESSED_DIR.glob("*_satclip_*.npy"))
    raw_files = sorted(RAW_DIR.glob("turkey_climate_*.parquet"))
    if emb_files and raw_files:
        emb = np.load(emb_files[0])
        tdf = pd.read_parquet(raw_files[0])
        city = st.selectbox("İl / Bölge Seç", tdf["Region"].tolist())
        idx = int(tdf.index[tdf["Region"] == city][0])
        norms = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        sims = norms @ norms[idx]
        sims[idx] = -1.0
        top_idx = np.argsort(sims)[::-1][:6]
        res = tdf.iloc[top_idx][["Region", "Latitude", "Longitude", "Elevation_m"]].copy()
        res["SatCLIP_Similarity"] = np.round(sims[top_idx], 4)
        st.dataframe(res, use_container_width=True)
    else:
        st.info("SatCLIP önbelleği (`data/processed/*_satclip_*.npy`) henüz üretilmedi.")

with tab4:
    st.subheader("Modelin En Çok Yanıldığı 5 Bölge (Dürüst Hata Analizi)")
    map_files = sorted(REPORTS_DIR.glob("map_predictions_*.parquet"))
    if map_files:
        preds_df = pd.read_parquet(map_files[0])
        worst = preds_df.sort_values("abs_error", ascending=False).head(10)
        st.dataframe(worst.round(3), use_container_width=True)
    else:
        st.info("Hata analizi için `reports/map_predictions_*.parquet` dosyası gerekli.")
