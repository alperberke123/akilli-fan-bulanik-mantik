"""
Bulanık Mantık ile Sıcaklık ve Neme Dayalı Akıllı Fan Hızı Kontrolü
3 Sekmeli Türkçe Streamlit Arayüzü.

Öğrenciler:
- Hüseyin Fidan (22118080002)
- Alper Berke Özcan (22118080031)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import (
    DEFAULT_DATA_DIR,
    DatasetBundle,
    generate_fallback_dataset,
    list_local_data_files,
    load_dataset,
    summarize_dataset,
)
from fuzzy_engine import (
    CRISP_FAN_LEVELS,
    FAN_MFS,
    FAN_TERMS,
    HUM_TERMS,
    MODES,
    TEMP_TERMS,
    ModeConfig,
    build_rule_matrix_df,
    build_stability_comparison_df,
    compute_control_surface,
    evaluate_crisp_series,
    evaluate_fuzzy_series,
    evaluate_single,
    get_mode_config,
)

# Streamlit sürüm uyumluluğu (width="stretch" vs use_container_width=True)
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DF_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters
_BTN_HAS_WIDTH = "width" in inspect.signature(st.button).parameters

TERM_COLORS: dict[str, str] = {
    "Soğuk": "#3b82f6",
    "Normal": "#10b981",
    "Sıcak": "#ef4444",
    "Düşük": "#06b6d4",
    "Orta": "#f59e0b",
    "Yüksek": "#8b5cf6",
    "Yavaş": "#22c55e",
    "Hızlı": "#ef4444",
}


def render_plotly(fig: go.Figure, key: str | None = None) -> None:
    """Sürüm bağımsız tam genişlikli Plotly grafik çizici."""
    kwargs: dict[str, Any] = {}
    if key is not None:
        kwargs["key"] = key
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", **kwargs)
    else:
        st.plotly_chart(fig, use_container_width=True, **kwargs)


def render_df(df: pd.DataFrame, hide_index: bool = True) -> None:
    """Sürüm bağımsız tam genişlikli DataFrame gösterici."""
    if _DF_HAS_WIDTH:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    else:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)


def full_width_button(label: str, key: str, help_text: str | None = None) -> bool:
    """Sürüm bağımsız tam genişlikli buton."""
    if _BTN_HAS_WIDTH:
        return st.button(label, key=key, help=help_text, width="stretch")
    return st.button(label, key=key, help=help_text, use_container_width=True)


@st.cache_data(show_spinner=False)
def cached_load_local_file(file_path_str: str) -> DatasetBundle:
    """Yerel UCI veri dosyasını önbellekli okur."""
    path = Path(file_path_str)
    return load_dataset(source=path, source_name=f"data/{path.name}")


@st.cache_data(show_spinner=False)
def cached_load_uploaded_bytes(raw_bytes: bytes, filename: str) -> DatasetBundle:
    """Kullanıcının yüklediği dosyayı önbellekli okur."""
    return load_dataset(source=raw_bytes, source_name=f"Yüklenen: {filename}")


@st.cache_data(show_spinner=False)
def cached_fallback_bundle(mode_key: str) -> DatasetBundle:
    """Yedek örnek veri setini önbellekli üretir."""
    df = generate_fallback_dataset(n_points=960, mode_key=mode_key)
    return DatasetBundle(
        df=df,
        source_name=f"Yedek Sentetik Örnek Veri ({mode_key.upper()})",
        is_fallback=True,
        raw_rows=len(df),
        clean_rows=len(df),
    )


@st.cache_data(show_spinner=False)
def cached_evaluate_dataset(
    temps: np.ndarray,
    hums: np.ndarray,
    mode_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Veri seti üzerinde Bulanık ve Sabit Eşik fan hızı serilerini önbellekli hesaplar."""
    fuzzy_s = evaluate_fuzzy_series(temps, hums, mode_key=mode_key)
    crisp_s = evaluate_crisp_series(temps, hums, mode_key=mode_key)
    return fuzzy_s, crisp_s


@st.cache_data(show_spinner=False)
def cached_surface(mode_key: str, resolution: int) -> dict[str, np.ndarray]:
    """3B kontrol yüzeyi ve 2B ısı haritası matrislerini önbellekli hesaplar."""
    return compute_control_surface(mode_key=mode_key, resolution=resolution)


def make_gauge_figure(fuzzy_speed: float, crisp_speed: float) -> go.Figure:
    """Bulanık fan hızı için sabit eşik referanslı Plotly Gauge göstergesi oluşturur."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=fuzzy_speed,
            number={"suffix": " %", "valueformat": ".2f"},
            delta={
                "reference": crisp_speed,
                "increasing": {"color": "#ef4444"},
                "decreasing": {"color": "#10b981"},
                "valueformat": ".2f",
                "suffix": " % (Sabit Eşik Farkı)",
            },
            title={"text": "Bulanık Fan Hızı (Centroid) vs. Sabit Eşik"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#2563eb", "thickness": 0.32},
                "steps": [
                    {"range": [0, 35], "color": "rgba(34, 197, 94, 0.22)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 4},
                    "thickness": 0.8,
                    "value": crisp_speed,
                },
            },
        )
    )
    fig.update_layout(height=290, margin=dict(l=24, r=24, t=55, b=20))
    return fig


def make_input_membership_figure(
    universe: np.ndarray,
    curves: dict[str, np.ndarray],
    memberships: dict[str, float],
    current_val: float,
    title: str,
    x_label: str,
    crisp_thresholds: tuple[float, float],
) -> go.Figure:
    """Sıcaklık veya Nem üçgen üyelik fonksiyonlarını ve anlık girdi kesimini çizer."""
    fig = go.Figure()
    for term, curve in curves.items():
        color = TERM_COLORS.get(term, "#3b82f6")
        deg = memberships[term]
        fig.add_trace(
            go.Scatter(
                x=universe,
                y=curve,
                mode="lines",
                name=f"{term} (μ={deg:.2f})",
                line=dict(color=color, width=2.5),
            )
        )
        if deg > 0:
            fig.add_trace(
                go.Scatter(
                    x=[current_val],
                    y=[deg],
                    mode="markers",
                    name=f"{term} Kesim",
                    marker=dict(color=color, size=10, line=dict(color="white", width=1.5)),
                    showlegend=False,
                )
            )

    fig.add_vline(
        x=current_val,
        line_width=2.2,
        line_dash="dash",
        line_color="#111827",
        annotation_text=f"Girdi: {current_val:.1f}",
        annotation_position="top",
    )
    for thr in crisp_thresholds:
        fig.add_vline(
            x=thr,
            line_width=1.2,
            line_dash="dot",
            line_color="#6b7280",
        )

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Üyelik Derecesi (μ)",
        yaxis=dict(range=[-0.04, 1.08]),
        height=320,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def make_output_mamdani_figure(res: dict[str, Any]) -> go.Figure:
    """Mamdani birleşik taralı çıktı alanı ve Centroid durulaştırma çizgisini çizer."""
    fan_u = res["fan_universe"]
    fan_curves = res["fan_mf_curves"]
    agg = res["aggregated_mf"]
    fuzzy_speed = res["fuzzy_speed"]
    crisp_speed = res["crisp_speed"]

    fig = go.Figure()
    output_colors = {"Yavaş": "#22c55e", "Orta": "#f59e0b", "Hızlı": "#ef4444"}

    for term in FAN_TERMS:
        fig.add_trace(
            go.Scatter(
                x=fan_u,
                y=fan_curves[term],
                mode="lines",
                name=f"{term} Üyelik",
                line=dict(color=output_colors[term], width=1.8, dash="dot"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=fan_u,
            y=agg,
            mode="lines",
            name="Mamdani Birleşik Alan",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.28)",
            line=dict(color="#1d4ed8", width=3),
        )
    )

    fig.add_vline(
        x=fuzzy_speed,
        line_width=3,
        line_color="#1d4ed8",
        annotation_text=f"Centroid: %{fuzzy_speed:.2f}",
        annotation_position="top left",
    )
    fig.add_vline(
        x=crisp_speed,
        line_width=2,
        line_dash="dash",
        line_color="#111827",
        annotation_text=f"Sabit Eşik: %{crisp_speed:.0f}",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Çıktı Üyelik Fonksiyonları, Mamdani Birleşik Taralı Alan ve Centroid Durulaştırma",
        xaxis_title="Fan Hızı (%)",
        yaxis_title="Üyelik Derecesi (μ)",
        yaxis=dict(range=[-0.04, 1.08]),
        height=360,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def make_rule_bar_figure(rule_firings: list[dict[str, Any]]) -> go.Figure:
    """9 kuralın anlık ateşlenme derecelerini yatay çubuk grafik olarak çizer."""
    output_colors = {"Yavaş": "#22c55e", "Orta": "#f59e0b", "Hızlı": "#ef4444"}
    labels = [
        f"{r['rule_id']}: {r['temp_term']} & {r['hum_term']} → {r['fan_term']}"
        for r in reversed(rule_firings)
    ]
    values = [r["firing_strength"] for r in reversed(rule_firings)]
    colors = [output_colors[r["fan_term"]] for r in reversed(rule_firings)]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="9 Kuralın Anlık Ateşlenme Dereceleri — min(μ_Sıcaklık, μ_Nem)",
        xaxis=dict(title="Ateşlenme Derecesi", range=[0, 1.14]),
        yaxis=dict(title=""),
        height=360,
        margin=dict(l=20, r=30, t=48, b=20),
    )
    return fig


def render_sidebar() -> tuple[ModeConfig, DatasetBundle]:
    """Yan menüyü oluşturur; seçili çalışma modunu ve aktif veri setini döndürür."""
    with st.sidebar:
        st.header("⚙️ Kontrol ve Veri Ayarları")

        mode_key = st.radio(
            "Çalışma Modu Seçin",
            options=list(MODES.keys()),
            format_func=lambda k: MODES[k].short_title,
            index=0,
        )
        cfg = get_mode_config(mode_key)
        st.caption(cfg.description)

        with st.expander("📐 Aktif Mod Parametreleri", expanded=False):
            st.markdown(
                f"- **Sıcaklık Aralığı:** `{cfg.temp_range[0]:.1f} – {cfg.temp_range[1]:.1f} °C`\n"
                f"- **Nem Aralığı:** `%{cfg.hum_range[0]:.1f} – %{cfg.hum_range[1]:.1f}`\n"
                f"- **Sabit Sıcaklık Eşikleri:** `{cfg.crisp_temp_thresholds[0]} / {cfg.crisp_temp_thresholds[1]} °C`\n"
                f"- **Sabit Nem Eşikleri:** `%{cfg.crisp_hum_thresholds[0]} / %{cfg.crisp_hum_thresholds[1]}`\n"
                f"- **Durulaştırma:** `Centroid (Ağırlık Merkezi)`"
            )

        st.divider()
        st.subheader("📂 Veri Seti Kaynağı")

        uploaded_file = st.file_uploader(
            "UCI (.txt / .csv) Dosyası Yükle",
            type=["txt", "csv"],
            help="Yüklenmezse data/ klasöründeki UCI Occupancy Detection dosyaları otomatik kullanılır.",
        )

        local_files = list_local_data_files(DEFAULT_DATA_DIR)
        selected_local: Path | None = None
        use_synthetic = False

        if uploaded_file is None:
            if local_files:
                options = [f.name for f in local_files] + ["Yedek Sentetik Örnek Veri"]
                choice = st.selectbox("Yerel Veri Dosyası (`data/`)", options=options, index=0)
                if choice == "Yedek Sentetik Örnek Veri":
                    use_synthetic = True
                else:
                    selected_local = next(f for f in local_files if f.name == choice)
            else:
                st.info("`data/` klasöründe dosya bulunamadı; yedek sentetik veri aktif.")
                use_synthetic = True

        if uploaded_file is not None:
            try:
                bundle = cached_load_uploaded_bytes(uploaded_file.getvalue(), uploaded_file.name)
            except Exception as exc:
                st.error(f"Dosya okunamadı: {exc}")
                bundle = cached_fallback_bundle(mode_key)
        elif selected_local is not None and not use_synthetic:
            try:
                bundle = cached_load_local_file(str(selected_local))
            except Exception as exc:
                st.error(f"Yerel dosya okunamadı: {exc}")
                bundle = cached_fallback_bundle(mode_key)
        else:
            bundle = cached_fallback_bundle(mode_key)

        st.divider()
        st.markdown(
            "**Proje Ekibi:**\n"
            "- Hüseyin Fidan (`22118080002`)\n"
            "- Alper Berke Özcan (`22118080031`)"
        )

    return cfg, bundle


def render_tab_live_simulation(cfg: ModeConfig) -> None:
    """Sekme 1: Canlı Simülasyon arayüzünü çizer."""
    st.subheader(f"🎛️ Canlı Bulanık Çıkarım Simülasyonu — {cfg.short_title}")

    temp_state_key = f"sim_temp_{cfg.key}"
    hum_state_key = f"sim_hum_{cfg.key}"
    if temp_state_key not in st.session_state:
        st.session_state[temp_state_key] = cfg.default_temp
    if hum_state_key not in st.session_state:
        st.session_state[hum_state_key] = cfg.default_hum

    st.markdown("##### ⚡ Hazır Ortam Senaryoları")
    preset_cols = st.columns(4)
    for idx, preset in enumerate(cfg.presets):
        with preset_cols[idx]:
            btn_label = f"{preset.name} ({preset.temp:.1f}°C, %{preset.hum:.0f})"
            if full_width_button(
                btn_label,
                key=f"preset_{cfg.key}_{idx}",
                help_text=preset.description,
            ):
                st.session_state[temp_state_key] = float(preset.temp)
                st.session_state[hum_state_key] = float(preset.hum)

    slider_col1, slider_col2 = st.columns(2)
    with slider_col1:
        temp_val = st.slider(
            "🌡️ Ortam Sıcaklığı (°C)",
            min_value=float(cfg.temp_range[0]),
            max_value=float(cfg.temp_range[1]),
            step=0.1,
            key=temp_state_key,
        )
    with slider_col2:
        hum_val = st.slider(
            "💧 Bağıl Nem (%)",
            min_value=float(cfg.hum_range[0]),
            max_value=float(cfg.hum_range[1]),
            step=0.5,
            key=hum_state_key,
        )

    res = evaluate_single(temp=temp_val, hum=hum_val, mode_key=cfg.key)
    diff = res["fuzzy_speed"] - res["crisp_speed"]

    top_left, top_right = st.columns([1.05, 1.35])
    with top_left:
        m1, m2 = st.columns(2)
        m1.metric(
            "🌀 Bulanık Fan Hızı (Mamdani)",
            f"%{res['fuzzy_speed']:.2f}",
            delta=f"{diff:+.2f} puan (Sabit Eşik'e göre)",
        )
        m2.metric(
            "🪜 Sabit Eşikli Fan Hızı",
            f"%{res['crisp_speed']:.0f}",
            delta=f"Kademe: {res['crisp_fan_label']}",
            delta_color="off",
        )
        st.info(
            f"**Sabit Eşik Sınıflandırması:** Sıcaklık `{res['crisp_temp_label']}` "
            f"ve Nem `{res['crisp_hum_label']}` bölgesinde yer aldığı için sabit kontrolör "
            f"**{res['crisp_fan_label']} (%{res['crisp_speed']:.0f})** kademesini seçer. "
            f"Bulanık motor ise aktif kuralları ağırlık merkezi (`centroid`) ile birleştirerek "
            f"**%{res['fuzzy_speed']:.2f}** yumuşak çıktısını üretir."
        )
    with top_right:
        render_plotly(
            make_gauge_figure(res["fuzzy_speed"], res["crisp_speed"]),
            key=f"gauge_{cfg.key}",
        )

    in_col1, in_col2 = st.columns(2)
    with in_col1:
        render_plotly(
            make_input_membership_figure(
                universe=res["temp_universe"],
                curves=res["temp_mf_curves"],
                memberships=res["temp_memberships"],
                current_val=res["temp_clipped"],
                title="Sıcaklık Üyelik Fonksiyonları (trimf)",
                x_label="Sıcaklık (°C)",
                crisp_thresholds=cfg.crisp_temp_thresholds,
            ),
            key=f"temp_mf_{cfg.key}",
        )
    with in_col2:
        render_plotly(
            make_input_membership_figure(
                universe=res["hum_universe"],
                curves=res["hum_mf_curves"],
                memberships=res["hum_memberships"],
                current_val=res["hum_clipped"],
                title="Bağıl Nem Üyelik Fonksiyonları (trimf)",
                x_label="Bağıl Nem (%)",
                crisp_thresholds=cfg.crisp_hum_thresholds,
            ),
            key=f"hum_mf_{cfg.key}",
        )

    render_plotly(make_output_mamdani_figure(res), key=f"out_mf_{cfg.key}")

    st.markdown("##### 📋 9 Kuralın Anlık Ateşlenme Tablosu ve Çubuk Grafiği")
    rule_col1, rule_col2 = st.columns([1.15, 1.0])
    with rule_col1:
        rules_df = pd.DataFrame(
            [
                {
                    "Kural": r["rule_id"],
                    "Sıcaklık": r["temp_term"],
                    "Nem": r["hum_term"],
                    "Çıktı Sınıfı": r["fan_term"],
                    "μ(Sıcaklık)": round(r["temp_degree"], 4),
                    "μ(Nem)": round(r["hum_degree"], 4),
                    "Ateşlenme min(μT, μN)": round(r["firing_strength"], 4),
                }
                for r in res["rule_firings"]
            ]
        )
        render_df(rules_df)
    with rule_col2:
        render_plotly(make_rule_bar_figure(res["rule_firings"]), key=f"rule_bar_{cfg.key}")


def render_tab_dataset_comparison(cfg: ModeConfig, bundle: DatasetBundle) -> None:
    """Sekme 2: UCI Veri Seti ve Sabit Eşik Karşılaştırması arayüzünü çizer."""
    st.subheader("📊 UCI Occupancy Detection Veri Seti ve Geçiş Kararlılığı Analizi")

    summary = summarize_dataset(bundle)
    if bundle.is_fallback:
        st.warning(
            f"**Veri Kaynağı:** `{summary['source_name']}` — `data/` klasöründe UCI dosyası "
            "bulunamadığı veya sentetik veri seçildiği için örnek seri kullanılıyor."
        )
    else:
        st.success(
            f"**Aktif Veri Kaynağı:** `{summary['source_name']}` "
            f"(`{summary['row_count']:,}` temizlenmiş ölçüm kaydı)."
        )

    if cfg.key == "wide" and not bundle.is_fallback:
        st.info(
            "💡 **İpucu:** UCI ofis verisi dar bir sıcaklık (`~19–24.5 °C`) ve nem (`~%16–40`) "
            "bandında değişir. Ofis içi hassas eşik geçişlerini incelemek için sol menüden "
            "**Mod 2: UCI Ofis (18–26 °C, %15–45)** modunu da seçebilirsiniz."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Kayıt", f"{summary['row_count']:,}")
    c2.metric(
        "Sıcaklık (Ort / Min–Maks)",
        f"{summary['temp_mean']:.2f} °C",
        f"{summary['temp_min']:.1f} – {summary['temp_max']:.1f} °C",
        delta_color="off",
    )
    c3.metric(
        "Bağıl Nem (Ort / Min–Maks)",
        f"%{summary['hum_mean']:.2f}",
        f"%{summary['hum_min']:.1f} – %{summary['hum_max']:.1f}",
        delta_color="off",
    )
    occ_text = (
        f"%{summary['occupancy_ratio']:.1f} Doluluk"
        if summary["occupancy_ratio"] is not None
        else "Doluluk Sütunu Yok"
    )
    c4.metric(
        "Zaman Aralığı",
        f"{pd.Timestamp(summary['start_date']).strftime('%Y-%m-%d')}",
        occ_text,
        delta_color="off",
    )

    df = bundle.df
    n_rows = len(df)
    default_end = min(n_rows - 1, 1200)

    if n_rows > 2:
        win_start, win_end = st.slider(
            "🔎 İncelenecek Zaman Penceresi (Kayıt İndeksi Aralığı)",
            min_value=0,
            max_value=n_rows - 1,
            value=(0, default_end),
            step=1,
        )
        if win_end <= win_start:
            win_end = min(win_start + 1, n_rows - 1)
    else:
        win_start, win_end = 0, max(0, n_rows - 1)

    fuzzy_all, crisp_all = cached_evaluate_dataset(
        df["Temperature"].to_numpy(dtype=float),
        df["Humidity"].to_numpy(dtype=float),
        cfg.key,
    )

    sub_df = df.iloc[win_start : win_end + 1].copy()
    sub_fuzzy = fuzzy_all[win_start : win_end + 1]
    sub_crisp = crisp_all[win_start : win_end + 1]
    sub_df["Bulanık Fan Hızı (%)"] = np.round(sub_fuzzy, 3)
    sub_df["Sabit Eşik Fan Hızı (%)"] = sub_crisp

    # 1) Fan hızı karşılaştırma zaman serisi grafiği
    fan_fig = go.Figure()
    fan_fig.add_trace(
        go.Scatter(
            x=sub_df["date"],
            y=sub_crisp,
            mode="lines",
            name="Sabit Eşikli Fan Hızı (%)",
            line=dict(color="#ef4444", width=1.8, shape="hv"),
            opacity=0.82,
        )
    )
    fan_fig.add_trace(
        go.Scatter(
            x=sub_df["date"],
            y=sub_fuzzy,
            mode="lines",
            name="Bulanık Mantık Fan Hızı (%)",
            line=dict(color="#2563eb", width=2.4),
        )
    )
    fan_fig.update_layout(
        title=f"Bulanık Mantık vs. Sabit Eşik Fan Hızı Zaman Serisi (Kayıt {win_start} – {win_end})",
        xaxis_title="Zaman",
        yaxis=dict(title="Fan Hızı (%)", range=[0, 102]),
        height=390,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    render_plotly(fan_fig, key=f"ts_fan_{cfg.key}")

    # 2) Çift eksenli Sıcaklık & Nem zaman serisi grafiği
    env_fig = make_subplots(specs=[[{"secondary_y": True}]])
    env_fig.add_trace(
        go.Scatter(
            x=sub_df["date"],
            y=sub_df["Temperature"],
            mode="lines",
            name="Sıcaklık (°C)",
            line=dict(color="#ea580c", width=2),
        ),
        secondary_y=False,
    )
    env_fig.add_trace(
        go.Scatter(
            x=sub_df["date"],
            y=sub_df["Humidity"],
            mode="lines",
            name="Bağıl Nem (%)",
            line=dict(color="#0891b2", width=2),
        ),
        secondary_y=True,
    )
    for t_thr in cfg.crisp_temp_thresholds:
        env_fig.add_hline(
            y=t_thr,
            line_dash="dot",
            line_color="rgba(234, 88, 12, 0.55)",
            secondary_y=False,
        )
    for h_thr in cfg.crisp_hum_thresholds:
        env_fig.add_hline(
            y=h_thr,
            line_dash="dash",
            line_color="rgba(8, 145, 178, 0.45)",
            secondary_y=True,
        )

    env_fig.update_layout(
        title="Ortam Sıcaklığı ve Bağıl Nem Zaman Serisi (Sabit Eşik Çizgileriyle)",
        xaxis_title="Zaman",
        height=360,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    env_fig.update_yaxes(title_text="Sıcaklık (°C)", secondary_y=False)
    env_fig.update_yaxes(title_text="Bağıl Nem (%)", secondary_y=True)
    render_plotly(env_fig, key=f"ts_env_{cfg.key}")

    # 3) Geçiş kararlılığı karşılaştırma tablosu
    st.markdown("##### 🛡️ Geçiş Kararlılığı Karşılaştırma Tablosu (Seçili Zaman Penceresi)")
    stability_df = build_stability_comparison_df(sub_fuzzy, sub_crisp, jump_threshold=15.0)
    render_df(stability_df)

    with st.expander("📄 İşlenmiş Zaman Serisi Veri Önizlemesi (İlk 100 Satır)"):
        render_df(sub_df.head(100))


def render_tab_rules_and_surface(cfg: ModeConfig) -> None:
    """Sekme 3: 3x3 Kural Tablosu, Sabit Eşik Açıklaması, 3B Yüzey ve 2B Isı Haritası."""
    st.subheader(f"🧊 Kural Matrisi ve 3B Kontrol Yüzeyi — {cfg.short_title}")

    info_col1, info_col2 = st.columns([1.05, 1.25])
    with info_col1:
        st.markdown("##### 📐 3×3 Mamdani Bulanık Kural Matrisi (`VE / min`)")
        rule_matrix_df = build_rule_matrix_df()
        render_df(rule_matrix_df, hide_index=False)

    with info_col2:
        st.markdown("##### 🪜 Sabit Eşikli (Crisp) Karşılaştırma Modeli Açıklaması")
        t_low, t_high = cfg.crisp_temp_thresholds
        h_low, h_high = cfg.crisp_hum_thresholds
        st.markdown(
            f"- **Sıcaklık Bölgeleri:** `< {t_low} °C` → **Soğuk** | "
            f"`{t_low} – {t_high} °C` → **Normal** | `>= {t_high} °C` → **Sıcak**\n"
            f"- **Nem Bölgeleri:** `< %{h_low}` → **Düşük** | "
            f"`%{h_low} – %{h_high}` → **Orta** | `>= %{h_high}` → **Yüksek**\n"
            f"- **Sabit Fan Hızı Kademeleri:** **Yavaş = `%{CRISP_FAN_LEVELS['Yavaş']:.0f}`**, "
            f"**Orta = `%{CRISP_FAN_LEVELS['Orta']:.0f}`**, "
            f"**Hızlı = `%{CRISP_FAN_LEVELS['Hızlı']:.0f}`** (3×3 kural tablosunun aynı mantıksal eşleşmesiyle)\n"
            f"- **Çıktı Üyelik Fonksiyonları (`trimf`):** Yavaş `{list(FAN_MFS['Yavaş'])}`, "
            f"Orta `{list(FAN_MFS['Orta'])}`, Hızlı `{list(FAN_MFS['Hızlı'])}` (`Centroid` durulaştırma)"
        )
        st.caption(
            "Sabit eşikli model sınır çizgilerinde basamak şeklinde ani sıçramalar üretirken, "
            "üçgen üyelik fonksiyonlarının örtüşmesi sayesinde Mamdani bulanık kontrol yüzeyi "
            "tüm tanım kümesinde sürekli ve türevlenebilir geçiş sağlar."
        )

    ctrl_col1, ctrl_col2 = st.columns([1, 1])
    with ctrl_col1:
        resolution = st.select_slider(
            "Yüzey Çözünürlüğü (Izgara Boyutu)",
            options=[35, 45, 55, 70],
            value=55,
        )
    with ctrl_col2:
        show_crisp_wire = st.checkbox(
            "3B grafikte Sabit Eşik basamak yüzeyini yarı saydam göster",
            value=False,
        )

    surf = cached_surface(cfg.key, resolution)

    surf_col, heat_col = st.columns(2)
    with surf_col:
        fig_3d = go.Figure()
        fig_3d.add_trace(
            go.Surface(
                x=surf["temp_axis"],
                y=surf["hum_axis"],
                z=surf["fuzzy_surface"],
                colorscale="Turbo",
                cmin=0,
                cmax=100,
                colorbar=dict(title="Fan %", len=0.75),
                name="Bulanık Yüzey",
                hovertemplate=(
                    "Sıcaklık: %{x:.2f} °C<br>"
                    "Nem: %%{y:.2f}<br>"
                    "Bulanık Fan Hızı: %%{z:.2f}<extra></extra>"
                ),
            )
        )
        if show_crisp_wire:
            fig_3d.add_trace(
                go.Surface(
                    x=surf["temp_axis"],
                    y=surf["hum_axis"],
                    z=surf["crisp_surface"],
                    opacity=0.38,
                    showscale=False,
                    colorscale="Greys",
                    name="Sabit Eşik Yüzeyi",
                )
            )

        fig_3d.update_layout(
            title="Etkileşimli 3B Bulanık Kontrol Yüzeyi",
            scene=dict(
                xaxis_title="Sıcaklık (°C)",
                yaxis_title="Bağıl Nem (%)",
                zaxis=dict(title="Fan Hızı (%)", range=[0, 100]),
                camera=dict(eye=dict(x=-1.55, y=-1.55, z=1.15)),
            ),
            height=500,
            margin=dict(l=10, r=10, t=48, b=15),
        )
        render_plotly(fig_3d, key=f"surf3d_{cfg.key}")

    with heat_col:
        fig_hm = go.Figure(
            go.Heatmap(
                x=surf["temp_axis"],
                y=surf["hum_axis"],
                z=surf["fuzzy_surface"],
                colorscale="Turbo",
                zmin=0,
                zmax=100,
                colorbar=dict(title="Fan %"),
                hovertemplate=(
                    "Sıcaklık: %{x:.2f} °C<br>"
                    "Nem: %%{y:.2f}<br>"
                    "Bulanık Fan Hızı: %%{z:.2f}<extra></extra>"
                ),
            )
        )
        for t_thr in cfg.crisp_temp_thresholds:
            fig_hm.add_vline(x=t_thr, line_dash="dash", line_color="white", line_width=1.8)
        for h_thr in cfg.crisp_hum_thresholds:
            fig_hm.add_hline(y=h_thr, line_dash="dash", line_color="white", line_width=1.8)

        fig_hm.update_layout(
            title="2B Bulanık Fan Hızı Isı Haritası (Beyaz Çizgiler: Sabit Eşikler)",
            xaxis_title="Sıcaklık (°C)",
            yaxis_title="Bağıl Nem (%)",
            height=500,
            margin=dict(l=20, r=20, t=48, b=20),
        )
        render_plotly(fig_hm, key=f"heatmap_{cfg.key}")


def main() -> None:
    st.set_page_config(
        page_title="Bulanık Mantık ile Akıllı Fan Hızı Kontrolü",
        page_icon="🌀",
        layout="wide",
    )
    st.title("🌀 Bulanık Mantık ile Sıcaklık ve Neme Dayalı Akıllı Fan Hızı Kontrolü")
    st.caption(
        "Mamdani Bulanık Çıkarım Sistemi (`scikit-fuzzy`) • "
        "Hüseyin Fidan (22118080002) & Alper Berke Özcan (22118080031)"
    )

    cfg, bundle = render_sidebar()

    tab1, tab2, tab3 = st.tabs(
        [
            "🎛️ 1. Canlı Simülasyon",
            "📊 2. Veri Seti ve Sabit Eşik Karşılaştırması",
            "🧊 3. Kural Tablosu ve 3B Kontrol Yüzeyi",
        ]
    )

    with tab1:
        render_tab_live_simulation(cfg)
    with tab2:
        render_tab_dataset_comparison(cfg, bundle)
    with tab3:
        render_tab_rules_and_surface(cfg)


if __name__ == "__main__":
    main()
