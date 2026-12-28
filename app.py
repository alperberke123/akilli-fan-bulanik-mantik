"""
Akıllı Fan • Yerel Streamlit arayüzü
Hüseyin Fidan (22118080002) ve Alper Berke Özcan (22118080031)
Hesaplar fuzzy_engine.py, sensör verileri data_loader.py üzerinden gelir.
"""
from __future__ import annotations

import csv
from base64 import b64encode
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import generate_fallback_dataset, list_local_data_files, load_dataset
from fuzzy_engine import (
    FAN_MFS, HUM_TERMS, MODES, RULES, TEMP_TERMS,
    compute_control_surface, compute_stability_metrics, evaluate_crisp_series,
    evaluate_fuzzy_series, evaluate_single,
)

ROOT = Path(__file__).resolve().parent
TEAL, INK, ORANGE = "#007D73", "#17354B", "#D95A35"
COLORS = ("#4175CA", TEAL, ORANGE)
SURFACE_COLORS = [(0, "#244484"), (.22, "#3C80CC"), (.43, "#19A395"),
                  (.57, "#7ECBB1"), (.70, "#F7CA64"), (.84, "#E8683C"), (1, "#A32A39")]
PAGES = ("Simülasyon", "Veri analizi", "Kontrol yüzeyi")
PROFILES = {"wide": "Geniş ortam", "uci": "UCI ofis"}


def fmt(n, digits=2):
    """Türkçe sayı gösterimi. Hesaplar yuvarlanmamış değerlerle devam eder."""
    return f"{n:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def signed(n):
    return ("−" if n < -0.005 else "+" if n > 0.005 else "") + fmt(abs(n))


def svg_icon(body, viewbox, style_class, color):
    """Streamlit içinde ağ gerektirmeyen yerel vektör görseli."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" fill="{color}">'
           f'{body}</svg>')
    return f'<img alt="" class="{style_class}" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}">'


def fan_icon(*, logo=False):
    """Halka komutu yüzde olarak gösterir. Pervanenin dönüşü temsilidir."""
    blades = "".join(
        f'<path transform="rotate({a})" d="M-4-7 C-20-23 -14-39 3-39 '
        'C18-39 23-29 14-21 Q5-15 6-5 Z"/>'
        for a in range(0, 360, 72)
    )
    center = "#007A6F" if logo else "#16444A"
    rotor = blades + f'<circle r="9" fill="{center}"/><circle r="5"/>'
    return svg_icon(rotor, "-62 -62 124 124", "fan", "#FFFFFF" if logo else "#B1F6E4")


def header():
    # Veri analizinin ve simülasyonun modlarını ayrı tut.
    with st.container(key="mast"):
        brand, nav, profile = st.columns([1, 2.1, 1], vertical_alignment="center")
        with brand:
            st.html(f'<div class="brand"><span>{fan_icon(logo=True)}</span><h1>Akıllı Fan</h1></div>')
        with nav:
            page = st.segmented_control("Ekran", PAGES, default=PAGES[0], required=True,
                                        label_visibility="collapsed", key="navigation", width="stretch")
        with profile:
            group = "analysis" if page == PAGES[1] else "simulation"
            stored = f"profile_{group}"
            default = st.session_state.get(stored, "uci" if group == "analysis" else "wide")
            mode = st.selectbox("Çalışma modu", list(MODES), index=list(MODES).index(default),
                                format_func=lambda k: f"Mod {list(MODES).index(k)+1} · {PROFILES[k]}",
                                label_visibility="collapsed", key="select_" + group)
            st.session_state[stored] = mode
    return page, MODES[mode]


def plot(fig, key, description, *, mini=False):
    config = {"displaylogo": False, "scrollZoom": False, "displayModeBar": False if mini else "hover",
              "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", size=13, color="#455F73"),
        separators=",.", hoverlabel=dict(bgcolor="white", font_size=14),
    )
    st.plotly_chart(fig, theme=None, key=key, width="stretch", config=config, alt=description)


def heading(title, secondary=""):
    st.html(f'<div class="heading"><h2>{title}</h2><span>{secondary}</span></div>')


def table(headers, rows):
    heads = "".join(f"<th>{t}</th>" for t in headers)
    cells = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    st.html(f'<div class="grid-wrap"><table class="readings"><thead><tr>{heads}</tr></thead>'
            f'<tbody>{cells}</tbody></table></div>')


def change_pair(mode, temperature, humidity):
    """Sayı girişlerini ve kaydırıcıları aynı ölçümde tut."""
    st.session_state["pair_" + mode] = (temperature, humidity)
    for i, number in enumerate((temperature, humidity)):
        for widget in ("slider", "number"):
            st.session_state[f"{widget}_{mode}_{i}"] = float(number)


def change_input(mode, index, source):
    values = list(st.session_state["pair_" + mode])
    values[index] = round(st.session_state[f"{source}_{mode}_{index}"], 1)
    change_pair(mode, *values)


def presets(cfg):
    wide = cfg.key == "wide"
    names = (["Serin ve kuru", "Eşik bölgesi", "Ilık ve nemli", "Sıcak yaz"]
             if wide else ["Boş ofis", "Eşik bölgesi", "Mesai", "Toplantı"])
    choices = [(name, p.temp, p.hum) for name, p in zip(names, cfg.presets)]
    if wide:
        choices.insert(2, ("Dört kural", 28.0, 60.0))
    else:
        choices.insert(2, ("Dört kural", 22.5, 32.0))
    default = (cfg.default_temp, cfg.default_hum)
    pair = st.session_state.setdefault("pair_" + cfg.key, default)
    with st.container(key="presets", horizontal=True, vertical_alignment="center", gap="xsmall"):
        st.html('<div class="eyelabel">Senaryolar</div>', width="content")
        for i, (name, t, h) in enumerate(choices):
            active = (t, h) == pair
            st.button(name, type="primary" if active else "secondary", key=f"p_{cfg.key}_{i}",
                      on_click=change_pair, args=(cfg.key, t, h),
                      help=f"{fmt(t, 1)} °C, %{fmt(h, 1)} nem")
        st.button("Sıfırla", key="reset", type="tertiary", on_click=change_pair,
                  args=(cfg.key, *default), help="Başlangıç değerlerine dön")


def controls(cfg):
    icons = [
        '<path d="M9 13.1V5a3 3 0 0 1 6 0v8.1a5 5 0 1 1-6 0Z"/><path d="M12 9v8"/><circle cx="12" cy="17" r="1"/>',
        '<path d="M12 2C9 7 5 11 5 15a7 7 0 0 0 14 0c0-4-4-8-7-13Z"/><path d="M9 15q0 3 3 3"/>'
    ]
    mode = cfg.key
    pair = st.session_state["pair_" + mode]
    sliders = [("Sıcaklık", cfg.temp_range, "°C", 0.1),
               ("Bağıl nem", cfg.hum_range, "%", 0.1)]
    with st.container(key="controls"):
        for i, (name, bounds, unit, step) in enumerate(sliders):
            for kind in ("number", "slider"):
                st.session_state.setdefault(f"{kind}_{mode}_{i}", float(pair[i]))
            left, right = st.columns([2.5, 1.2], vertical_alignment="center", wrap=False)
            with left:
                color = "#D05E3B" if i == 0 else "#296EC0"
                art = svg_icon(f'<g stroke="{color}" stroke-width="2" stroke-linecap="round" '
                               f'stroke-linejoin="round">{icons[i]}</g>', "0 0 24 24", "sensor", "none")
                st.html(f'<div class="input-name">{art}{name} <small>({unit})</small></div>')
            with right:
                st.number_input(f"{name} ({unit})", *bounds, step=step, format="%.1f",
                                key=f"number_{mode}_{i}", label_visibility="collapsed",
                                on_change=change_input, args=(mode, i, "number"))
            st.slider(name, *bounds, step=step, format="%.1f", key=f"slider_{mode}_{i}",
                      label_visibility="collapsed", on_change=change_input, args=(mode, i, "slider"))
    return pair


def result_panel(res):
    speed, crisp = res["fuzzy_speed"], res["crisp_speed"]
    # Süre sadece animasyona aittir. Devir/dakika veya motor gücü ölçülmez.
    period = 42 / max(speed, 1)
    st.html(f"""
        <div class="output" style="--period:{period:.3f}s">
          <div class="rotor" style="--progress:{speed}%">{fan_icon()}</div>
          <div class="readout" aria-live="polite">
            <div class="speed-label">Bulanık fan hızı</div>
            <div class="speed"><span>%</span>{fmt(speed)}</div>
            <div class="compare"><span>Sabit eşik</span><b>%{fmt(crisp, 0)}</b></div>
            <div class="compare"><span>Fark</span><b>{signed(speed-crisp)} puan</b></div>
          </div>
        </div>""")


def membership(res, kind, title):
    """İki girişin kesişimlerini ve Mamdani çıkış alanını aynı ölçekte göster."""
    output = kind == "fan"
    x = res[kind + "_universe"]
    curves = res[kind + "_mf_curves"]
    degrees = res["class_strengths"] if output else res[kind + "_memberships"]
    current = res["fuzzy_speed"] if output else res[kind + "_clipped"]
    value = fmt(current, 1) + " °C" if kind == "temp" else "%" + fmt(current, 2 if output else 1)
    ticks = [10, 15, 20, 25, 30, 35, 40] if kind == "temp" else [0, 20, 40, 60, 80, 100]
    if res["mode_key"] == "uci" and not output:
        ticks = [18, 20, 22, 24, 26] if kind == "temp" else [15, 20, 25, 30, 35, 40, 45]
    with st.container(key="graph_" + kind):
        st.html(f'<div class="graph-head"><b>{title}</b><span>{value}</span></div>')
        fig = go.Figure()
        if output:
            fig.add_trace(go.Scatter(x=x, y=res["aggregated_mf"], mode="lines", name="Birleşik alan",
                fill="tozeroy", fillcolor="rgba(0,151,135,0.21)", line=dict(width=2, color=TEAL),
                hovertemplate="Birleşik alan %{y:.3f}<extra></extra>"))
        legend = ""
        for (term, curve), color in zip(curves.items(), COLORS):
            val = degrees[term]
            legend += (f'<div class="legend-entry"><span><i style="background:{color}"></i>{term}</span>'
                       f'<strong>{fmt(val, 4)}</strong></div>')
            fig.add_trace(go.Scatter(x=x, y=curve, mode="lines", name=term,
                line=dict(color=color, width=2 if output else 2.7, dash="dot" if output else "solid"),
                hovertemplate=term + " %{y:.3f}<extra></extra>"))
            if not output and val > 0:
                fig.add_trace(go.Scatter(x=[current], y=[val], mode="markers", hoverinfo="skip",
                    marker=dict(size=10, color=color, line=dict(color="white", width=1.6))))
        fig.add_vline(x=current, line_width=2.2 if output else 1.5,
                      line_color=INK, line_dash="solid" if output else "dash", layer="below")
        fig.update_layout(
            showlegend=False, height=145, margin=dict(l=31, r=15, t=6, b=25),
            hovermode="x unified", dragmode=False,
            xaxis=dict(tickvals=ticks, showgrid=False, fixedrange=True, zeroline=False,
                       range=[x[0]-.017*np.ptp(x), x[-1]+.017*np.ptp(x)]),
            yaxis=dict(range=[-0.04, 1.06], tickvals=[0, .5, 1], fixedrange=True,
                       gridcolor="#DFE8EC", zerolinecolor="#B9C9D2"),
        )
        plot(fig, "plot_" + kind, title + " üyelik fonksiyonları", mini=True)
        st.html('<div class="legend">' + legend + '</div>')


def live_rules(res):
    active = [r for r in res["rule_firings"] if r["firing_strength"] > 0]
    names = " · ".join(f'{r["rule_id"]}  {fmt(r["firing_strength"], 4)}' for r in active)
    with st.expander(f'{len(active)} etkin kural     /     {names}', key="active_rules"):
        all_rules = st.toggle("Sıfır değerli kuralları da göster", key="show_all")
        rows = []
        for r in res["rule_firings"] if all_rules else active:
            power = r["firing_strength"]
            rows.append([r["rule_id"], r["temp_term"] + " · " + fmt(r["temp_degree"], 4),
                         r["hum_term"] + " · " + fmt(r["hum_degree"], 4), r["fan_term"],
                         f'<div class="power"><meter min="0" max="1" value="{power}"></meter>'
                         f'<b>{fmt(power, 4)}</b></div>'])
        table(["Kural", "Sıcaklık", "Bağıl nem", "Sonuç", "Güç (min)"], rows)
        # Örnek hesapları sabit sayılar yerine güncel kural tablosundan al.
        r = max(active, key=lambda row: row["firing_strength"])
        groups = {term: [item for item in active if item["fan_term"] == term]
                  for term in res["class_strengths"]}
        term = max(groups, key=lambda name: len(groups[name]))
        group = groups[term]
        winner = max(group, key=lambda row: row["firing_strength"])
        if len(group) > 1:
            merge = (f'{term} sonucunu veren {", ".join(item["rule_id"] for item in group)} '
                     f'kuralları arasından en büyük değeri **{winner["rule_id"]}** verir.')
        else:
            merge = f'{term} sonucunu veren tek etkin kural **{winner["rule_id"]}**.'
        st.markdown(
            f'1. **Kural gücü (min)** &ensp; {r["rule_id"]} için {fmt(r["temp_degree"],4)} ve '
            f'{fmt(r["hum_degree"],4)} değerlerinin küçüğünü alırız → **{fmt(r["firing_strength"],4)}**.\n'
            f'2. **Birleştirme (max)** &ensp; {merge} {term} eğrisini **{fmt(winner["firing_strength"],4)}** '
            f'yüksekliğinde keseriz.\n'
            f'3. **Durulaştırma** &ensp; Kesilmiş eğrilerin her noktada en üstte kalan kısımları taralı '
            f'alanı oluşturur. Bu alanın ağırlık merkezi fan hızını verir → **%{fmt(res["fuzzy_speed"])}**.'
        )
        st.caption(f'Sabit eşik · {res["crisp_temp_label"]} hava, '
                   f'{res["crisp_hum_label"].lower()} nem → {res["crisp_fan_label"]} '
                   f'(%{res["crisp_speed"]:.0f})')


def live(cfg):
    presets(cfg)
    left, right = st.columns([1.1, 1], gap="small")
    with left:
        t, h = controls(cfg)
    res = evaluate_single(t, h, cfg.key)
    with right:
        result_panel(res)
    heading("Üyelik fonksiyonları", "Dikey çizgiler seçilen değerleri ve ağırlık merkezini gösterir.")
    for col, (kind, title) in zip(st.columns(3), [("temp", "Sıcaklık"), ("hum", "Bağıl nem"),
                                                 ("fan", "Fan hızı")]):
        with col:
            membership(res, kind, title)
    live_rules(res)


# İkinci ekranda verileri ve karşılaştırmayı yalnızca gerektiğinde hesapla.
@st.cache_data(show_spinner=False, max_entries=6)
def local_data(path, mtime):
    return load_dataset(path).df


@st.cache_data(show_spinner=False, max_entries=3)
def uploaded_data(content):
    return load_dataset(content).df


@st.cache_data(show_spinner=False, max_entries=8)
def commands(temps, hums, mode):
    fuzzy = evaluate_fuzzy_series(temps, hums, mode, chunk_size=256)
    crisp = evaluate_crisp_series(temps, hums, mode)
    return fuzzy, crisp


def data_source(cfg):
    files = {f.name: f for f in list_local_data_files()}
    sample, upload = "Sentetik örnek", "Dosya yükle…"
    source, window = st.columns([1, 1.45], vertical_alignment="bottom")
    with source:
        options = [*files, sample, upload]
        old = st.session_state.get("data_source", options[0])
        choice = st.selectbox("Veri kaynağı", options,
                              index=options.index(old) if old in options else 0, key="file")
        st.session_state.data_source = choice
    with window:
        ranges = ["Tüm kayıtlar", "İlk 1.201 kayıt", "Aralık seç"]
        period = st.segmented_control("İncelenen aralık", ranges, default=ranges[0],
                                      required=True, key="period", width="stretch")
    try:
        if choice == sample:
            st.warning("Bu seçim 960 sentetik örnek içerir. Gerçek UCI sonuçları için bir veri dosyası seçin.")
            df = generate_fallback_dataset(n_points=960, mode_key=cfg.key)
        elif choice == upload:
            selected = st.file_uploader("Temperature ve Humidity sütunlarını içeren CSV veya TXT dosyası",
                                        type=["csv", "txt"], key="uploaded")
            if selected is None:
                st.info("Bir dosya seçin veya veri kaynağından yerel bir UCI dosyasına geçin.")
                return None
            df = uploaded_data(selected.getvalue())
            st.caption("Okunabilir tarih yoksa kayıtlar birer dakika aralıkla örnek bir zaman eksenine yerleştirilir.")
        else:
            f = files[choice]
            df = local_data(str(f), f.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        st.error(f"Dosya okunamadı. Sıcaklık ve nem sütunlarını kontrol edin. {exc}")
        return None
    if df.empty or not np.isfinite(df[["Temperature", "Humidity"]].to_numpy(dtype=float)).all():
        st.warning("Ölçümleri kontrol edin. Geçerli sayısal bir sıcaklık ve nem çifti gerekiyor.")
        return None
    last = len(df) - 1
    start, end = 0, last
    if period == ranges[1]:
        end = min(1200, last)
    elif period == ranges[2] and last > 0:
        start, end = st.slider("Kayıt indeksi", 0, last, value=(0, last), step=1,
                               key=f"window_{last}_{choice}")
    return df, start, end


def timeseries(df, fuzzy, fixed, cfg, sensors=False):
    fig = make_subplots(specs=[[{"secondary_y": True}]]) if sensors else go.Figure()
    if sensors:
        for secondary, name, field, color, limits in [
            (False, "Sıcaklık (°C)", "Temperature", ORANGE, cfg.crisp_temp_thresholds),
            (True, "Bağıl nem (%)", "Humidity", COLORS[0], cfg.crisp_hum_thresholds),
        ]:
            fig.add_trace(go.Scatter(x=df.date, y=df[field], mode="markers" if len(df)==1 else "lines", name=name,
                                     line=dict(width=2, color=color)), secondary_y=secondary)
            fig.update_yaxes(title_text=name, secondary_y=secondary, showgrid=False)
            for threshold in limits:
                fig.add_hline(y=threshold, line_dash="dot", line_width=1, line_color=color,
                              opacity=0.65, secondary_y=secondary)
    else:
        for name, values, color, shape in [("Sabit eşik", fixed, ORANGE, "hv"),
                                            ("Bulanık", fuzzy, TEAL, "linear")]:
            fig.add_trace(go.Scatter(x=df.date, y=values, mode="markers" if len(df)==1 else "lines",
                                     name=name, line=dict(width=2.1, color=color, shape=shape),
                                     hovertemplate="%{y:.2f}%<extra>" + name + "</extra>"))
        fig.update_yaxes(title_text="Fan hızı (%)", range=[0, 102], gridcolor="#E4EBEF")
    fig.update_layout(
        height=240, margin=dict(l=12, r=15, t=9, b=9), hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        xaxis=dict(showgrid=False, tickformat="%d.%m<br>%H.%M", hoverformat="%d.%m.%Y %H.%M.%S"),
    )
    plot(fig, "sensors" if sensors else "timeseries", "Ortam ölçümleri" if sensors else "Fan komutları")


def analysis(cfg):
    selection = data_source(cfg)
    if selection is None:
        return
    df, start, end = selection
    with st.spinner("Fan komutları hesaplanıyor…"):
        speeds = commands(df.Temperature.to_numpy(dtype=float), df.Humidity.to_numpy(dtype=float), cfg.key)
    sub = df.iloc[start:end+1]
    fuzzy, fixed = (x[start:end+1] for x in speeds)
    mf, mc = compute_stability_metrics(fuzzy), compute_stability_metrics(fixed)
    times = sub.date.dt.strftime("%d.%m.%Y %H.%M")
    with st.container(key="series"):
        heading(f'{fmt(len(sub),0)} ölçüm, {fmt(len(sub)-1,0)} geçiş',
                f'{times.iloc[0]} – {times.iloc[-1]}')
        timeseries(sub, fuzzy, fixed, cfg)
    with st.container(key="metrics"):
        heading("Geçiş karşılaştırması", "En az 15 puanlık değişimler büyük sıçrama sayılır.")
        metrics = [("large_jump_count", "Büyük sıçrama (adet)", 0),
                   ("max_jump", "En büyük adım (puan)", 2),
                   ("mean_step_change", "Ortalama mutlak adım (puan)", 4),
                   ("total_variation", "Toplam değişim (puan)", 2)]
        table(["Ölçüt", "Bulanık", "Sabit eşik", "Fark"], [
            [label, fmt(mf[k], digits), fmt(mc[k], digits), fmt(mf[k] - mc[k], digits)]
            for k, label, digits in metrics])
    with st.expander("Sıcaklık, nem ve ölçüm tablosu"):
        st.caption(f'Ortalama sıcaklık {fmt(sub.Temperature.mean())} °C · '
                   f'Ortalama bağıl nem %{fmt(sub.Humidity.mean())} · Kayıt aralığı {start}–{end}')
        timeseries(sub, fuzzy, fixed, cfg, sensors=True)
        rows = sub.copy()
        rows["Bulanık (%)"] = fuzzy
        rows["Sabit eşik (%)"] = fixed
        st.dataframe(rows, width="stretch", height=280)
        st.download_button("Sonuçları CSV olarak indir",
            rows.to_csv(index=False, float_format="%.6f").encode("utf-8-sig"),
            file_name="fan-sonuclari.csv", mime="text/csv")
    st.caption("Veri analizi kendi mod seçimini saklar. Ölçülen sıcaklık ve nemden iki ayrı fan komutu hesaplanır.")

@st.cache_data(show_spinner=False, max_entries=8)
def grid(mode, n):
    return compute_control_surface(mode, n)


def surface(cfg):
    res, overlay = st.columns([1.2, 1], vertical_alignment="bottom")
    with res:
        n = st.segmented_control("Izgara çözünürlüğü", [35, 45, 55, 70], default=55,
                                 format_func=lambda x: f"{x} × {x}", key="resolution",
                                 width="stretch", required=True)
    with overlay:
        show_fixed = st.toggle("Sabit eşik yüzeyini de göster", key="overlay")
    data = grid(cfg.key, n)
    t, h = data["temp_axis"], data["hum_axis"]
    args = dict(x=t, y=h, z=data["fuzzy_surface"], colorscale=SURFACE_COLORS,
                colorbar=dict(title="Fan %", thickness=12, len=.85),
                hovertemplate="%{x:.2f} °C · Nem %%{y:.1f}<br>Fan %%{z:.2f}<extra></extra>")
    a, b = st.columns(2)
    with a, st.container(key="surface"):
        heading("3B kontrol yüzeyi", f"{fmt(n*n,0)} nokta")
        fig = go.Figure(go.Surface(**args, cmin=0, cmax=100))
        if show_fixed:
            fig.add_trace(go.Surface(x=t, y=h, z=data["crisp_surface"], colorscale="Greys",
                           opacity=.42, showscale=False,
                           hovertemplate="Sabit eşik %%{z:.0f}<extra></extra>"))
        fig.update_layout(height=370, margin=dict(l=0,r=4,t=0,b=0),
                          scene=dict(xaxis=dict(title="Sıcaklık (°C)", nticks=5),
                                     yaxis=dict(title="Nem (%)", nticks=5),
                                     aspectmode="manual", aspectratio=dict(x=1.15, y=1.1, z=.85),
                                     zaxis=dict(title="Fan hızı (%)", range=[0,100],
                                                tickvals=[20, 40, 60, 80, 100]),
                                     camera=dict(eye=dict(x=-1.57, y=-1.93, z=1.27))))
        plot(fig, "3d", "Sıcaklık ve neme göre fan komutu")
        st.caption("Yükseklik fan hızını gösterir. Yüzeyi döndürmek için sürükleyin.")
    with b, st.container(key="heatmap"):
        heading("Isı haritası")
        fig = go.Figure(go.Heatmap(**args, zmin=0, zmax=100))
        for threshold in cfg.crisp_temp_thresholds:
            fig.add_vline(x=threshold, line_dash="dash", line_color="white", line_width=2)
        for threshold in cfg.crisp_hum_thresholds:
            fig.add_hline(y=threshold, line_dash="dash", line_color="white", line_width=2)
        fig.update_layout(height=370, margin=dict(l=20,r=4,t=18,b=10),
                          xaxis_title="Sıcaklık (°C)", yaxis_title="Bağıl nem (%)")
        plot(fig, "plot_heatmap", "Fan komutları ve sabit eşik çizgileri")
        st.caption("Renk fan hızını, kesikli beyaz çizgiler sabit eşikleri gösterir.")
    with st.container(key="matrix"):
        heading("Kural tabanı", "Satırlar sıcaklığı, sütunlar bağıl nemi gösterir.")
        rules = {(t,h): f'<span class="rid">{key}</span>{out}' for key,t,h,out in RULES}
        table(["Sıcaklık / Nem", *[h for h in HUM_TERMS]],
              [[t, *(rules[t,h] for h in HUM_TERMS)] for t in TEMP_TERMS])
    with st.expander("Üyelik üçgenleri ve sabit eşikler"):
        for name, sets in [("Sıcaklık (°C)", cfg.temp_mfs), ("Nem (%)", cfg.hum_mfs), ("Fan (%)", FAN_MFS)]:
            groups = ["**" + term + "** (" + " / ".join(fmt(v,1) for v in points) + ")" for term,points in sets.items()]
            st.markdown(name + " &ensp; " + " · ".join(groups))
        t1, t2 = cfg.crisp_temp_thresholds
        h1, h2 = cfg.crisp_hum_thresholds
        st.write(f'Sabit eşikler sıcaklıkta {fmt(t1,1)} ve {fmt(t2,1)} °C, nemde %{fmt(h1,1)} ve %{fmt(h2,1)}. '
                 'Hız kademeleri %20, %50 ve %85.')

def main():
    st.set_page_config(page_title="Akıllı Fan", page_icon=":material/cyclone:", layout="wide",
                       initial_sidebar_state="collapsed")
    st.html(ROOT / "arayuz.css")
    page, cfg = header()
    if page == PAGES[0]:
        live(cfg)
    elif page == PAGES[1]:
        analysis(cfg)
    else:
        surface(cfg)
    st.html('<footer class="team">Mamdani bulanık kontrolü <span>Hüseyin Fidan · Alper Berke Özcan</span></footer>')


if __name__ == "__main__":
    main()
