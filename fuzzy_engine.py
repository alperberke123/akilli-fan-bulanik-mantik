"""
Bulanık Mantık ile Sıcaklık ve Neme Dayalı Akıllı Fan Hızı Kontrolü
Mamdani Bulanık Çıkarım Motoru, Vektörlü Hesaplayıcı ve Sabit Eşikli Karşılaştırma Modeli.

Öğrenciler:
- Hüseyin Fidan (22118080002)
- Alper Berke Özcan (22118080031)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Ortak Çıktı: Fan Hızı (%0 - %100)
FAN_RANGE: tuple[float, float] = (0.0, 100.0)
FAN_STEP: float = 0.05

FAN_MFS: dict[str, tuple[float, float, float]] = {
    "Yavaş": (0.0, 0.0, 45.0),
    "Orta": (25.0, 50.0, 75.0),
    "Hızlı": (55.0, 100.0, 100.0),
}

CRISP_FAN_LEVELS: dict[str, float] = {
    "Yavaş": 20.0,
    "Orta": 50.0,
    "Hızlı": 85.0,
}

TEMP_TERMS: tuple[str, str, str] = ("Soğuk", "Normal", "Sıcak")
HUM_TERMS: tuple[str, str, str] = ("Düşük", "Orta", "Yüksek")
FAN_TERMS: tuple[str, str, str] = ("Yavaş", "Orta", "Hızlı")

# 9 Kural Tabanı (Mamdani, VE / min operatörü)
RULES: tuple[tuple[str, str, str, str], ...] = (
    ("K1", "Soğuk", "Düşük", "Yavaş"),
    ("K2", "Soğuk", "Orta", "Yavaş"),
    ("K3", "Soğuk", "Yüksek", "Orta"),
    ("K4", "Normal", "Düşük", "Yavaş"),
    ("K5", "Normal", "Orta", "Orta"),
    ("K6", "Normal", "Yüksek", "Hızlı"),
    ("K7", "Sıcak", "Düşük", "Orta"),
    ("K8", "Sıcak", "Orta", "Hızlı"),
    ("K9", "Sıcak", "Yüksek", "Hızlı"),
)


@dataclass(frozen=True)
class PresetScenario:
    """Canlı simülasyon sekmesi için hazır senaryo tanımı."""

    name: str
    description: str
    temp: float
    hum: float


@dataclass(frozen=True)
class ModeConfig:
    """Çalışma modu parametrelerini tutan veri sınıfı."""

    key: str
    title: str
    short_title: str
    description: str
    temp_range: tuple[float, float]
    hum_range: tuple[float, float]
    temp_mfs: dict[str, tuple[float, float, float]]
    hum_mfs: dict[str, tuple[float, float, float]]
    crisp_temp_thresholds: tuple[float, float]
    crisp_hum_thresholds: tuple[float, float]
    default_temp: float
    default_hum: float
    presets: tuple[PresetScenario, ...]


MODES: dict[str, ModeConfig] = {
    "wide": ModeConfig(
        key="wide",
        title="Mod 1 — Geniş Ortam Simülasyonu (10–40 °C, %0–100 Nem)",
        short_title="Mod 1: Geniş Ortam (10–40 °C, %0–100)",
        description=(
            "Konut, sera ve genel iç/dış mekan koşulları için geniş sıcaklık (10–40 °C) "
            "ve bağıl nem (%0–100) aralıklarında çalışan simülasyon modu."
        ),
        temp_range=(10.0, 40.0),
        hum_range=(0.0, 100.0),
        temp_mfs={
            "Soğuk": (10.0, 10.0, 22.0),
            "Normal": (18.0, 24.0, 30.0),
            "Sıcak": (26.0, 40.0, 40.0),
        },
        hum_mfs={
            "Düşük": (0.0, 0.0, 45.0),
            "Orta": (30.0, 50.0, 70.0),
            "Yüksek": (55.0, 100.0, 100.0),
        },
        crisp_temp_thresholds=(20.0, 28.0),
        crisp_hum_thresholds=(38.0, 62.0),
        default_temp=24.0,
        default_hum=50.0,
        presets=(
            PresetScenario("Serin & Kuru Sabah", "Düşük sıcaklık ve düşük nem", 15.0, 25.0),
            PresetScenario("Eşik Geçiş Bölgesi", "Sabit eşik sınırına yakın konfor", 20.5, 39.0),
            PresetScenario("Ilık & Bunaltıcı Nem", "Normal sıcaklık, yüksek nem", 24.5, 78.0),
            PresetScenario("Sıcak Yaz Öğlesi", "Yüksek sıcaklık ve yüksek nem", 35.0, 82.0),
        ),
    ),
    "uci": ModeConfig(
        key="uci",
        title="Mod 2 — UCI Ofis Veri Seti Modu (18–26 °C, %15–45 Nem)",
        short_title="Mod 2: UCI Ofis (18–26 °C, %15–45)",
        description=(
            "UCI Occupancy Detection gerçek ofis sensör ölçümlerinin dar çalışma aralığına "
            "(18–26 °C, %15–45 nem) göre kalibre edilmiş hassas kontrol modu."
        ),
        temp_range=(18.0, 26.0),
        hum_range=(15.0, 45.0),
        temp_mfs={
            "Soğuk": (18.0, 18.0, 21.0),
            "Normal": (19.5, 21.5, 23.5),
            "Sıcak": (22.0, 26.0, 26.0),
        },
        hum_mfs={
            "Düşük": (15.0, 15.0, 25.0),
            "Orta": (20.0, 27.0, 34.0),
            "Yüksek": (30.0, 45.0, 45.0),
        },
        crisp_temp_thresholds=(20.2, 22.8),
        crisp_hum_thresholds=(22.5, 32.0),
        default_temp=21.5,
        default_hum=27.0,
        presets=(
            PresetScenario("Sabah Boş Ofis", "Serin ve kuru başlangıç", 19.2, 19.5),
            PresetScenario("Ofis Eşik Sınırı", "Sabit eşik kırılma noktası", 20.3, 22.7),
            PresetScenario("Mesai Ortası", "Dengeli ofis sıcaklığı ve nemi", 21.8, 28.5),
            PresetScenario("Yoğun Toplantı Odası", "Yüksek ofis sıcaklığı ve nemi", 23.8, 37.5),
        ),
    ),
}


def get_mode_config(mode_key: str) -> ModeConfig:
    """Mod anahtarına göre ModeConfig döndürür."""
    if mode_key not in MODES:
        raise KeyError(f"Geçersiz çalışma modu: {mode_key!r}. Beklenen: {list(MODES)}")
    return MODES[mode_key]


def build_universe(bounds: tuple[float, float], step: float = 0.1) -> np.ndarray:
    """Üçgen köşe noktalarını tam yakalayan düzgün aralıklı evren dizisi üretir."""
    low, high = bounds
    count = int(round((high - low) / step)) + 1
    return np.linspace(low, high, count, dtype=float)


def trimf_array(x: np.ndarray, abc: tuple[float, float, float]) -> np.ndarray:
    """
    NumPy 1.x ve 2.x uyumlu, skfuzzy.trimf ile birebir aynı davranan vektörlü üçgen üyelik fonksiyonu.
    Sol omuz (a == b) ve sağ omuz (b == c) durumlarını sıfıra bölme olmadan işler.
    """
    a, b, c = float(abc[0]), float(abc[1]), float(abc[2])
    arr = np.asarray(x, dtype=float)
    y = np.zeros_like(arr, dtype=float)

    if a != b:
        left_mask = (arr >= a) & (arr <= b)
        y[left_mask] = (arr[left_mask] - a) / (b - a)

    if b != c:
        right_mask = (arr >= b) & (arr <= c)
        y[right_mask] = (c - arr[right_mask]) / (c - b)

    y[arr == b] = 1.0
    return y


@lru_cache(maxsize=4)
def _build_skfuzzy_system(mode_key: str) -> tuple[
    ctrl.ControlSystem,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """
    Verilen mod için scikit-fuzzy Mamdani ControlSystem nesnesini ve evren dizilerini oluşturup önbelleğe alır.
    """
    cfg = get_mode_config(mode_key)
    temp_u = build_universe(cfg.temp_range, step=0.05)
    hum_u = build_universe(cfg.hum_range, step=0.05)
    fan_u = build_universe(FAN_RANGE, step=FAN_STEP)

    sicaklik = ctrl.Antecedent(temp_u, "sicaklik")
    nem = ctrl.Antecedent(hum_u, "nem")
    fan_hizi = ctrl.Consequent(fan_u, "fan_hizi", defuzzify_method="centroid")

    temp_mf_curves: dict[str, np.ndarray] = {}
    for term, abc in cfg.temp_mfs.items():
        curve = fuzz.trimf(temp_u, list(abc))
        sicaklik[term] = curve
        temp_mf_curves[term] = curve

    hum_mf_curves: dict[str, np.ndarray] = {}
    for term, abc in cfg.hum_mfs.items():
        curve = fuzz.trimf(hum_u, list(abc))
        nem[term] = curve
        hum_mf_curves[term] = curve

    fan_mf_curves: dict[str, np.ndarray] = {}
    for term, abc in FAN_MFS.items():
        curve = fuzz.trimf(fan_u, list(abc))
        fan_hizi[term] = curve
        fan_mf_curves[term] = curve

    rule_objs = [
        ctrl.Rule(sicaklik[t_term] & nem[h_term], fan_hizi[f_term], label=rule_id)
        for rule_id, t_term, h_term, f_term in RULES
    ]
    control_system = ctrl.ControlSystem(rule_objs)
    return (
        control_system,
        temp_u,
        hum_u,
        fan_u,
        temp_mf_curves,
        hum_mf_curves,
        fan_mf_curves,
    )


def evaluate_crisp_single(temp: float, hum: float, mode_key: str) -> dict[str, Any]:
    """Tek bir (sıcaklık, nem) noktası için sabit eşikli (crisp) kontrol çıktısını hesaplar."""
    cfg = get_mode_config(mode_key)
    t_low, t_high = cfg.crisp_temp_thresholds
    h_low, h_high = cfg.crisp_hum_thresholds

    if temp < t_low:
        t_idx, t_label = 0, "Soğuk"
    elif temp < t_high:
        t_idx, t_label = 1, "Normal"
    else:
        t_idx, t_label = 2, "Sıcak"

    if hum < h_low:
        h_idx, h_label = 0, "Düşük"
    elif hum < h_high:
        h_idx, h_label = 1, "Orta"
    else:
        h_idx, h_label = 2, "Yüksek"

    score = t_idx + h_idx
    if score <= 1:
        f_label = "Yavaş"
    elif score == 2:
        f_label = "Orta"
    else:
        f_label = "Hızlı"

    return {
        "speed": CRISP_FAN_LEVELS[f_label],
        "temp_label": t_label,
        "hum_label": h_label,
        "fan_label": f_label,
    }


def evaluate_crisp_series(
    temps: np.ndarray | pd.Series | list[float],
    hums: np.ndarray | pd.Series | list[float],
    mode_key: str,
) -> np.ndarray:
    """Zaman serisi veya ızgara dizileri için vektörlü sabit eşikli fan hızı hesaplayıcısı."""
    cfg = get_mode_config(mode_key)
    t_arr = np.asarray(temps, dtype=float)
    h_arr = np.asarray(hums, dtype=float)

    t_low, t_high = cfg.crisp_temp_thresholds
    h_low, h_high = cfg.crisp_hum_thresholds

    t_idx = np.where(t_arr < t_low, 0, np.where(t_arr < t_high, 1, 2))
    h_idx = np.where(h_arr < h_low, 0, np.where(h_arr < h_high, 1, 2))
    score = t_idx + h_idx

    return np.where(
        score <= 1,
        CRISP_FAN_LEVELS["Yavaş"],
        np.where(score == 2, CRISP_FAN_LEVELS["Orta"], CRISP_FAN_LEVELS["Hızlı"]),
    ).astype(float)


def evaluate_single(temp: float, hum: float, mode_key: str = "wide") -> dict[str, Any]:
    """
    Tek bir (sıcaklık, nem) girdisi için scikit-fuzzy Mamdani çıkarımını çalıştırır;
    9 kuralın ateşlenme derecelerini, birleşik çıktı üyelik eğrisini ve sabit eşik karşılaştırmasını döndürür.
    """
    cfg = get_mode_config(mode_key)
    (
        control_system,
        temp_u,
        hum_u,
        fan_u,
        temp_mf_curves,
        hum_mf_curves,
        fan_mf_curves,
    ) = _build_skfuzzy_system(mode_key)

    t_clipped = float(np.clip(temp, cfg.temp_range[0], cfg.temp_range[1]))
    h_clipped = float(np.clip(hum, cfg.hum_range[0], cfg.hum_range[1]))

    # 1) scikit-fuzzy ControlSystemSimulation ile Mamdani + Centroid hesaplama
    sim = ctrl.ControlSystemSimulation(control_system)
    sim.input["sicaklik"] = t_clipped
    sim.input["nem"] = h_clipped
    sim.compute()
    fuzzy_speed = float(sim.output["fan_hizi"])

    # 2) Girdi üyelik dereceleri
    temp_memberships = {
        term: float(fuzz.interp_membership(temp_u, temp_mf_curves[term], t_clipped))
        for term in TEMP_TERMS
    }
    hum_memberships = {
        term: float(fuzz.interp_membership(hum_u, hum_mf_curves[term], h_clipped))
        for term in HUM_TERMS
    }

    # 3) 9 kuralın ateşlenme dereceleri (VE = min) ve Mamdani çıktı kesme/birleştirme
    rule_firings: list[dict[str, Any]] = []
    class_strengths: dict[str, float] = {term: 0.0 for term in FAN_TERMS}

    for rule_id, t_term, h_term, f_term in RULES:
        mu_t = temp_memberships[t_term]
        mu_h = hum_memberships[h_term]
        strength = min(mu_t, mu_h)
        class_strengths[f_term] = max(class_strengths[f_term], strength)
        rule_firings.append(
            {
                "rule_id": rule_id,
                "temp_term": t_term,
                "hum_term": h_term,
                "fan_term": f_term,
                "temp_degree": mu_t,
                "hum_degree": mu_h,
                "firing_strength": strength,
                "rule_text": f"EĞER Sıcaklık {t_term} VE Nem {h_term} İSE Fan Hızı {f_term}",
            }
        )

    clipped_consequents = {
        term: np.fmin(class_strengths[term], fan_mf_curves[term]) for term in FAN_TERMS
    }
    aggregated_mf = np.fmax(
        clipped_consequents["Yavaş"],
        np.fmax(clipped_consequents["Orta"], clipped_consequents["Hızlı"]),
    )

    crisp_res = evaluate_crisp_single(temp, hum, mode_key)

    return {
        "mode_key": mode_key,
        "temp_raw": float(temp),
        "hum_raw": float(hum),
        "temp_clipped": t_clipped,
        "hum_clipped": h_clipped,
        "fuzzy_speed": fuzzy_speed,
        "crisp_speed": crisp_res["speed"],
        "crisp_temp_label": crisp_res["temp_label"],
        "crisp_hum_label": crisp_res["hum_label"],
        "crisp_fan_label": crisp_res["fan_label"],
        "temp_universe": temp_u,
        "hum_universe": hum_u,
        "fan_universe": fan_u,
        "temp_mf_curves": temp_mf_curves,
        "hum_mf_curves": hum_mf_curves,
        "fan_mf_curves": fan_mf_curves,
        "temp_memberships": temp_memberships,
        "hum_memberships": hum_memberships,
        "rule_firings": rule_firings,
        "class_strengths": class_strengths,
        "clipped_consequents": clipped_consequents,
        "aggregated_mf": aggregated_mf,
    }


def _vectorized_centroid(x: np.ndarray, mfx_batch: np.ndarray) -> np.ndarray:
    """
    skfuzzy.defuzz(..., 'centroid') ile cebirsel olarak birebir aynı parçalı doğrusal yamuk
    ağırlık merkezi integrali. NumPy 1.x ve 2.x sürümlerinin tamamında np.trapz bağımlılığı olmadan çalışır.
    """
    x1 = x[:-1][None, :]
    x2 = x[1:][None, :]
    dx = x2 - x1

    y1 = mfx_batch[:, :-1]
    y2 = mfx_batch[:, 1:]

    seg_areas = 0.5 * dx * (y1 + y2)
    seg_moments = (dx / 6.0) * (x1 * (2.0 * y1 + y2) + x2 * (y1 + 2.0 * y2))

    total_area = np.sum(seg_areas, axis=1)
    total_moment = np.sum(seg_moments, axis=1)

    out = np.zeros(mfx_batch.shape[0], dtype=float)
    valid = total_area > 0.0
    out[valid] = total_moment[valid] / total_area[valid]
    return out


def evaluate_fuzzy_series(
    temps: np.ndarray | pd.Series | list[float],
    hums: np.ndarray | pd.Series | list[float],
    mode_key: str = "wide",
    chunk_size: int = 2048,
) -> np.ndarray:
    """
    Binlerce zaman serisi kaydı veya yüzey noktası için Mamdani + Centroid fan hızını
    vektörlü olarak hesaplar. Tek nokta scikit-fuzzy çıktısı ile birebir eşleşir.
    """
    cfg = get_mode_config(mode_key)
    _, _, _, fan_u, _, _, fan_mf_curves = _build_skfuzzy_system(mode_key)

    t_flat = np.clip(np.asarray(temps, dtype=float).ravel(), cfg.temp_range[0], cfg.temp_range[1])
    h_flat = np.clip(np.asarray(hums, dtype=float).ravel(), cfg.hum_range[0], cfg.hum_range[1])
    if t_flat.shape != h_flat.shape:
        raise ValueError("Sıcaklık ve nem dizilerinin boyutları eşit olmalıdır.")

    n = t_flat.size
    if n == 0:
        return np.array([], dtype=float)

    mu_t = {term: trimf_array(t_flat, cfg.temp_mfs[term]) for term in TEMP_TERMS}
    mu_h = {term: trimf_array(h_flat, cfg.hum_mfs[term]) for term in HUM_TERMS}

    class_alpha: dict[str, np.ndarray] = {
        term: np.zeros(n, dtype=float) for term in FAN_TERMS
    }
    for _, t_term, h_term, f_term in RULES:
        firing = np.minimum(mu_t[t_term], mu_h[h_term])
        class_alpha[f_term] = np.maximum(class_alpha[f_term], firing)

    mf_yavas = fan_mf_curves["Yavaş"][None, :]
    mf_orta = fan_mf_curves["Orta"][None, :]
    mf_hizli = fan_mf_curves["Hızlı"][None, :]

    results = np.empty(n, dtype=float)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        c_yavas = np.minimum(class_alpha["Yavaş"][start:end, None], mf_yavas)
        c_orta = np.minimum(class_alpha["Orta"][start:end, None], mf_orta)
        c_hizli = np.minimum(class_alpha["Hızlı"][start:end, None], mf_hizli)
        agg = np.maximum(c_yavas, np.maximum(c_orta, c_hizli))
        results[start:end] = _vectorized_centroid(fan_u, agg)

    return results


def compute_control_surface(
    mode_key: str = "wide",
    resolution: int = 55,
) -> dict[str, np.ndarray]:
    """
    3B kontrol yüzeyi ve 2B ısı haritası için (Sıcaklık x Nem) ızgarasında
    Bulanık ve Sabit Eşikli fan hızı matrislerini hesaplar.
    """
    cfg = get_mode_config(mode_key)
    temp_axis = np.linspace(cfg.temp_range[0], cfg.temp_range[1], resolution, dtype=float)
    hum_axis = np.linspace(cfg.hum_range[0], cfg.hum_range[1], resolution, dtype=float)

    temp_grid, hum_grid = np.meshgrid(temp_axis, hum_axis)
    fuzzy_grid = evaluate_fuzzy_series(temp_grid.ravel(), hum_grid.ravel(), mode_key=mode_key).reshape(
        temp_grid.shape
    )
    crisp_grid = evaluate_crisp_series(temp_grid.ravel(), hum_grid.ravel(), mode_key=mode_key).reshape(
        temp_grid.shape
    )

    return {
        "temp_axis": temp_axis,
        "hum_axis": hum_axis,
        "temp_grid": temp_grid,
        "hum_grid": hum_grid,
        "fuzzy_surface": fuzzy_grid,
        "crisp_surface": crisp_grid,
    }


def compute_stability_metrics(
    series: np.ndarray | pd.Series | list[float],
    jump_threshold: float = 15.0,
) -> dict[str, float | int]:
    """
    Fan hızı zaman serisi için geçiş kararlılığı metriklerini hesaplar:
    - mean_step_change: Ortalama adım değişimi (% / adım)
    - max_jump: Maks. ani sıçrama (% puan)
    - large_jump_count: >= jump_threshold puan sıçrama sayısı
    - total_variation: Toplam dalgalanma (% puan)
    """
    arr = np.asarray(series, dtype=float).ravel()
    if arr.size <= 1:
        return {
            "mean_step_change": 0.0,
            "max_jump": 0.0,
            "large_jump_count": 0,
            "total_variation": 0.0,
        }

    diffs = np.abs(np.diff(arr))
    return {
        "mean_step_change": float(np.mean(diffs)),
        "max_jump": float(np.max(diffs)),
        "large_jump_count": int(np.sum(diffs >= jump_threshold)),
        "total_variation": float(np.sum(diffs)),
    }


def build_stability_comparison_df(
    fuzzy_series: np.ndarray | pd.Series | list[float],
    crisp_series: np.ndarray | pd.Series | list[float],
    jump_threshold: float = 15.0,
) -> pd.DataFrame:
    """Bulanık mantık ve sabit eşikli modelin kararlılık metriklerini karşılaştırma tablosuna dönüştürür."""
    f_m = compute_stability_metrics(fuzzy_series, jump_threshold=jump_threshold)
    c_m = compute_stability_metrics(crisp_series, jump_threshold=jump_threshold)

    rows = [
        {
            "Kararlılık Metriği": "Ortalama Adım Değişimi (% / adım)",
            "Bulanık Mantık (Mamdani)": f"{float(f_m['mean_step_change']):.4f}",
            "Sabit Eşikli Kontrol": f"{float(c_m['mean_step_change']):.4f}",
            "Fark (Bulanık - Sabit)": f"{float(f_m['mean_step_change']) - float(c_m['mean_step_change']):+.4f}",
        },
        {
            "Kararlılık Metriği": "Maks. Ani Sıçrama (% puan)",
            "Bulanık Mantık (Mamdani)": f"{float(f_m['max_jump']):.2f}",
            "Sabit Eşikli Kontrol": f"{float(c_m['max_jump']):.2f}",
            "Fark (Bulanık - Sabit)": f"{float(f_m['max_jump']) - float(c_m['max_jump']):+.2f}",
        },
        {
            "Kararlılık Metriği": f">={int(jump_threshold)} Puan Sıçrama Sayısı (adet)",
            "Bulanık Mantık (Mamdani)": f"{int(f_m['large_jump_count'])}",
            "Sabit Eşikli Kontrol": f"{int(c_m['large_jump_count'])}",
            "Fark (Bulanık - Sabit)": f"{int(f_m['large_jump_count']) - int(c_m['large_jump_count']):+d}",
        },
        {
            "Kararlılık Metriği": "Toplam Dalgalanma (% puan)",
            "Bulanık Mantık (Mamdani)": f"{float(f_m['total_variation']):.2f}",
            "Sabit Eşikli Kontrol": f"{float(c_m['total_variation']):.2f}",
            "Fark (Bulanık - Sabit)": f"{float(f_m['total_variation']) - float(c_m['total_variation']):+.2f}",
        },
    ]
    return pd.DataFrame(rows)


def build_rule_matrix_df() -> pd.DataFrame:
    """Sekme 3 için 3x3 bulanık kural matrisini DataFrame olarak üretir."""
    matrix: dict[str, dict[str, str]] = {t: {} for t in TEMP_TERMS}
    for _, t_term, h_term, f_term in RULES:
        matrix[t_term][h_term] = f_term

    df = pd.DataFrame.from_dict(matrix, orient="index")
    df = df.loc[list(TEMP_TERMS), list(HUM_TERMS)]
    df.index.name = "Sıcaklık \\ Nem"
    df.columns = [f"Nem: {h}" for h in HUM_TERMS]
    df.index = [f"Sıcaklık: {t}" for t in TEMP_TERMS]
    return df
