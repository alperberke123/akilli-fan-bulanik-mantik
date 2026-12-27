"""
UCI Occupancy Detection Veri Okuyucu, Temizleyici ve Yedek Örnek Veri Üretici.

Öğrenciler:
- Hüseyin Fidan (22118080002)
- Alper Berke Özcan (22118080031)
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

PREFERRED_UCI_FILES: tuple[str, ...] = (
    "datatraining.txt",
    "datatest.txt",
    "datatest2.txt",
)

TEMP_ALIASES: tuple[str, ...] = (
    "temperature",
    "temp",
    "sicaklik",
    "sıcaklık",
    "temp_c",
)

HUM_ALIASES: tuple[str, ...] = (
    "humidity",
    "hum",
    "nem",
    "relative_humidity",
    "rh",
)

DATE_ALIASES: tuple[str, ...] = (
    "date",
    "datetime",
    "timestamp",
    "time",
    "tarih",
)


@dataclass(frozen=True)
class DatasetBundle:
    """Okunan ve temizlenen veri seti ile özet meta bilgilerini taşır."""

    df: pd.DataFrame
    source_name: str
    is_fallback: bool
    raw_rows: int
    clean_rows: int


def list_local_data_files(data_dir: Path | str = DEFAULT_DATA_DIR) -> list[Path]:
    """data/ klasöründeki mevcut .txt ve .csv veri dosyalarını öncelik sırasıyla listeler."""
    folder = Path(data_dir)
    if not folder.exists() or not folder.is_dir():
        return []

    found: list[Path] = []
    seen: set[Path] = set()

    for name in PREFERRED_UCI_FILES:
        candidate = folder / name
        if candidate.is_file():
            resolved = candidate.resolve()
            found.append(candidate)
            seen.add(resolved)

    for ext in ("*.txt", "*.csv"):
        for path in sorted(folder.glob(ext)):
            resolved = path.resolve()
            if path.is_file() and resolved not in seen:
                found.append(path)
                seen.add(resolved)

    return found


def _match_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    """Sütun adları içinde büyük/küçük harf duyarsız eşleşme arar."""
    normalized = {col.strip().strip('"').strip("'").lower(): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    for low_name, orig_col in normalized.items():
        if any(alias in low_name for alias in aliases):
            return orig_col
    return None


def _read_raw_table(source: Path | str | BinaryIO | TextIO | bytes) -> pd.DataFrame:
    """
    UCI Occupancy Detection (.txt / .csv) formatını (R write.table satır indeksli yapı dahil)
    ve genel CSV dosyalarını güvenli biçimde okur.
    """
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        content = source.read()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        if hasattr(source, "seek"):
            source.seek(0)

    text = raw_bytes.decode("utf-8-sig", errors="replace")

    # Önce standart virgül ayırıcı ile dene (UCI datatraining.txt formatı)
    try:
        df = pd.read_csv(io.StringIO(text), sep=",")
        if df.shape[1] >= 2:
            return df
    except Exception:
        pass

    # Alternatif ayırıcı (; veya sekme) için otomatik algılama
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


def clean_occupancy_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ham DataFrame içinden tarih, sıcaklık ve nem sütunlarını standartlaştırır,
    sayısal olmayan veya eksik satırları temizler ve kronolojik sıraya dizer.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Veri tablosu boş.")

    df = raw_df.copy()
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]

    temp_col = _match_column(list(df.columns), TEMP_ALIASES)
    hum_col = _match_column(list(df.columns), HUM_ALIASES)
    date_col = _match_column(list(df.columns), DATE_ALIASES)

    if temp_col is None or hum_col is None:
        raise ValueError(
            f"Veri setinde Sıcaklık ve Nem sütunları bulunamadı. Mevcut sütunlar: {list(df.columns)}"
        )

    out = pd.DataFrame()
    if date_col is not None:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        if parsed_dates.notna().sum() > 0:
            out["date"] = parsed_dates
        else:
            out["date"] = pd.date_range("2015-02-04 17:51:00", periods=len(df), freq="min")
    else:
        out["date"] = pd.date_range("2015-02-04 17:51:00", periods=len(df), freq="min")

    out["Temperature"] = pd.to_numeric(df[temp_col], errors="coerce")
    out["Humidity"] = pd.to_numeric(df[hum_col], errors="coerce")

    for optional_col in ("Light", "CO2", "HumidityRatio", "Occupancy"):
        matched = _match_column(list(df.columns), (optional_col.lower(),))
        if matched is not None and matched not in (temp_col, hum_col, date_col):
            out[optional_col] = pd.to_numeric(df[matched], errors="coerce")

    out = out.dropna(subset=["date", "Temperature", "Humidity"]).copy()
    out = out.sort_values("date", kind="mergesort").reset_index(drop=True)
    return out


def generate_fallback_dataset(
    n_points: int = 960,
    mode_key: str = "uci",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Yerel UCI veri dosyası bulunamadığında çalışan gerçekçi yedek örnek zaman serisi üretici.
    Eşik geçiş bölgelerinde sensör mikro-dalgalanmalarını içerir.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-02-05 06:00:00", periods=n_points, freq="min")
    t = np.linspace(0.0, 2.0 * np.pi * 1.5, n_points)

    if mode_key == "wide":
        temp = (
            24.0
            + 7.5 * np.sin(t - 0.6)
            + 1.4 * np.sin(5.0 * t)
            + rng.normal(0.0, 0.35, size=n_points)
        )
        hum = (
            50.0
            - 18.0 * np.sin(t - 0.3)
            + 5.0 * np.cos(4.0 * t)
            + rng.normal(0.0, 1.1, size=n_points)
        )
        temp = np.clip(temp, 11.0, 39.0)
        hum = np.clip(hum, 10.0, 92.0)
    else:
        temp = (
            21.4
            + 1.85 * np.sin(t - 0.5)
            + 0.35 * np.sin(6.0 * t)
            + rng.normal(0.0, 0.12, size=n_points)
        )
        hum = (
            27.2
            + 6.2 * np.sin(t + 0.4)
            + 1.3 * np.cos(5.0 * t)
            + rng.normal(0.0, 0.42, size=n_points)
        )
        temp = np.clip(temp, 18.4, 25.2)
        hum = np.clip(hum, 16.5, 42.5)

    occupancy = ((dates.hour >= 8) & (dates.hour < 18)).astype(int)

    return pd.DataFrame(
        {
            "date": dates,
            "Temperature": np.round(temp, 3),
            "Humidity": np.round(hum, 3),
            "Occupancy": occupancy,
        }
    )


def load_dataset(
    source: Path | str | BinaryIO | TextIO | bytes | None = None,
    source_name: str | None = None,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    fallback_mode: str = "uci",
) -> DatasetBundle:
    """
    Veri yükleme ana giriş noktası:
    1) source verilmişse onu okur ve temizler,
    2) verilmemişse data/ klasöründeki UCI dosyalarını (datatraining.txt vb.) otomatik arar,
    3) hiçbir dosya yoksa yedek örnek veri üretir.
    """
    if source is not None:
        raw_df = _read_raw_table(source)
        clean_df = clean_occupancy_dataframe(raw_df)
        label = source_name or (Path(source).name if isinstance(source, (str, Path)) else "Yüklenen Dosya")
        return DatasetBundle(
            df=clean_df,
            source_name=label,
            is_fallback=False,
            raw_rows=len(raw_df),
            clean_rows=len(clean_df),
        )

    local_files = list_local_data_files(data_dir)
    for file_path in local_files:
        try:
            raw_df = _read_raw_table(file_path)
            clean_df = clean_occupancy_dataframe(raw_df)
            return DatasetBundle(
                df=clean_df,
                source_name=f"data/{file_path.name}",
                is_fallback=False,
                raw_rows=len(raw_df),
                clean_rows=len(clean_df),
            )
        except Exception:
            continue

    fallback_df = generate_fallback_dataset(mode_key=fallback_mode)
    return DatasetBundle(
        df=fallback_df,
        source_name="Yedek Sentetik Örnek Veri",
        is_fallback=True,
        raw_rows=len(fallback_df),
        clean_rows=len(fallback_df),
    )


def summarize_dataset(bundle: DatasetBundle) -> dict[str, Any]:
    """Arayüzde gösterilecek temel veri seti istatistiklerini hesaplar."""
    df = bundle.df
    summary: dict[str, Any] = {
        "source_name": bundle.source_name,
        "is_fallback": bundle.is_fallback,
        "row_count": len(df),
        "raw_rows": bundle.raw_rows,
        "start_date": df["date"].min(),
        "end_date": df["date"].max(),
        "temp_min": float(df["Temperature"].min()),
        "temp_mean": float(df["Temperature"].mean()),
        "temp_max": float(df["Temperature"].max()),
        "hum_min": float(df["Humidity"].min()),
        "hum_mean": float(df["Humidity"].mean()),
        "hum_max": float(df["Humidity"].max()),
        "occupancy_ratio": (
            float(df["Occupancy"].dropna().mean() * 100.0)
            if "Occupancy" in df.columns and df["Occupancy"].notna().any()
            else None
        ),
    }
    return summary
