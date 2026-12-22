"""Mengunduh curah hujan harian Kota Bandung dari Open-Meteo Historical Weather API.

Keluaran: data/bandung_rain_daily.csv (kolom: date, precip_mm)
Catatan: datanya reanalisis ERA5 (sel 0,25 derajat), bukan pos pengamatan BMKG. Parameter models=era5
wajib ditulis: tanpa itu Open-Meteo memakai "best match", yang untuk titik ini berganti dari ERA5 ke
ECMWF IFS mulai Januari 2017, sehingga deretnya gabungan dua model dan tidak homogen.
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "bandung_rain_daily.csv"
META = ROOT / "data" / "bandung_rain_meta.json"

API = "https://archive-api.open-meteo.com/v1/archive?"


def fetch(lat: float, lon: float, out: Path) -> dict:
    """Unduh satu titik ke CSV, lalu kembalikan metadatanya."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2001-12-01",
        "end_date": "2026-11-30",
        "daily": "precipitation_sum",
        "timezone": "Asia/Bangkok",
        "models": "era5",
    }
    url = API + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as resp:
        p = json.load(resp)
    dates, rain = p["daily"]["time"], p["daily"]["precipitation_sum"]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "precip_mm"])
        w.writerows(zip(dates, rain))  # None ditulis sebagai kolom kosong
    return {
        "url": url,
        "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid_lat": p["latitude"],
        "grid_lon": p["longitude"],
        "elevation_m": p.get("elevation"),
        "n_days": len(dates),
        "n_missing": rain.count(None),
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    meta = fetch(-6.9175, 107.6191, OUT)
    META.write_text(json.dumps(meta, indent=2))
    print(f"Tersimpan {meta['n_days']} hari ke {OUT}")


if __name__ == "__main__":
    main()
