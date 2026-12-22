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

PARAMS = {
    "latitude": -6.9175,
    "longitude": 107.6191,
    "start_date": "2001-12-01",
    "end_date": "2026-11-30",
    "daily": "precipitation_sum",
    "timezone": "Asia/Bangkok",
    "models": "era5",
}
URL = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(PARAMS)


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = json.load(resp)
    dates = payload["daily"]["time"]
    rain = payload["daily"]["precipitation_sum"]
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "precip_mm"])
        for d, r in zip(dates, rain):
            w.writerow([d, "" if r is None else r])
    META.write_text(
        json.dumps(
            {
                "url": URL,
                "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "grid_lat": payload["latitude"],
                "grid_lon": payload["longitude"],
                "elevation_m": payload.get("elevation"),
                "n_days": len(dates),
                "n_missing": sum(r is None for r in rain),
            },
            indent=2,
        )
    )
    print(f"Tersimpan {len(dates)} hari ke {OUT}")


if __name__ == "__main__":
    main()
