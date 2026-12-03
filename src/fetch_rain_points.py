"""Mengunduh curah hujan harian untuk 3 titik tambahan di Kota Bandung (uji replikasi lokasi).

Titik dipilih agar jatuh pada sel kisi Open-Meteo yang berbeda dari titik pusat
(src/fetch_rain.py). Keluaran: data/rain_{nama}.csv dan data/rain_points_meta.json
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTS = {
    "utara_ledeng": (-6.8592, 107.5948),
    "timur_ujungberung": (-6.9137, 107.7022),
    "selatan_buahbatu": (-6.9700, 107.6450),
}


def main() -> None:
    meta = {}
    for name, (lat, lon) in POINTS.items():
        params = {"latitude": lat, "longitude": lon, "start_date": "2001-12-01", "end_date": "2026-11-30", "daily": "precipitation_sum", "timezone": "Asia/Bangkok"}
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=60) as resp:
            p = json.load(resp)
        d, r = p["daily"]["time"], p["daily"]["precipitation_sum"]
        with (ROOT / "data" / f"rain_{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "precip_mm"])
            w.writerows(zip(d, ["" if x is None else x for x in r]))
        meta[name] = {"request_lat": lat, "request_lon": lon, "grid_lat": p["latitude"], "grid_lon": p["longitude"], "elevation_m": p.get("elevation"), "n_days": len(d), "n_missing": sum(x is None for x in r), "url": url}
        print(name, meta[name]["grid_lat"], meta[name]["grid_lon"], meta[name]["elevation_m"], len(d), meta[name]["n_missing"])
    meta["accessed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (ROOT / "data" / "rain_points_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
