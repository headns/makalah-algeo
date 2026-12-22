"""Mengunduh curah hujan harian untuk 3 sel ERA5 tetangga (uji replikasi lokasi).

Titik pusat (src/fetch_rain.py) jatuh pada sel ERA5 (-7.0; 107.5). Tiga titik di sini adalah pusat
sel ERA5 lain yang bersama-sama mengelilingi Kota Bandung, jadi keempat deret berasal dari sel berbeda. Keluaran: data/rain_{nama}.csv dan data/rain_points_meta.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # perlu karena dijalankan dengan python -I
from fetch_rain import ROOT, fetch  # noqa: E402

POINTS = {
    "utara": (-6.75, 107.5),
    "timur": (-7.0, 107.75),
    "timurlaut": (-6.75, 107.75),
}


def main() -> None:
    meta = {}
    for name, (lat, lon) in POINTS.items():
        m = fetch(lat, lon, ROOT / "data" / f"rain_{name}.csv")
        meta["accessed_utc"] = m.pop("accessed_utc")
        meta[name] = {"request_lat": lat, "request_lon": lon, **m}
        print(name, m["grid_lat"], m["grid_lon"], m["elevation_m"], m["n_days"], m["n_missing"])
    (ROOT / "data" / "rain_points_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
