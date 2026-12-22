"""Bootstrap blok-tahun untuk selang kepercayaan pi dan |lambda_2| (IF2123).

Bootstrap parametrik multinomial di rain_markov.py mengasumsikan transisi saling bebas
(orde-1 dan stasioner). Karena uji orde menolak orde-1 dan deret tidak stasioner antar-tahun,
skrip ini menghitung selang alternatif dengan me-resample 25 tahun hidrologis (1 Des - 30 Nov)
secara utuh dengan pengembalian. Tiap tahun dihitung transisinya (tanpa melintasi batas tahun),
klasifikasi musim memakai bulan basah dari seluruh data (seperti Tabel II).
Keluaran: src/results_rain_yearboot.json (tidak menyentuh hasil lain).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # perlu karena dijalankan dengan python -I
import numpy as np  # noqa: E402

import rain_markov as rm  # noqa: E402

OUT = rm.OUT_DIR / "results_rain_yearboot.json"
NB = 2000


def main() -> None:
    rng = np.random.default_rng(rm.SEED + 7)
    dates, mm = rm.load()
    s = rm.discretize(mm)
    months = np.array([d.month for d in dates])
    blocks = rm.hydro_blocks(dates)
    M_all = rm.fit(s, months, [(0, len(s) - 1)])
    wet = M_all["wet"]
    # hitungan per tahun: C[model][tahun] (baris asal j, kolom tujuan i)
    per_year = [rm.count_seasons(s, np.arange(a, b), wet) for a, b in blocks]
    ny = len(blocks)
    ix = rng.integers(0, ny, size=(NB, ny))
    out = {"n_boot": NB, "n_years": ny, "seed": rm.SEED + 7}
    l2 = {}
    for k in per_year[0]:
        C = np.array([c[k] for c in per_year])[ix].sum(axis=1)
        pis, l2[k] = rm.pi_lam2(rm.to_column_stochastic(C))
        out[k] = rm.ci95(pis, l2[k])
    # selisih berpasangan: kedua musim memakai tahun-tahun resample yang sama pada tiap replikasi
    lo, hi = np.percentile(l2["kemarau"] - l2["hujan"], [2.5, 97.5])
    out["lam2_dry_minus_wet"] = {
        "estimate": rm.lam2(M_all["sp"]["kemarau"]) - rm.lam2(M_all["sp"]["hujan"]),
        "lo": float(lo), "hi": float(hi),
    }
    OUT.write_text(json.dumps(out, indent=2))
    for k in l2:
        print(k, {a: np.round(b, 4) for a, b in out[k].items()})


if __name__ == "__main__":
    main()
