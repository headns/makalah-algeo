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
    # hitungan per tahun: [tahun][model] -> C (baris asal j, kolom tujuan i)
    per_year = []
    for a, b in blocks:
        tr = np.arange(a, b)
        per_year.append({"global": rm.count_matrix(s, tr), "hujan": rm.count_matrix(s, tr[wet[tr] == 1]), "kemarau": rm.count_matrix(s, tr[wet[tr] == 0])})
    ny = len(blocks)
    draws = {k: {"pi": [], "l2": []} for k in ("global", "hujan", "kemarau")}
    for _ in range(NB):
        ix = rng.integers(0, ny, size=ny)
        for k in draws:
            C = sum(per_year[i][k] for i in ix)
            sp = rm.spectral(rm.to_column_stochastic(C))
            draws[k]["pi"].append(sp["pi"])
            draws[k]["l2"].append(rm.lam2(sp))
    out = {"n_boot": NB, "n_years": ny, "seed": rm.SEED + 7}
    for k, d in draws.items():
        pis, l2s = np.array(d["pi"]), np.array(d["l2"])
        out[k] = {
            "pi_lo": np.percentile(pis, 2.5, axis=0).tolist(), "pi_hi": np.percentile(pis, 97.5, axis=0).tolist(),
            "lam2_lo": float(np.percentile(l2s, 2.5)), "lam2_hi": float(np.percentile(l2s, 97.5)),
        }
    # selisih berpasangan: kedua musim memakai tahun-tahun resample yang sama pada tiap replikasi
    diff = np.array(draws["kemarau"]["l2"]) - np.array(draws["hujan"]["l2"])
    out["lam2_dry_minus_wet"] = {
        "estimate": rm.lam2(M_all["sp"]["kemarau"]) - rm.lam2(M_all["sp"]["hujan"]),
        "lo": float(np.percentile(diff, 2.5)), "hi": float(np.percentile(diff, 97.5)),
    }
    OUT.write_text(json.dumps(out, indent=2))
    for k in draws:
        print(k, {a: np.round(b, 4) for a, b in out[k].items()})


if __name__ == "__main__":
    main()
