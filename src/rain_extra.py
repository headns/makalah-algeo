"""Analisis tambahan (IF2123): sensitivitas ambang, replikasi lokasi, dan eigen analitik.

1. Sensitivitas ambang diskritisasi (0.5/5, 1/10, 2/20 mm) pada titik pusat.
2. Replikasi pada 3 sel ERA5 tetangga (utara, timur, timur laut) dengan ambang 1/10 mm.
3. Penyelesaian eigen secara analitik ("white-box") untuk matriks 3x3 dan
   pencocokan dengan numpy.linalg.eig; dekomposisi spektral x_k = pi + sum c_i l_i^k v_i.

Menggunakan fungsi dari src/rain_markov.py (fit, evaluate, pool, dst.).
Keluaran: src/results_rain_extra.json, figures/rain_fig5_robustness.png
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # perlu karena dijalankan dengan python -I
import numpy as np  # noqa: E402

import rain_markov as rm  # noqa: E402

plt = rm.plt
ROOT = rm.ROOT
OUT = rm.OUT_DIR / "results_rain_extra.json"
KS = range(1, rm.KMAX + 1)

LOCATIONS = {
    "pusat_alun2": ROOT / "data" / "bandung_rain_daily.csv",
    "utara": ROOT / "data" / "rain_utara.csv",
    "timur": ROOT / "data" / "rain_timur.csv",
    "timurlaut": ROOT / "data" / "rain_timurlaut.csv",
}
THRESHOLD_SETS = {"0.5/5": (0.5, 5.0), "1/10": (1.0, 10.0), "2/20": (2.0, 20.0)}


def load_csv(path: Path) -> tuple[list[date], np.ndarray]:
    d, m = [], []
    with path.open() as f:
        for r in csv.DictReader(f):
            d.append(date.fromisoformat(r["date"]))
            m.append(float(r["precip_mm"]))
    return d, np.array(m)


# --------------------------------------------------------------------------
# 1 & 2. Pipeline validasi silang untuk satu deret
# --------------------------------------------------------------------------
def analyse(dates, mm, thresholds, rng) -> dict:
    s = np.digitize(mm, thresholds)
    months = np.array([d.month for d in dates])
    n = len(s)
    blocks = rm.hydro_blocks(dates)
    M_all = rm.fit(s, months, [(0, n - 1)])
    evs, fold_skill1 = [], []
    for f, test in enumerate(blocks):
        M = rm.fit(s, months, [b for i, b in enumerate(blocks) if i != f])
        e = rm.evaluate(s, months, M, test)
        evs.append(e)
        fold_skill1.append(float(1 - e[1]["markov_musiman"]["brier"].mean() / e[1]["klimatologi_musiman"]["brier"].mean()))
    ev = rm.pool(evs)
    out = {
        "state_share": (np.bincount(s, minlength=rm.R) / n).tolist(),
        "wet_months": M_all["info"]["wet_months"],
        "pi": {k: M_all["sp"][k]["pi"].tolist() for k in M_all["sp"]},
        "lambda2": {k: rm.lam2(M_all["sp"][k]) for k in M_all["sp"]},
        "fold_skill_k1": fold_skill1,
        "skill": {},
    }
    for k in KS:
        ref = ev[k]["klimatologi_musiman"]["brier"]
        row = {}
        for m in ("markov", "markov_musiman"):
            row[m] = float(1 - ev[k][m]["brier"].mean() / ref.mean())
        lo, hi = rm.year_bootstrap_skill(ev[k]["markov_musiman"]["brier"], ref, [len(e[k]["markov"]["brier"]) for e in evs], rng)
        row["markov_musiman_ci"] = [lo, hi]
        out["skill"][k] = row
    return out


# --------------------------------------------------------------------------
# 3. Eigen analitik untuk A 3x3 stokastik kolom
# --------------------------------------------------------------------------
def det3(A):
    return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
            - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
            + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))


def minors_sum(A):
    return (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) + (A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]) + (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])


def null_vector(B):
    """Vektor di ruang-nol B (3x3, rank 2) = hasil kali silang dua baris yang tak sejajar."""
    best = max(((i, j) for i in range(3) for j in range(i + 1, 3)), key=lambda ij: np.linalg.norm(np.cross(B[ij[0]], B[ij[1]])))
    return np.cross(B[best[0]], B[best[1]])


def analytic_eig(A: np.ndarray) -> dict:
    tr, det, M2 = float(np.trace(A)), float(det3(A)), float(minors_sum(A))
    # det(lI - A) = l^3 - tr l^2 + M2 l - det. Karena kolom A berjumlah 1, l=1 akar => M2 = tr + det - 1.
    b, c = tr - 1.0, det  # (l-1)(l^2 - b l + c)
    disc = b * b - 4 * c
    l2, l3 = (b + np.sqrt(disc)) / 2, (b - np.sqrt(disc)) / 2
    lam = np.array([1.0, l2, l3])
    vecs = []
    for i, l in enumerate(lam):
        v = null_vector(A - l * np.eye(3))
        v = v / v.sum() if i == 0 else v / np.linalg.norm(v)
        if i > 0 and v[np.argmax(np.abs(v))] < 0:
            v = -v
        vecs.append(v)
    P = np.column_stack(vecs)
    Pinv = np.linalg.inv(P)
    num_w, _ = np.linalg.eig(A)
    num_w = np.sort(np.real(num_w))[::-1]
    sp = rm.spectral(A)
    x0 = np.array([0.0, 0.0, 1.0])  # mulai dari Hujan Sedang-Lebat
    coef = Pinv @ x0
    k = 3
    xk_spec = P @ (coef * lam**k)
    xk_pow = np.linalg.matrix_power(A, k) @ x0
    return {
        "trace": tr, "det": det, "sum_minors": M2, "sum_minors_identity_err": abs(M2 - (tr + det - 1)),
        "discriminant": disc, "b": b,
        "lambda": lam.tolist(), "lambda_numpy": num_w.tolist(), "lambda_err_vs_numpy": float(np.abs(lam - num_w).max()),
        "pi_analytic": vecs[0].tolist(), "pi_vs_numpy_err": float(np.abs(vecs[0] - sp["pi"]).max()),
        "v2": vecs[1].tolist(), "v3": vecs[2].tolist(),
        "v2_v3_sum": [float(vecs[1].sum()), float(vecs[2].sum())],
        "P": P.tolist(), "Pinv": Pinv.tolist(), "Pinv_first_row": Pinv[0].tolist(),
        "reconstruct_err": float(np.abs(P @ np.diag(lam) @ Pinv - A).max()),
        "regular_min_entry": float(A.min()),
        "worked_example": {"x0": x0.tolist(), "coef": coef.tolist(), "k": k, "xk_spectral": xk_spec.tolist(), "xk_power": xk_pow.tolist(), "dist_x0": float(np.linalg.norm(x0 - vecs[0])), "dist_xk": float(np.linalg.norm(xk_spec - vecs[0])), "err": float(np.abs(xk_spec - xk_pow).max())},
        "e_folding_days": float(-1 / np.log(abs(l2))), "half_life_days": float(np.log(0.5) / np.log(abs(l2))),
    }


# --------------------------------------------------------------------------
LOCNAME = {"utara": "north", "timur": "east", "selatan": "south", "timurlaut": "northeast", "pusat": "center"}


def fig_robust(thr, loc):
    ks = np.array(list(KS))
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    mks = ["o", "s", "^", "D"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    for ax, data, title, lab in ((axs[0], thr, rm.L("(a) Ambang diskritisasi (mm/hari)", "(a) Discretization thresholds (mm/day)"), lambda x: x), (axs[1], loc, rm.L("(b) Lokasi titik kisi", "(b) Grid-point location"), lambda x: LOCNAME.get(x.split("_")[0], x.split("_")[0]) if rm.EN else x.split("_")[0])):
        for (name, r), c, mk in zip(data.items(), cols, mks):
            ax.plot(ks, [r["skill"][k]["markov_musiman"] for k in KS], color=c, marker=mk, ms=4, lw=1.5, label=lab(name))
        ax.axhline(0, color="#0b0b0b", lw=0.8)
        ax.set_xticks(ks)
        ax.set_xlabel(rm.L("Horizon prediksi $k$ (hari)", "Forecast horizon $k$ (days)"))
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    axs[0].set_ylabel(rm.L("Skill Markov musiman\nvs klimatologi musiman", "Seasonal Markov skill\nvs seasonal climatology"))
    fig.savefig(rm.FIG / "rain_fig5_robustness.png")
    plt.close(fig)


def main() -> None:
    rng = np.random.default_rng(rm.SEED + 1)
    dates, mm0 = load_csv(LOCATIONS["pusat_alun2"])

    thr = {name: analyse(dates, mm0, t, rng) for name, t in THRESHOLD_SETS.items()}
    loc = {}
    for name, path in LOCATIONS.items():
        d, mm = load_csv(path)
        assert d == dates
        loc[name] = analyse(d, mm, rm.THRESH, rng)

    blocks = rm.hydro_blocks(dates)
    periods = {}
    for name, (a, b) in {"awal_10th": (0, 10), "akhir_10th": (15, 25), "akhir_3th": (22, 25)}.items():
        i0, i1 = blocks[a][0], blocks[b - 1][1]
        periods[name] = analyse(dates[i0 : i1 + 1], mm0[i0 : i1 + 1], rm.THRESH, rng)
        periods[name].update({"start": str(dates[i0]), "end": str(dates[i1]), "n_years": b - a})

    main_res = json.load(open(rm.OUT_JSON))
    consist = {
        "skill_k1_main_json": main_res["evaluation"]["1"]["markov_musiman"]["skill_vs_clim_musiman"],
        "skill_k1_rerun": thr["1/10"]["skill"][1]["markov_musiman"],
    }

    mats = {k: np.array(v) for k, v in main_res["A"].items()}
    eig = {k: analytic_eig(A) for k, A in mats.items()}

    OUT.write_text(json.dumps({"threshold_sensitivity": thr, "location_replication": loc, "period_analysis": periods, "consistency_with_main": consist, "analytic_eigen": eig}, indent=2, default=float))
    fig_robust(thr, loc)

    np.set_printoptions(precision=4, suppress=True)
    print("konsistensi dgn hasil utama:", consist)
    print("\n== Sensitivitas ambang ==")
    for name, r in thr.items():
        print(name, "share:", np.round(r["state_share"], 3), "wet:", r["wet_months"], "l2:", {k: round(v, 3) for k, v in r["lambda2"].items()}, "pi_kemarau:", np.round(r["pi"]["kemarau"], 3), "pi_hujan:", np.round(r["pi"]["hujan"], 3))
        print("   skill_musiman k=1..7:", [round(r["skill"][k]["markov_musiman"], 3) for k in KS], "CI k=1:", np.round(r["skill"][1]["markov_musiman_ci"], 3), "CI k=3:", np.round(r["skill"][3]["markov_musiman_ci"], 3), "CI k=5:", np.round(r["skill"][5]["markov_musiman_ci"], 3), "fold k1:", np.round(r["fold_skill_k1"], 3))
        print("   skill_global k=1..7:", [round(r["skill"][k]["markov"], 3) for k in KS])
    print("\n== Lokasi ==")
    for name, r in loc.items():
        print(name, "wet:", r["wet_months"], "l2:", {k: round(v, 3) for k, v in r["lambda2"].items()}, "pi_kemarau:", np.round(r["pi"]["kemarau"], 3), "pi_hujan:", np.round(r["pi"]["hujan"], 3))
        print("   skill_musiman k=1..7:", [round(r["skill"][k]["markov_musiman"], 3) for k in KS], "CI k=1:", np.round(r["skill"][1]["markov_musiman_ci"], 3), "CI k=3:", np.round(r["skill"][3]["markov_musiman_ci"], 3), "CI k=5:", np.round(r["skill"][5]["markov_musiman_ci"], 3), "fold k1:", np.round(r["fold_skill_k1"], 3))
        print("   skill_global k=1..7:", [round(r["skill"][k]["markov"], 3) for k in KS])
    print("\n== Periode ==")
    for name, r in periods.items():
        print(name, r["start"], r["end"], "wet:", r["wet_months"], "l2:", {k: round(v, 3) for k, v in r["lambda2"].items()}, "pi_kemarau_C:", round(r["pi"]["kemarau"][0], 3), "skill:", [round(r["skill"][k]["markov_musiman"], 4) for k in KS])
    print("\n== Eigen analitik ==")
    for k, e in eig.items():
        print(f"[{k}] tr={e['trace']:.4f} det={e['det']:.5f} disc={e['discriminant']:.5f} identitas M2=tr+det-1 err={e['sum_minors_identity_err']:.1e}")
        print("   lambda analitik:", np.round(e["lambda"], 5), "| numpy:", np.round(e["lambda_numpy"], 5), "| err:", f"{e['lambda_err_vs_numpy']:.1e}")
        print("   pi:", np.round(e["pi_analytic"], 4), "err vs numpy:", f"{e['pi_vs_numpy_err']:.1e}", "| v2:", np.round(e["v2"], 4), "| v3:", np.round(e["v3"], 4), "| jumlah v2,v3:", np.round(e["v2_v3_sum"], 12))
        print("   baris-1 P^-1:", np.round(e["Pinv_first_row"], 12), "| rekonstruksi err:", f"{e['reconstruct_err']:.1e}", "| min elemen A:", round(e["regular_min_entry"], 4))
        w = e["worked_example"]
        print("   contoh k=3 dari Hujan Lebat: koef c =", np.round(w["coef"], 4), "x_k spektral:", np.round(w["xk_spectral"], 4), "x_k A^k:", np.round(w["xk_power"], 4), "err:", f"{w['err']:.1e}", "| e-folding:", round(e["e_folding_days"], 2), "hari, half-life:", round(e["half_life_days"], 2), "hari")


if __name__ == "__main__":
    main()
