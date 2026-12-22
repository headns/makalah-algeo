"""Rantai Markov musiman untuk curah hujan harian Kota Bandung (IF2123).

Pokok bahasan Algeo: nilai/vektor eigen, diagonalisasi (A^k = P D^k P^-1),
distribusi stasioner (lambda = 1), konvergensi di ruang Euclidean.

Masukan : data/bandung_rain_daily.csv  (hasil src/fetch_rain.py)
Evaluasi: validasi silang berbasis blok per tahun hidrologis (1 Des - 30 Nov),
          25 lipatan (latih 24 tahun, uji 1 tahun). Musim hujan ditentukan dari data latih saja.
          Pembanding utama: klimatologi musiman.
Keluaran: src/results_rain.json dan figures/rain_fig*.png
Konvensi: A stokastik KOLOM, A[i, j] = P(state besok = i | state hari ini = j),
          sehingga x_{t+1} = A x_t dan x_k = A^k x_0.
"""

from __future__ import annotations

import csv
import json
import os
import timeit
from datetime import date
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "bandung_rain_daily.csv"
EN = os.environ.get("PAPER_LANG", "id") == "en"  # PAPER_LANG=en: gambar berbahasa Inggris -> figures/en, JSON ke src/_en_check (tidak menimpa hasil utama)
FIG = ROOT / "figures" / ("en" if EN else "")
OUT_DIR = Path(__file__).resolve().parent / ("_en_check" if EN else "")
OUT_DIR.mkdir(exist_ok=True)
OUT_JSON = OUT_DIR / "results_rain.json"


def L(idn: str, en: str) -> str:
    return en if EN else idn


DEC = "." if EN else ","

SEED = 2123
THRESH = (1.0, 10.0)  # mm/hari: <1 kering; 1..<10 ringan; >=10 sedang-lebat
STATES = ["Cerah", "Hujan Ringan", "Hujan Sedang-Lebat"]
DISP = ["Clear", "Light rain", "Moderate\u2013heavy rain"] if EN else STATES
TICKS = ["C", "L", "H"] if EN else ["C", "R", "L"]
R = len(STATES)
KMAX = 7
NB_SKILL = 2000  # replikasi bootstrap blok-tahun untuk selang skill

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", DEC).replace("-", "\u2212"))
C_BLUE, C_ORANGE, C_GRAY, C_AQUA = "#2a78d6", "#eb6834", "#6b6a66", "#1baf7a"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": 300,
    }
)


# --------------------------------------------------------------------------
# Data & diskritisasi
# --------------------------------------------------------------------------
def load() -> tuple[list[date], np.ndarray]:
    dates, mm = [], []
    with DATA.open() as f:
        for r in csv.DictReader(f):
            dates.append(date.fromisoformat(r["date"]))
            mm.append(float(r["precip_mm"]))
    return dates, np.array(mm)


def discretize(mm: np.ndarray) -> np.ndarray:
    return np.digitize(mm, THRESH)  # 0,1,2


def hydro_blocks(dates: list[date]) -> list[tuple[int, int]]:
    """Blok indeks (awal, akhir) per tahun hidrologis 1 Des - 30 Nov."""
    fid = np.array([d.year if d.month == 12 else d.year - 1 for d in dates])
    out = []
    for f in sorted(set(fid)):
        ix = np.where(fid == f)[0]
        out.append((int(ix[0]), int(ix[-1])))
    return out


def rain_summary(mm: np.ndarray, s: np.ndarray, blocks: list[tuple[int, int]]) -> dict:
    """Ringkasan deskriptif curah hujan: hari kering total, maksimum harian, dan jumlah per tahun hidrologis."""
    annual = np.array([mm[a : b + 1].sum() for a, b in blocks])
    wet = np.array([(s[a : b + 1] >= 1).mean() for a, b in blocks])
    return {
        "days_zero_mm": int((mm == 0).sum()), "max_daily_mm": float(mm.max()),
        "annual_mm": annual.tolist(), "annual_min_mm": float(annual.min()), "annual_max_mm": float(annual.max()),
        "annual_mean_first15_mm": float(annual[:15].mean()), "annual_mean_last10_mm": float(annual[-10:].mean()),
        "rainy_frac_min": float(wet.min()), "rainy_frac_max": float(wet.max()),
    }


def wet_months_from(s: np.ndarray, months: np.ndarray, idx: np.ndarray) -> dict:
    """Musim hujan = bulan yang fraksi hari-hujan (state>=1) >= fraksi keseluruhan (hanya dari idx)."""
    overall = float((s[idx] >= 1).mean())
    frac = {m: float((s[idx][months[idx] == m] >= 1).mean()) for m in range(1, 13)}
    return {"wet_months": sorted(m for m, v in frac.items() if v >= overall), "overall_wet_frac": overall, "monthly_wet_frac": frac}


# --------------------------------------------------------------------------
# Matriks transisi, eigen, diagonalisasi
# --------------------------------------------------------------------------
def count_matrix(s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """C[j, i] = jumlah transisi j -> i untuk hari asal t dalam idx (s[t] -> s[t+1])."""
    C = np.zeros((R, R))
    for t in idx:
        C[s[t], s[t + 1]] += 1
    return C


def to_column_stochastic(C: np.ndarray) -> np.ndarray:
    return (C / C.sum(axis=1, keepdims=True)).T


def spectral(A: np.ndarray) -> dict:
    w, V = np.linalg.eig(A)
    order = np.argsort(-np.abs(w))
    w, V = w[order], V[:, order]
    pi = np.real(V[:, 0])
    pi = pi / pi.sum()
    return {"w": w, "V": V, "Vinv": np.linalg.inv(V), "pi": pi, "cond": float(np.linalg.cond(V))}


def power_diag(sp: dict, k: int) -> np.ndarray:
    return np.real(sp["V"] @ np.diag(sp["w"] ** k) @ sp["Vinv"])


def lam2(sp: dict) -> float:
    return float(abs(sp["w"][1]))


def mixing_steps(A: np.ndarray, pi: np.ndarray, eps=0.01, kmax=500) -> int:
    for k in range(1, kmax):
        Ak = np.linalg.matrix_power(A, k)
        if max(np.linalg.norm(Ak[:, i] - pi) for i in range(R)) < eps:
            return k
    return kmax


def mc_ci(C: np.ndarray, rng, nb=2000):
    """Bootstrap parametrik: tiap baris hitungan ~ Multinomial(n_j, A[:, j])."""
    P_rows = C / C.sum(axis=1, keepdims=True)
    pis, l2s = [], []
    for _ in range(nb):
        Cb = np.vstack([rng.multinomial(int(C[j].sum()), P_rows[j]) for j in range(R)]).astype(float)
        if (Cb.sum(axis=1) == 0).any():
            continue
        sp = spectral(to_column_stochastic(Cb))
        pis.append(sp["pi"])
        l2s.append(lam2(sp))
    pis, l2s = np.array(pis), np.array(l2s)
    return {
        "pi_lo": np.percentile(pis, 2.5, axis=0).tolist(),
        "pi_hi": np.percentile(pis, 97.5, axis=0).tolist(),
        "lam2_lo": float(np.percentile(l2s, 2.5)),
        "lam2_hi": float(np.percentile(l2s, 97.5)),
    }


def second_order_lr(s: np.ndarray) -> dict:
    """Uji rasio-kemungkinan orde-1 vs orde-2 (df = R*(R-1)^2 = 12)."""
    n3 = np.zeros((R, R, R))
    for t in range(len(s) - 2):
        n3[s[t], s[t + 1], s[t + 2]] += 1
    n_ij = n3.sum(axis=2)
    n_jk = n3.sum(axis=0)
    n_j = n3.sum(axis=(0, 2))
    G = 0.0
    for i in range(R):
        for j in range(R):
            for k in range(R):
                if n3[i, j, k] > 0:
                    G += 2 * n3[i, j, k] * np.log(n3[i, j, k] * n_j[j] / (n_ij[i, j] * n_jk[j, k]))
    return {"G": float(G), "df": R * (R - 1) ** 2, "chi2_crit_5pct": 21.026}


def second_order_lr_masked(s: np.ndarray, mid_mask: np.ndarray) -> dict:
    """Uji rasio-kemungkinan orde-1 vs orde-2 hanya untuk tripel (t, t+1, t+2) dengan mid_mask[t+1] benar."""
    n3 = np.zeros((R, R, R))
    for t in range(len(s) - 2):
        if mid_mask[t + 1]:
            n3[s[t], s[t + 1], s[t + 2]] += 1
    n_ij, n_jk, n_j = n3.sum(axis=2), n3.sum(axis=0), n3.sum(axis=(0, 2))
    G = 0.0
    for i in range(R):
        for j in range(R):
            for k in range(R):
                if n3[i, j, k] > 0:
                    G += 2 * n3[i, j, k] * np.log(n3[i, j, k] * n_j[j] / (n_ij[i, j] * n_jk[j, k]))
    return {"G": float(G), "df": R * (R - 1) ** 2, "n_triples": int(n3.sum())}


def order2_eval(s, months, blocks, rng) -> dict:
    """Prediksi 1 hari: Markov orde-2 musiman vs orde-1 musiman vs klimatologi musiman (validasi silang per tahun)."""
    b2, b1, bc = [], [], []
    for f, test in enumerate(blocks):
        train = [b for i, b in enumerate(blocks) if i != f]
        M = fit(s, months, train)
        wet = np.isin(months, M["info"]["wet_months"]).astype(int)
        n3 = np.zeros((2, R, R, R))  # [musim hari t, S_{t-1}, S_t, S_{t+1}]
        for a, b in train:
            for t in range(a + 1, b):
                n3[wet[t], s[t - 1], s[t], s[t + 1]] += 1
        P2 = (n3 + 0.5) / (n3 + 0.5).sum(axis=3, keepdims=True)
        a, b = test
        for t in range(a + 1, b):
            y = np.zeros(R)
            y[s[t + 1]] = 1.0
            e = np.zeros(R)
            e[s[t]] = 1.0
            z = wet[t]
            p2 = P2[z, s[t - 1], s[t]]
            p1 = M["A"]["hujan" if z else "kemarau"] @ e
            pc = M["clim_season"][z]
            b2.append(float(((p2 - y) ** 2).sum()))
            b1.append(float(((p1 - y) ** 2).sum()))
            bc.append(float(((pc - y) ** 2).sum()))
    b2, b1, bc = map(np.array, (b2, b1, bc))
    return {
        "n": int(len(b2)), "brier_o2": float(b2.mean()), "brier_o1": float(b1.mean()), "brier_clim_musiman": float(bc.mean()),
        "skill_o2_vs_clim": float(1 - b2.mean() / bc.mean()), "skill_o1_vs_clim": float(1 - b1.mean() / bc.mean()),
        "rel_gain_o2_vs_o1": float(1 - b2.mean() / b1.mean()),
        "rel_gain_ci": list(year_bootstrap_skill(b2, b1, [b - a - 1 for a, b in blocks], rng)),
    }


# --------------------------------------------------------------------------
# Evaluasi prediksi k hari
# --------------------------------------------------------------------------
def fit(s: np.ndarray, months: np.ndarray, blocks: list[tuple[int, int]]) -> dict:
    """Latih model dari kumpulan blok kontigu; transisi tidak melintasi batas blok."""
    idx = np.concatenate([np.arange(a, b + 1) for a, b in blocks])
    info = wet_months_from(s, months, idx)
    wet = np.isin(months, info["wet_months"]).astype(int)
    tr = np.concatenate([np.arange(a, b) for a, b in blocks])  # hari asal t dengan t+1 di blok yang sama
    C = {"global": count_matrix(s, tr), "hujan": count_matrix(s, tr[wet[tr] == 1]), "kemarau": count_matrix(s, tr[wet[tr] == 0])}
    A = {k: to_column_stochastic(v) for k, v in C.items()}
    sp = {k: spectral(v) for k, v in A.items()}
    clim = np.bincount(s[idx], minlength=R) / len(idx)
    clim_season = {z: np.bincount(s[idx][wet[idx] == z], minlength=R) / int((wet[idx] == z).sum()) for z in (0, 1)}
    return {"info": info, "wet": wet, "C": C, "A": A, "sp": sp, "clim": clim, "clim_season": clim_season}


MODELS = ("markov", "markov_musiman", "persistensi", "klimatologi", "klimatologi_musiman")


def evaluate(s: np.ndarray, months: np.ndarray, M: dict, test: tuple[int, int]) -> dict:
    """Prediksi k hari untuk hari asal t di blok uji dengan t+k masih di blok uji."""
    a, b = test
    wet = np.isin(months, M["info"]["wet_months"]).astype(int)  # musim menurut data latih
    res = {k: {m: {"brier": [], "hit": []} for m in MODELS} for k in range(1, KMAX + 1)}
    for k in range(1, KMAX + 1):
        Ag = power_diag(M["sp"]["global"], k)
        Az = {1: power_diag(M["sp"]["hujan"], k), 0: power_diag(M["sp"]["kemarau"], k)}
        for t in range(a, b - k + 1):
            e = np.zeros(R)
            e[s[t]] = 1.0
            y = np.zeros(R)
            y[s[t + k]] = 1.0
            preds = {
                "markov": Ag @ e,
                "markov_musiman": Az[wet[t]] @ e,
                "persistensi": e,
                "klimatologi": M["clim"],
                "klimatologi_musiman": M["clim_season"][wet[t]],
            }
            for m, p in preds.items():
                res[k][m]["brier"].append(float(((p - y) ** 2).sum()))
                res[k][m]["hit"].append(float(np.argmax(p) == s[t + k]))
    return {k: {m: {q: np.array(v) for q, v in d.items()} for m, d in dm.items()} for k, dm in res.items()}


def pool(evs: list[dict]) -> dict:
    return {k: {m: {q: np.concatenate([e[k][m][q] for e in evs]) for q in ("brier", "hit")} for m in MODELS} for k in range(1, KMAX + 1)}


def year_bootstrap_skill(b_model, b_ref, sizes, rng, nb=NB_SKILL):
    """Selang 95% skill: tahun uji (blok berurutan sepanjang sizes) di-resample utuh dengan pengembalian."""
    assert sum(sizes) == len(b_model) == len(b_ref)
    cut = np.cumsum(sizes)[:-1]
    sm = np.array([x.sum() for x in np.split(b_model, cut)])
    sr = np.array([x.sum() for x in np.split(b_ref, cut)])
    ix = rng.integers(0, len(sizes), size=(nb, len(sizes)))
    out = 1 - sm[ix].sum(axis=1) / sr[ix].sum(axis=1)  # model dan acuan memakai pasangan yang sama, jadi N saling hapus
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# --------------------------------------------------------------------------
# Benchmark waktu
# --------------------------------------------------------------------------
def benchmark(A, sp):
    rows = {}
    for k in (10, 1000, 100000):
        def naive(k=k):
            M = np.eye(R)
            for _ in range(k):
                M = A @ M
            return M

        reps = 3 if k >= 100000 else 200
        t_naive = min(timeit.repeat(naive, number=1, repeat=reps))
        t_diag = min(timeit.repeat(lambda: power_diag(sp, k), number=1, repeat=2000))
        t_pow = min(timeit.repeat(lambda: np.linalg.matrix_power(A, k), number=1, repeat=2000))
        rows[k] = {"naive_us": t_naive * 1e6, "diag_us": t_diag * 1e6, "matrix_power_us": t_pow * 1e6}
    return rows


# --------------------------------------------------------------------------
# Gambar
# --------------------------------------------------------------------------
def heat(ax, M, title):
    ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(R):
        for j in range(R):
            ax.text(j, i, f"{M[i, j]:.2f}".replace(".", DEC), ha="center", va="center", fontsize=9, color="white" if M[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(R), TICKS)
    ax.set_yticks(range(R), TICKS)
    ax.set_xlabel(L("State hari ini (kolom $j$)", "Today's state (column $j$)"))
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)


def fig_matrices(A_g, A_w, A_d):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    heat(axs[0], A_g, L("(a) Seluruh data", "(a) All data"))
    heat(axs[1], A_w, L("(b) Musim hujan", "(b) Wet season"))
    heat(axs[2], A_d, L("(c) Musim kemarau", "(c) Dry season"))
    axs[0].set_ylabel(L("State besok (baris $i$)", "Tomorrow's state (row $i$)"))
    fig.savefig(FIG / "rain_fig1_matriks_transisi.png")
    plt.close(fig)


def dist_curve(A, pi, i, kmax=30):
    return [np.linalg.norm(np.linalg.matrix_power(A, k)[:, i] - pi) for k in range(kmax + 1)]


def fig_convergence(A_g, sp_g, A_w, sp_w, A_d, sp_d):
    kk = np.arange(0, 16)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    cols = [C_BLUE, C_ORANGE, C_AQUA]
    ax = axs[0]
    for i in range(R):
        ax.semilogy(kk, dist_curve(A_g, sp_g["pi"], i, 15), marker="o", ms=3.5, lw=1.5, color=cols[i], label=L(f"mulai dari {STATES[i]}", f"start from {DISP[i].lower()}"))
    d0 = dist_curve(A_g, sp_g["pi"], 2, 15)[1]
    ax.semilogy(kk[1:], d0 * lam2(sp_g) ** (kk[1:] - 1), ls="--", lw=1, color=C_GRAY, label=L(r"acuan $|\lambda_2|^{k}$", r"reference $|\lambda_2|^{k}$"))
    ax.set_ylim(1e-6, 2)
    ax.set_xticks(range(0, 16, 3))
    ax.set_xlabel(L("$k$ (hari)", "$k$ (days)"))
    ax.set_ylabel(r"$\|\mathbf{x}_k-\boldsymbol{\pi}\|_2$")
    ax.set_title(L("(a) Model seluruh data", "(a) Pooled model"), fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax = axs[1]
    for A, sp, c, lab in ((A_w, sp_w, C_BLUE, L("musim hujan", "wet season")), (A_d, sp_d, C_ORANGE, L("musim kemarau", "dry season"))):
        worst = [max(np.linalg.norm(np.linalg.matrix_power(A, k)[:, i] - sp["pi"]) for i in range(R)) for k in kk]
        ax.semilogy(kk, worst, marker="o", ms=3.5, lw=1.5, color=c, label=f"{lab} ($|\\lambda_2|$={lam2(sp):.3f})".replace(".", DEC))
    ax.set_ylim(1e-6, 2)
    ax.set_xticks(range(0, 16, 3))
    ax.set_xlabel(L("$k$ (hari)", "$k$ (days)"))
    ax.set_title(L("(b) Kasus terburuk per musim", "(b) Worst case per season"), fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.savefig(FIG / "rain_fig2_konvergensi.png")
    plt.close(fig)


def fig_eval(ev, eval_out, n_folds):
    ks = np.arange(1, KMAX + 1)
    style = {
        "markov": (C_BLUE, "o", L("Markov (global)", "Markov (pooled)")),
        "markov_musiman": (C_AQUA, "s", L("Markov musiman", "Seasonal Markov")),
        "persistensi": (C_ORANGE, "^", L("Persistensi", "Persistence")),
        "klimatologi": (C_GRAY, "D", L("Klimatologi", "Climatology")),
        "klimatologi_musiman": ("#8f8d86", "x", L("Klimatologi musiman", "Seasonal climatology")),
    }
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for m, (c, mk, lab) in style.items():
        ls = "--" if m.startswith("klimatologi") else "-"
        axs[0].plot(ks, [ev[k][m]["brier"].mean() for k in ks], color=c, marker=mk, ms=4, lw=1.5, ls=ls, label=lab)
    axs[0].yaxis.set_major_formatter(COMMA)
    axs[1].yaxis.set_major_formatter(COMMA)
    axs[0].set_ylabel(L("Skor Brier (lebih kecil lebih baik)", "Brier score (smaller is better)"))
    axs[0].set_title(L(f"(a) Skor Brier (gabungan {n_folds} lipatan)", f"(a) Brier score (pooled over {n_folds} folds)"), fontsize=9)
    axs[0].legend(fontsize=7, frameon=False, loc="center", bbox_to_anchor=(0.62, 0.55))
    for m in ("markov", "markov_musiman"):
        c, mk, lab = style[m]
        sk = np.array([eval_out[k][m]["skill_vs_clim_musiman"] for k in ks])
        lo = np.array([eval_out[k][m]["skill_clim_musiman_ci"][0] for k in ks])
        hi = np.array([eval_out[k][m]["skill_clim_musiman_ci"][1] for k in ks])
        axs[1].fill_between(ks, lo, hi, color=c, alpha=0.18, lw=0)
        axs[1].plot(ks, sk, color=c, marker=mk, ms=4, lw=1.5, label=lab)
    axs[1].axhline(0, color="#0b0b0b", lw=0.8)
    axs[1].set_ylabel(L("Skill vs klimatologi musiman", "Skill vs seasonal climatology"))
    axs[1].set_title(L("(b) Skill dan selang 95%", "(b) Skill and 95% interval"), fontsize=9)
    axs[1].legend(fontsize=7, frameon=False, loc="upper right")
    for a in axs:
        a.set_xlabel(L("Horizon prediksi $k$ (hari)", "Forecast horizon $k$ (days)"))
        a.set_xticks(ks)
    fig.savefig(FIG / "rain_fig3_evaluasi.png")
    plt.close(fig)


def fig_monthly(info):
    fig, ax = plt.subplots(figsize=(3.4, 2.3), constrained_layout=True)
    ms = np.arange(1, 13)
    vals = [100 * info["monthly_wet_frac"][m] for m in ms]
    cols = [C_BLUE if m in info["wet_months"] else "#b9b8b2" for m in ms]
    ax.bar(ms, vals, color=cols, width=0.7)
    ax.axhline(100 * info["overall_wet_frac"], color=C_GRAY, lw=1, ls="--")
    # label di atas batang Jul-Sep yang pendek agar tidak menimpa batang musim hujan
    ax.text(8, 100 * info["overall_wet_frac"] + 1.5, L("rerata", "mean"), ha="center", va="bottom", fontsize=7, color=C_GRAY,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xticks(ms, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel(L("Hari hujan (%)", "Rainy days (%)"))
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel(L("Bulan", "Month"))
    fig.savefig(FIG / "rain_fig4_klimatologi_bulanan.png")
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(SEED)
    FIG.mkdir(exist_ok=True)
    dates, mm = load()
    s = discretize(mm)
    months = np.array([d.month for d in dates])
    n = len(s)
    blocks = hydro_blocks(dates)

    # ===== Model akhir (seluruh data): untuk analisis spektral deskriptif =====
    M_all = fit(s, months, [(0, n - 1)])
    sinfo = M_all["info"]
    season = M_all["wet"]
    C_g, C_w, C_d = M_all["C"]["global"], M_all["C"]["hujan"], M_all["C"]["kemarau"]
    A_g, A_w, A_d = M_all["A"]["global"], M_all["A"]["hujan"], M_all["A"]["kemarau"]
    sp_g, sp_w, sp_d = M_all["sp"]["global"], M_all["sp"]["hujan"], M_all["sp"]["kemarau"]

    checks = {}
    for name, A, sp in (("global", A_g, sp_g), ("hujan", A_w, sp_w), ("kemarau", A_d, sp_d)):
        err_diag = max(float(np.abs(power_diag(sp, k) - np.linalg.matrix_power(A, k)).max()) for k in (1, 2, 7, 30))
        far = np.linalg.matrix_power(A, 2000)
        checks[name] = {
            "col_sum_err": float(np.abs(A.sum(axis=0) - 1).max()),
            "eigenvalues": [complex(x) for x in sp["w"]],
            "lambda1_err": float(abs(sp["w"][0] - 1)),
            "pi_residual": float(np.abs(A @ sp["pi"] - sp["pi"]).max()),
            "pi_vs_A2000_err": float(np.abs(far - sp["pi"][:, None]).max()),
            "diag_vs_matrix_power_err": err_diag,
            "cond_P": sp["cond"],
            "distinct_eigs": bool(len({round(abs(x), 9) for x in sp["w"]}) == R),
            "has_complex": bool(np.abs(sp["w"].imag).max() > 1e-12),
        }

    # ===== Validasi silang per tahun hidrologis =====
    evs, fold_info = [], []
    for f, test in enumerate(blocks):
        train = [b for i, b in enumerate(blocks) if i != f]
        M = fit(s, months, train)
        ev_f = evaluate(s, months, M, test)
        evs.append(ev_f)
        fi = {
            "test": [str(dates[test[0]]), str(dates[test[1]])],
            "train": [[str(dates[a]), str(dates[b])] for a, b in train],
            "n_test_days": test[1] - test[0] + 1,
            "wet_months_train": M["info"]["wet_months"],
            "lambda2": {k: lam2(M["sp"][k]) for k in M["sp"]},
            "pi": {k: M["sp"][k]["pi"].tolist() for k in M["sp"]},
            "skill_musiman_vs_clim_musiman": {},
            "skill_global_vs_clim_musiman": {},
            "brier": {},
        }
        for k in range(1, KMAX + 1):
            ref = ev_f[k]["klimatologi_musiman"]["brier"].mean()
            fi["skill_musiman_vs_clim_musiman"][k] = float(1 - ev_f[k]["markov_musiman"]["brier"].mean() / ref)
            fi["skill_global_vs_clim_musiman"][k] = float(1 - ev_f[k]["markov"]["brier"].mean() / ref)
            fi["brier"][k] = {m: float(ev_f[k][m]["brier"].mean()) for m in MODELS}
        fold_info.append(fi)
    ev = pool(evs)

    eval_out = {}
    for k in range(1, KMAX + 1):
        sizes = [len(e[k]["markov"]["brier"]) for e in evs]  # pasangan per tahun uji
        row = {m: {"brier": float(ev[k][m]["brier"].mean()), "acc": float(ev[k][m]["hit"].mean())} for m in MODELS}
        ref_s = ev[k]["klimatologi_musiman"]["brier"]
        ref_g = ev[k]["klimatologi"]["brier"]
        for m in ("markov", "markov_musiman", "persistensi"):
            row[m]["skill_vs_clim_musiman"] = float(1 - ev[k][m]["brier"].mean() / ref_s.mean())
            row[m]["skill_clim_musiman_ci"] = list(year_bootstrap_skill(ev[k][m]["brier"], ref_s, sizes, rng))
            row[m]["skill_vs_clim_global"] = float(1 - ev[k][m]["brier"].mean() / ref_g.mean())
            row[m]["skill_clim_global_ci"] = list(year_bootstrap_skill(ev[k][m]["brier"], ref_g, sizes, rng))
        row["klimatologi_musiman"]["skill_vs_clim_global"] = float(1 - ref_s.mean() / ref_g.mean())
        row["n_test"] = int(len(ev[k]["markov"]["brier"]))
        eval_out[k] = row

    o2 = order2_eval(s, months, blocks, rng)
    bench = benchmark(A_g, sp_g)
    ci = {"global": mc_ci(C_g, rng), "hujan": mc_ci(C_w, rng), "kemarau": mc_ci(C_d, rng)}
    mix = {nm: mixing_steps(A, sp["pi"]) for nm, A, sp in (("global", A_g, sp_g), ("hujan", A_w, sp_w), ("kemarau", A_d, sp_d))}

    results = {
        "config": {"n_days": n, "thresholds_mm": THRESH, "seed": SEED, "skill_ci": f"bootstrap blok-tahun, {NB_SKILL} replikasi",
                   "evaluation": "validasi silang 25 lipatan per tahun hidrologis (1 Des - 30 Nov)",
                   "folds": [{"start": str(dates[a]), "end": str(dates[b]), "days": b - a + 1} for a, b in blocks]},
        "rain_summary": rain_summary(mm, s, blocks),
        "state_counts_all": np.bincount(s, minlength=R).tolist(),
        "season": {"wet_months": sinfo["wet_months"], "overall_wet_frac": sinfo["overall_wet_frac"], "monthly_wet_frac": sinfo["monthly_wet_frac"], "days_wet_season": int(season.sum()), "days_dry_season": int((1 - season).sum())},
        "counts": {"global": C_g.tolist(), "hujan": C_w.tolist(), "kemarau": C_d.tolist()},
        "A": {"global": A_g.tolist(), "hujan": A_w.tolist(), "kemarau": A_d.tolist()},
        "pi": {"global": sp_g["pi"].tolist(), "hujan": sp_w["pi"].tolist(), "kemarau": sp_d["pi"].tolist(), "klimatologi": M_all["clim"].tolist()},
        "lambda2_abs": {"global": lam2(sp_g), "hujan": lam2(sp_w), "kemarau": lam2(sp_d)},
        "eigenvalues": {k: [[float(x.real), float(x.imag)] for x in checks[k]["eigenvalues"]] for k in checks},
        "mixing_steps_eps001": mix,
        "bootstrap95": ci,
        "checks": {k: {a: (b if a != "eigenvalues" else None) for a, b in v.items()} for k, v in checks.items()},
        "second_order_test": second_order_lr(s),
        "second_order_test_seasonal": {"hujan": second_order_lr_masked(s, season == 1), "kemarau": second_order_lr_masked(s, season == 0)},
        "order2_k1": o2,
        "evaluation": eval_out,
        "folds": fold_info,
        "benchmark_us": bench,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2, default=float))

    fig_matrices(A_g, A_w, A_d)
    fig_convergence(A_g, sp_g, A_w, sp_w, A_d, sp_d)
    fig_eval(ev, eval_out, len(blocks))
    fig_monthly(sinfo)

    # ---- Ringkasan terminal
    np.set_printoptions(precision=4, suppress=True)
    print(f"n={n}; lipatan:", [(str(dates[a]), str(dates[b])) for a, b in blocks])
    print("state counts (all):", results["state_counts_all"], "| wet months (all):", sinfo["wet_months"], "| wet days:", int(season.sum()), "dry days:", int((1 - season).sum()))
    for nm, A, sp in (("global", A_g, sp_g), ("hujan", A_w, sp_w), ("kemarau", A_d, sp_d)):
        print(f"\n[{nm}] A=\n{A}\n eig={np.round(sp['w'], 4)}  pi={sp['pi']}  |l2|={lam2(sp):.4f}  mix={mix[nm]}  cond(P)={sp['cond']:.2f}")
        print("  CI:", {a: round(b, 3) for a, b in ci[nm].items() if a.startswith("lam")}, "pi:", np.round(ci[nm]["pi_lo"], 3), np.round(ci[nm]["pi_hi"], 3))
        print("  checks:", {a: b for a, b in checks[nm].items() if a != "eigenvalues"})
    print("\n2nd-order LR:", results["second_order_test"], results["second_order_test_seasonal"], "\nOrde-2 k=1:", o2)
    print("\nPer lipatan:")
    for fi in fold_info[:3] + fold_info[-1:]:
        print(" ", fi["test"], "wet:", fi["wet_months_train"], "l2:", {k: round(v, 3) for k, v in fi["lambda2"].items()},
              "BSS musiman vs clim_musiman k=1,2,3,5,7:", [round(fi["skill_musiman_vs_clim_musiman"][k], 3) for k in (1, 2, 3, 5, 7)])
    print("\nGabungan: k | Brier [markov, musiman, persist, klim, klim_musiman] | acc | BSS vs klim_musiman: markov, musiman (CI) | n")
    for k in range(1, KMAX + 1):
        r = eval_out[k]
        print(k, [round(r[m]["brier"], 3) for m in MODELS], [round(r[m]["acc"], 3) for m in MODELS],
              "| g:", round(r["markov"]["skill_vs_clim_musiman"], 3), "| z:", round(r["markov_musiman"]["skill_vs_clim_musiman"], 3), np.round(r["markov_musiman"]["skill_clim_musiman_ci"], 3),
              "| z vs klim global:", round(r["markov_musiman"]["skill_vs_clim_global"], 3), "| n=", r["n_test"])
    print("\nbenchmark (us):", {k: {a: round(b, 1) for a, b in v.items()} for k, v in bench.items()})


if __name__ == "__main__":
    main()
