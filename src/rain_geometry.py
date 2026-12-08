"""Geometri konvergensi rantai Markov pada simpleks peluang (IF2123).

Distribusi x=(C,R,L) hidup pada segitiga (simpleks) di bidang 1^T x = 1. Karena 1^T v_i = 0
untuk i>=2, v_2 dan v_3 sejajar dengan bidang itu. Skrip ini memplot lintasan x_k dari tiga
keadaan awal untuk matriks musiman dan mengukur sudut antara x_k - pi dan garis v_2.

Masukan : src/results_rain.json    Keluaran: src/results_rain_geometry.json,
                                    figures/rain_fig6_simplex.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import rain_markov as rm  # noqa: E402

plt = rm.plt
OUT = rm.OUT_DIR / "results_rain_geometry.json"
VERT = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # C, R, L
COLS = [rm.C_BLUE, rm.C_ORANGE, rm.C_AQUA]


def to_xy(x: np.ndarray) -> np.ndarray:
    return np.asarray(x) @ VERT


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    c = abs(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def main() -> None:
    res = json.loads((rm.OUT_JSON).read_text())
    A = {k: np.array(v) for k, v in res["A"].items()}
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    for ax, key, title in ((axs[0], "hujan", rm.L("(a) Musim hujan", "(a) Wet season")), (axs[1], "kemarau", rm.L("(b) Musim kemarau", "(b) Dry season"))):
        sp = rm.spectral(A[key])
        pi, v2 = sp["pi"], np.real(sp["V"][:, 1])
        v2 = v2 / np.linalg.norm(v2)
        assert abs(v2.sum()) < 1e-12 and abs(np.real(sp["V"][:, 2]).sum()) < 1e-12
        # garis v_2 melalui pi, dipotong pada segitiga
        ts = np.linspace(-2, 2, 4001)
        line = pi[None, :] + ts[:, None] * v2[None, :]
        ok = (line >= -1e-12).all(axis=1)
        lxy = to_xy(line[ok])
        ax.fill(VERT[:, 0], VERT[:, 1], color="#f3f2ee", zorder=0)
        ax.plot(*np.vstack([VERT, VERT[:1]]).T, color="#52514e", lw=0.9, zorder=1)
        ax.plot(lxy[:, 0], lxy[:, 1], ls="--", lw=1, color=rm.C_GRAY, zorder=2, label=rm.L(r"garis $\mathbf{v}_2$ melalui $\boldsymbol{\pi}$", r"line $\mathbf{v}_2$ through $\boldsymbol{\pi}$"))
        out[key] = {"pi": pi.tolist(), "lambda": [float(abs(x)) for x in sp["w"]], "angles_deg": {}}
        for s in range(3):
            x = np.zeros(3)
            x[s] = 1.0
            traj = [x]
            for k in range(1, 8):
                traj.append(np.linalg.matrix_power(A[key], k) @ x)
            traj = np.array(traj)
            xy = to_xy(traj)
            ax.plot(xy[:, 0], xy[:, 1], "-o", ms=3.2, lw=1.3, color=COLS[s], zorder=3, label=rm.L(f"mulai dari {rm.STATES[s]}", f"start from {rm.DISP[s].lower()}"))
            for k in (1, 2, 3, 4):
                out[key]["angles_deg"][f"{rm.STATES[s]}_k{k}"] = angle_deg(traj[k] - pi, v2)
        pxy = to_xy(pi)
        ax.plot(*pxy, marker="*", ms=11, color="#0b0b0b", zorder=4, label=r"$\boldsymbol{\pi}$")
        for name, v, off in zip(rm.TICKS, VERT, ((-10, -9), (10, -9), (0, 6))):
            ax.annotate(name, v, textcoords="offset points", xytext=off, ha="center", fontsize=9, fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, frameon=False, loc="outside lower center", ncol=5, handlelength=1.6, columnspacing=1.2)
    fig.savefig(rm.FIG / "rain_fig6_simplex.png")
    plt.close(fig)

    ang3 = [v for key in ("hujan", "kemarau") for n, v in out[key]["angles_deg"].items() if n.endswith("_k3")]
    ang2 = [v for key in ("hujan", "kemarau") for n, v in out[key]["angles_deg"].items() if n.endswith("_k2")]
    out["max_angle_k2_deg"] = max(ang2)
    out["max_angle_k3_deg"] = max(ang3)
    OUT.write_text(json.dumps(out, indent=2))
    print("sudut maks k=2:", round(max(ang2), 2), "k=3:", round(max(ang3), 2))
    for key in ("hujan", "kemarau"):
        print(key, {n: round(v, 2) for n, v in out[key]["angles_deg"].items()})


if __name__ == "__main__":
    main()
