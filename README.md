# Will it rain in Bandung? A seasonal Markov chain

Code for my IF2123 Linear and Geometric Algebra paper. Daily rainfall in Bandung (Dec 2001 to Nov 2026) is modeled as a three-state Markov chain, with one transition matrix for the wet season and one for the dry season:

- **C** clear, < 1 mm
- **L** light rain, 1 to < 10 mm
- **H** moderate to heavy rain, ≥ 10 mm

The forecast `k` days ahead is `x_k = A^k x_0`, computed by diagonalization, `A^k = P D^k P^-1`. The eigenvalues say how fast today's weather is forgotten, and the eigenvector for λ = 1 is the long-run (stationary) distribution.

**Interactive demo:** [headns.pages.dev/projects/rainfall-markov/demo](https://headns.pages.dev/projects/rainfall-markov/demo/), or open [`docs/index.html`](docs/index.html) in a browser. Pick a season, today's weather and a horizon, and it shows the forecast, the path on the probability simplex, the convergence rate and the eigen decomposition step by step.

![Transition matrices](figures/en/rain_fig1_matriks_transisi.png)

## What's in here

| Path | What it does |
| --- | --- |
| `src/fetch_rain.py` | Downloads daily precipitation for central Bandung from the Open-Meteo archive |
| `src/fetch_rain_points.py` | Same for three more grid points (north, east, south) |
| `src/rain_markov.py` | Transition matrices, eigenvalues and eigenvectors, stationary distributions, leave-one-year-out cross-validation, order test, timing benchmark |
| `src/rain_extra.py` | Robustness checks (thresholds, locations, sub-periods) and the analytic 3×3 eigen solution |
| `src/rain_geometry.py` | Trajectories on the probability simplex |
| `src/rain_yearboot.py` | Year-block bootstrap intervals for π and \|λ₂\| |
| `src/export_web.py` | Writes `docs/data.js` for the demo |
| `src/results_*.json` | Saved results |
| `data/` | The downloaded data and download metadata |
| `figures/en/` | Figures |

## Running it

```bash
python -m venv .venv
.venv/bin/pip install numpy matplotlib
.venv/bin/python -I src/rain_markov.py
.venv/bin/python -I src/rain_extra.py
.venv/bin/python -I src/rain_geometry.py
.venv/bin/python -I src/rain_yearboot.py
.venv/bin/python -I src/export_web.py
```

These recompute `src/results_*.json` and `docs/data.js`. The seed is fixed (2123), so everything except the timing benchmark comes out the same. To redraw the figures in `figures/en/`, run the first three scripts with `PAPER_LANG=en` (in that mode the JSON goes to `src/_en_check/` and the saved results are left alone).

## Main results

- Clear days make up 14.0% of the long run in the wet season and 47.1% in the dry season.
- The second eigenvalue is about 0.49 (wet) and 0.54 (dry), so the influence of today's weather is practically gone after 7 to 9 days.
- Compared with seasonal climatology, the Brier skill is 14.0% for tomorrow and drops below 1% from day 5.

## Data

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), from the ERA5 and ERA5-Land reanalyses (Copernicus/ECMWF). Values are grid-cell averages, not station observations.
