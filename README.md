# Will it rain in Bandung? A seasonal Markov chain

This is the code for my IF2123 Linear and Geometric Algebra paper. It models the daily rainfall in Bandung (my hometown) from December 2001 to November 2026 as a Markov chain with three states:

- **C**: clear, under 1 mm
- **L**: light rain, 1 to under 10 mm
- **H**: moderate to heavy rain, 10 mm or more

The wet season and the dry season each have their own transition matrix.

The forecast $k$ days ahead is $\mathbf{x}_k = A^k \mathbf{x}_0$, and $A^k$ is calculated with diagonalization:

$$A^k = P D^k P^{-1}$$

The second largest eigenvalue $\lambda_2$ tells us how fast today's weather is forgotten. The eigenvector for $\lambda = 1$ is the stationary distribution $\boldsymbol{\pi}$, which is the long-run weather pattern.

**Interactive demo:** try it at [headns.pages.dev/projects/rainfall-markov/demo](https://headns.pages.dev/projects/rainfall-markov/demo/), or open [`docs/index.html`](docs/index.html) in your browser. Pick a season, today's weather, and how many days ahead you want to look. It shows the forecast, its path on the probability simplex, how fast it converges, and the diagonalization step by step.

![Transition matrices](figures/en/rain_fig1_matriks_transisi.png)

## Main results

In short, today's weather in Bandung only helps to predict rain for about the next four days. After that, knowing the season is practically all that matters.

- In the long run, 6.6% of days are clear in the wet season and 39.7% in the dry season.
- $\lambda_2$ is about 0.43 in the wet season and 0.55 in the dry season, so today's weather is forgotten faster in the wet season. Its effect is practically gone after 6 to 9 days.
- Compared to seasonal climatology, the Brier skill is 13.0% for tomorrow and drops below 1% starting from day 5.

## What's in here

| Path | What it does |
| --- | --- |
| `src/fetch_rain.py` | Downloads the daily rainfall for the center of Bandung from Open-Meteo |
| `src/fetch_rain_points.py` | Does the same for three other ERA5 cells around the city (north, east, northeast) |
| `src/rain_markov.py` | Calculates the transition matrices, eigenvalues, eigenvectors, and stationary distributions, then runs the cross-validation, order test, and timing benchmark |
| `src/rain_extra.py` | Tests other thresholds, locations, and periods, and solves the $3 \times 3$ eigenproblem analytically |
| `src/rain_geometry.py` | Calculates the paths on the probability simplex |
| `src/rain_yearboot.py` | Calculates the confidence intervals of $\boldsymbol{\pi}$ and $\lvert\lambda_2\rvert$ by resampling whole years |
| `src/export_web.py` | Writes `docs/data.js` for the demo |
| `src/results_*.json` | The saved results |
| `data/` | The downloaded data and its metadata |
| `figures/en/` | The figures |

## Running it

You need Python 3.11 or newer.

```bash
python -m venv .venv
.venv/bin/pip install numpy matplotlib
.venv/bin/python -I src/rain_markov.py
.venv/bin/python -I src/rain_extra.py
.venv/bin/python -I src/rain_geometry.py
.venv/bin/python -I src/rain_yearboot.py
.venv/bin/python -I src/export_web.py
```

This recalculates `src/results_*.json` and `docs/data.js`. The random seed is always 2123, so you should get the same results every time, except for the timing benchmark.

To redraw the figures in `figures/en/`, run the first three scripts with `PAPER_LANG=en`. In that mode, the JSON files go to `src/_en_check/`, so the saved results don't change.

## Data

The weather data is provided by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0) from the ERA5 reanalysis by Copernicus/ECMWF. The values are averages over 0.25° grid cells, not station observations.

The download scripts set `models=era5` explicitly. At this location, the default Open-Meteo data switches from ERA5 to ECMWF IFS in January 2017, which would mix two different models in one series.
