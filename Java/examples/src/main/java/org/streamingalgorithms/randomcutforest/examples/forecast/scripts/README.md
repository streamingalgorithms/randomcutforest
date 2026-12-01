# Forecasting runs

Scripts that reproduce the forecasting experiments with the runners in the `forecast` package.
Each script builds the examples jar itself (`mvn -q -DskipTests package -pl examples -am`) and can be
started from any directory inside the repository; output directories are taken relative to where the
script is called from. Every run writes `run.txt` (its resolved settings), `results.csv` (one row per
seed, table, forecaster and metric), `summary.txt` (mean and standard deviation over the seeds) and
`detail.txt` (any failure).

| File | What it does |
|---|---|
| `run_lorenz.sh` | Lorenz '63 and the two-scale Lorenz '96 (`CastLorenz`, `CastStream`). Modes: `reference`, `noise`, `stream`, `spacing`, `all`, `smoke`; see the header of the script. |
| `run_writeup.sh` | Every forecasting table and figure of the writeup (`CastStream`), then `tables.py` and `figures.py`. |
| `match_spacings.py` | Joins the `spacing` runs of `run_lorenz.sh` by forecaster and elapsed lead time. |
| `castlib.py`, `tables.py`, `figures.py` | Read the `CastStream` runs of `run_writeup.sh` and write `tables.tex` and the figures. |

Requirements: a JDK with the `jdk.incubator.vector` module (the published runs used Java 25), Maven, bash (for `run_lorenz.sh`), and python3 with matplotlib (for
`run_writeup.sh`).

Start with `bash run_lorenz.sh smoke`, which runs every Lorenz mode at a tiny size in a few minutes.

## Noise models on Lorenz '63

`run_lorenz.sh noise` runs two observation models on the same noise draw:

- **per coordinate**: the inputs `x` and `xyz` read x, y and z, each with its own independent
  Laplace or Gaussian noise of variance 0.05 times that coordinate's variance over the warm-up;
- **derived**: the input `x modes r` reads only the noisy x and forms its level, velocity and
  acceleration from x(t), x(t - r) and x(t - 2r) (an orthonormal rotation, past values only), so
  the noise of the derived coordinates comes from the measurement of x alone. At r = 1 the velocity
  and acceleration carry little signal next to that noise; larger r trade timeliness for signal.

## The taxi series

`run_writeup.sh` reads the NAB `nyc_taxi` series (half-hourly counts, `timestamp,value` with a header
line), by default from `examples/data/nyc_taxi.csv`; pass another path as its fourth argument. It
comes from the Numenta Anomaly Benchmark, https://github.com/numenta/NAB (`data/realKnownCause/nyc_taxi.csv`).
