# CESM/CAM ensemble workflow for QuadTune (in development)

Tools for running a QuadTune perturbed-parameter ensemble with CAM/CESM on
NCAR's Derecho/Casper and turning its output into QuadTune input.

Requirements: Python 3.9+ with numpy, netCDF4 and PyYAML (e.g. `module load conda; conda activate npl`);
for the QuadTune step also scipy, scikit-learn, pandas, xarray, plotly and dash.

## Two ways to work: notebook or command line

**JupyterHub notebook** (`quadtune_ensemble.ipynb`, standard NPL 2026b kernel): the
whole workflow in one place. Part A sets up and submits the ensemble (describe
the default case, look up parameter defaults, choose parameters and values, check,
preview the cost, submit), Part B follows the runs and builds the regional
files, Part C runs QuadTune and shows its plots. The notebook runs on Casper; it
submits the ensemble through a small job on Derecho's `develop` queue, which
creates and submits the cases there.

**Command line** (`qt_ensemble.py`, below). Both use the same settings file,
`experiment.yaml`, so you can switch between them.

What you provide is a **default case**: a CESM case you have created, configured,
built and submitted yourself. Its own run is the ensemble's reference point; the
ensemble members are clones of it that reuse its executable and each change one
parameter value.

**Cost guard:** before anything is submitted, the cost of the new runs is estimated
from the default case's own speed (its CIME timing files, or its coupler log while
it is still running), and you confirm it by typing the estimated core-hours
(`CONFIRM = ...` in the notebook; a prompt on the command line). `check` also warns
if a run would need longer than its wall-clock limit.

**One-sided ranges:** normally a parameter's default value lies between its low and
high perturbed values. QuadTune also works when both are larger (or both smaller)
than the default; `check` asks you to confirm that by listing the parameter in
`one_sided_params`.

## Workflow: `qt_ensemble.py`

You need one existing CESM case with the default parameter values. It must be
built, and run (or running), since its output is the reference point.
The ensemble members are clones of it that reuse its executable.

1. **Create a settings file** for the experiment:

       python qt_ensemble.py init /glade/work/$USER/qt_experiments/mytune --default-case /glade/derecho/scratch/$USER/mycase_dflt

   This makes the experiment folder and writes `experiment.yaml` in it. The
   folder's name (`mytune`) is the experiment's name, which is also part of the
   ensemble's case names (`mytune_<param>m`, `mytune_<param>p`). Every other
   command takes the folder with `-c` (the path of its `experiment.yaml` also works).
   Edit `experiment.yaml`: list the parameters to tune,
   each with a `[low, high]` pair, and the number of years to average (`nyears`).
   The parameters already set in your `user_nl_cam` are listed there as examples.

2. **Check it** (changes nothing; works on Derecho or Casper):

       python qt_ensemble.py check -c /glade/work/$USER/qt_experiments/mytune

   Checks, among other things, that every parameter exists in the default
   case's `atm_in`, that the default value lies between low and high, that
   the default case is built, that output will be on the native grid as monthly
   files, and that the runs are long enough for the averaging period.

3. **Submit the ensemble** (on Derecho):

       python qt_ensemble.py submit -c /glade/work/$USER/qt_experiments/mytune --dry-run   # preview
       python qt_ensemble.py submit -c /glade/work/$USER/qt_experiments/mytune

   For each parameter, two cases `<name>_<param>m` and `<name>_<param>p` are
   cloned from the default case and given the low or high value in
   `user_nl_cam` (plus any `tied_params`). Then `case.setup` and `preview_namelists`
   run, and the case is submitted only if its `atm_in` differs from the
   default's in exactly the intended settings. A small follow-up job is queued for each case
   (Derecho `develop` queue) that builds its regional file as soon as the run
   and archiving finish. Cases that already exist are skipped, so rerunning
   `submit` after a failure is safe. Logs are in `mytune/logs/`.

4. **Watch progress:**

       python qt_ensemble.py status -c /glade/work/$USER/qt_experiments/mytune

   **Made a mistake that affects every run?** This cancels all of the
   experiment's queued and running jobs (submit job, runs, archiving,
   regional-file jobs, resubmits), after listing them and asking you to type
   their number:

       python qt_ensemble.py cancel -c /glade/work/$USER/qt_experiments/mytune

   It finds the jobs in PBS's queue (on Casper it also looks at Derecho's): any
   job that runs in one of the member cases or writes its log into the experiment
   folder, plus the jobs recorded at submission. The default case's own jobs are
   never cancelled. Case folders are left in place; to start over, delete them
   (and their archive folders) and submit again.

5. **Build any missing regional files** (e.g. the default case's, or after
   runs with RESUBMIT > 0):

       python qt_ensemble.py regional -c /glade/work/$USER/qt_experiments/mytune

   Regional files go to `mytune/regional_files/`, named
   `<name>_<member>_<box>_Regional.nc`, e.g. `mytune_clubb_c8m_20x20_Regional.nc`
   (member = `dflt`, `<param>m`, `<param>p`; `20x20` = the box size in degrees,
   setting `box_size`). The observations file QuadTune compares against,
   `OBS_20x20.nc`, is made
   there too (see below), and checked against the default run: a warning
   is printed if a metric's observations differ wildly from the model in
   size (units?) or pattern (sign or definition?).

6. **Run QuadTune**, in a Jupyter notebook or from the command line.

   *JupyterHub (Open OnDemand):* open `quadtune_ensemble.ipynb` with the
   standard **NPL 2026b** kernel, which has everything QuadTune needs (older
   NPL kernels lack plotly and dash), set the experiment folder, and run the
   cells.
   The plots appear in the notebook through the Jupyter server's proxy (the last
   cell gives a link to open them in a separate browser tab).

   *Command line:*

       python qt_ensemble.py tune -c /glade/work/$USER/qt_experiments/mytune              # text + plots
       python qt_ensemble.py tune -c /glade/work/$USER/qt_experiments/mytune --no-plots   # text only

   The plots are then served at http://127.0.0.1:8010/ on the machine you're
   on; from your own computer, tunnel to it first (the command prints how).

   What to tune is set in a `tune:` section of `experiment.yaml` (or in the
   notebook), e.g.

       tune:
         metrics: [SWCF, LWCF, PRECT]   # tuned toward observations (default these)
         extra_metrics: [TMQ]           # shown, not tuned
         params: [clubb_c8, cldfrc_dp1, micro_mg_dcs]   # default: all
         regularization: 0.0            # price of moving params from their defaults
         penalty: [0.0, 0.0, 0.0]       # one per tuned metric: push its global-mean bias to 0
         obs_offset: [0.0, 0.0, 0.0]    # one per tuned metric: tune toward obs + offset
         param_bounds: {clubb_c8: [4.0, 5.0]}

   (all keys are listed at the top of `qt_tune.py`; the notebook's step C1
   explains regularization, penalty and obs_offset, with examples). This writes an ordinary
   QuadTune config file, `mytune/tune/quadtune_config.py`, and runs QuadTune
   with it. To change something the `tune:` section doesn't cover, edit that
   file and delete its "Regenerated ..." line so that it is kept.
   QuadTune's self-test of recovering a known parameter change is off by
   default (`self_test: true` turns it on): with many parameters it often
   fails because several parameter combinations fit about equally well.
   Metrics whose names contain one another (SWCF and MSWCF) can't be used
   together, because QuadTune matches metric names by substring.

## Test mode: `qt_testmode.py`

Before spending the core-hours of a real ensemble, you can try the whole
pipeline with a few short runs. From a real experiment's settings,

    python qt_testmode.py make -c /glade/work/$USER/qt_experiments/mytune

writes a separate test experiment in `mytune_test/` (cases `mytune_test_*`):
only 2 of the parameters (`--params` to choose), the default settings rerun
as a new case (`mytune_test_dflt`, so your default case isn't touched),
5-day runs (`--days`) with daily output in the first history file, and
regional files that average all of a run's output. Then use the usual
commands on `mytune_test` (`check`, `submit`, `status`, `regional`, `tune`,
`cancel`): everything after `make` is the real pipeline, so a test that works
shows that each step works. The QuadTune results of a test mean nothing.
With 1920 cores a test of 5 runs costs about 700 core-hours, mostly model
startup. `python qt_testmode.py clean -c .../mytune_test` deletes the test's cases,
their output and the test folder afterwards. In the notebook this is Part T.

`qt_testmode.py` holds everything specific to the test. The settings it uses are
general ones a real experiment can use too (see the `init` template):
`user_nl_cam` (extra settings for every new case), `clone_default` (rerun
the default settings as a new case), `averaging: all_output` and `note`.

## Choosing and adding metrics: `metrics.yaml`

The variables in the regional files are defined in `metrics.yaml`, one entry
per metric, as an expression of CAM history-file fields:

    PRECT:
      expr: (PRECC + PRECL) * 24 * 3600 * 1000
      units: mm/day
    U200:
      expr: at(U, 200)          # U on the model level nearest 200 hPa
      units: m/s

To add a metric, add an entry (its fields must be in the monthly history
output; add them to `fincl1` if needed). In `experiment.yaml`, `metrics:`
selects which metrics to write (default: all), and `metrics_file:` points to
your own copy of the table. `qt_ensemble.py check` verifies that every field
exists in the default case's history files before anything is submitted.

### Observations

Each metric can name the observations QuadTune should tune it toward:

    PRECT:
      expr: (PRECC + PRECL) * 24 * 3600 * 1000
      units: mm/day
      obs:
        dataset: GPCP v2.3 (1983-2025)
        file: $ADF_OBS/PRECT_GPCP_v2.3_monthly_climo_198301-202512.nc
        expr: PRECT            # converted to the metric's units

`build_obs.py` (run by `qt_ensemble.py regional`, or on its own:
`python build_obs.py --box-size 20 --outfile OBS_20x20.nc`) averages these
into the same boxes and regions as the model, with the same rule for cells on
box edges (each cell counts once). Cells with missing data are left out. Obs files must be on a regular
lat/lon grid; monthly climatologies are averaged with equal month weights,
like the model's annual mean.

Current sources (most from the ADF obs collection, `/glade/campaign/cgd/amp/amwg/ADF_obs`):
CERES-EBAF Ed4.1 for SWCF, MSWCF, LWCF, RESTOM, FLNTC, FSNTC; GPCP v2.3 for
PRECT; ERA5 for O500, PSL, TGCLDLWP, TGCLDIWP; CALIPSO-GOCCP for CLDTOT;
ERA-Interim for TMQ, LHFLX, SHFLX (from the E3SM diagnostics obs collection,
since the ADF ERA-Interim file has no SHFLX). U10 has no observations yet:
no global observed 10-m wind speed is available (ERA-Interim and ERA5 files
only have its eastward component; CCMP and OAFlux cover the oceans only).
`qt_ensemble.py check` warns about metrics without observations.

The averaging was checked against the earlier `20_OBS.nc` made by the CLUBB
diagnostics package: with its conventions (cells on box edges counted in
both boxes, pi = 3.1415) the box values for SWCF, LWCF, FLNTC, LHFLX, SHFLX,
TMQ and PSL are reproduced to float32 precision. That file had errors that
the new one fixes: no PRECT box values, MSWCF with the wrong sign, cloud
fractions in percent with fill values in the averages, U10 as the eastward
wind component, and O500 on all levels (QuadTune then read 450 hPa).

Notes:
- If the default case was extended with `CONTINUE_RUN`, its STOP_N only
  describes its last segment: set `stop_option`/`stop_n` in `experiment.yaml`.
  Members always start fresh (`CONTINUE_RUN=FALSE`).
- If the output was moved (e.g. to campaign storage), set `history_root`.
- Only spectral-element grids (ne30pg3 etc.) are supported so far.

## `build_regional.py`: make a regional file from one finished run

Used by `qt_ensemble.py`, but can also be run on its own.
Standalone (numpy + netCDF4 only; no NCO, no plotting, no regridding map file).

    python build_regional.py --case mycase_dflt \
        --hist-dir /glade/derecho/scratch/$USER/archive/mycase_dflt/atm/hist \
        --start-year 1979 --nyears 2 \
        --atm-in /glade/derecho/scratch/$USER/mycase_dflt/run/atm_in \
        --params clubb_c8 micro_mg_dcs cldfrc_dp1 \
        --outdir regional_files

or from an existing annual climatology (`--climo-file mycase_ANN_climo.nc`).

- ANN is the mean of the DJF, MAM, JJA and SON means, and DJF pairs December
  of year Y with January/February of year Y+1. A run starting in year S for N
  years therefore needs history files through year S+N, month 02.
- `--params` must list *all* tuned parameters, for every run (default and
  perturbed); each regional file records the values found in that run's `atm_in`.

Validated against regional files made by the CLUBB diagnostics package
(`draw_plots_hoz_2D.py`, MKREG=True) for the alpha08b_299 ensemble: bit-identical
when built from the same ANN climatology, and within 1e-6 relative (float32
rounding) when the climatology is computed from the monthly files.
A 10-year ne30pg3 run takes ~25 s and ~175 MB of memory.
