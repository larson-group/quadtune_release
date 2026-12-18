# CESM/CAM ensemble workflow for QuadTune (in development)

Tools for running a QuadTune perturbed-parameter ensemble with CAM/CESM on
NCAR's Derecho/Casper and turning its output into QuadTune input.

Requirements: Python 3.9+ with numpy, netCDF4 and PyYAML (e.g. `module load conda; conda activate npl`).

## Workflow: `qt_ensemble.py`

You need one existing CESM case with the default parameter values. It must be
built, and run (or running), since its output is the reference point.
The ensemble members are clones of it that reuse its executable.

1. **Create a settings file** for the experiment:

       python qt_ensemble.py init --default-case /glade/derecho/scratch/$USER/mycase_dflt --name mytune

   This writes `mytune/experiment.yaml`. Edit it: list the parameters to tune,
   each with a `[low, high]` pair, and the number of years to average (`nyears`).
   The parameters already set in your `user_nl_cam` are listed there as examples.

2. **Check it** (changes nothing; works on Derecho or Casper):

       python qt_ensemble.py check -c mytune/experiment.yaml

   Checks, among other things, that every parameter exists in the default
   case's `atm_in`, that the default value lies between low and high, that
   the default case is built, that output will be on the native grid as monthly
   files, and that the runs are long enough for the averaging period.

3. **Submit the ensemble** (on Derecho):

       python qt_ensemble.py submit -c mytune/experiment.yaml --dry-run   # preview
       python qt_ensemble.py submit -c mytune/experiment.yaml

   For each parameter, two cases `<name>_<param>m` and `<name>_<param>p` are
   cloned from the default case and given the low or high value in
   `user_nl_cam` (plus any `tied_params`). Then `case.setup` and `preview_namelists`
   run, and the case is submitted only if its `atm_in` differs from the
   default's in exactly the intended settings. A small follow-up job is queued for each case
   (Derecho `develop` queue) that builds its regional file as soon as the run
   and archiving finish. Cases that already exist are skipped, so rerunning
   `submit` after a failure is safe. Logs are in `mytune/logs/`.

4. **Watch progress:**

       python qt_ensemble.py status -c mytune/experiment.yaml

5. **Build any missing regional files** (e.g. the default case's, or after
   runs with RESUBMIT > 0):

       python qt_ensemble.py regional -c mytune/experiment.yaml

   Regional files go to `mytune/regional_files/`, named
   `<box><name>_<member>_Regional.nc` (member = `dflt`, `<param>m`, `<param>p`).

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
