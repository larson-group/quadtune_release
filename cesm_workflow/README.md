# CESM/CAM ensemble workflow for QuadTune (in development)

Tools for running a QuadTune perturbed-parameter ensemble with CAM/CESM on
NCAR's Derecho/Casper and turning its output into QuadTune input.

## `build_regional.py`: make a regional file from one finished run

Standalone (numpy + netCDF4 only; no NCO, no plotting, no regridding map file).
Works on SE/unstructured grids (e.g. ne30pg3).

From monthly history files:

    python build_regional.py --case mycase_dflt \
        --hist-dir /glade/derecho/scratch/$USER/archive/mycase_dflt/atm/hist \
        --start-year 1979 --nyears 2 \
        --atm-in /glade/derecho/scratch/$USER/mycase_dflt/run/atm_in \
        --params clubb_c8 micro_mg_dcs cldfrc_dp1 \
        --outdir regional_files

or from an existing annual climatology (`--climo-file mycase_ANN_climo.nc`).

Notes:
- ANN is the mean of the DJF, MAM, JJA and SON means, and DJF pairs December
  of year Y with January/February of year Y+1. A run starting in year S for N
  years therefore needs history files through year S+N, month 02.
- `--params` must list *all* tuned parameters, for every run (default and
  perturbed); each regional file records the values found in that run's `atm_in`.
- Output name follows the existing convention: `<box><case>_Regional.nc`.

Validated against regional files made by the CLUBB diagnostics package
(`draw_plots_hoz_2D.py`, MKREG=True) for the alpha08b_299 ensemble: bit-identical
when built from the same ANN climatology, and within 1e-6 relative (float32
rounding) when the climatology is computed from the monthly files.
A 10-year ne30pg3 run takes ~25 s and ~175 MB of memory.
