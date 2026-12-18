#!/usr/bin/env python
"""
Build a QuadTune regional file from one finished CAM run.

This is a standalone replacement for the regional-file branch of the CLUBB
diagnostics package (function_cal_mean.py + draw_plots_hoz_2D.py with
MKREG=True). It needs only numpy and netCDF4: no NCO, no plotting, no
regridding map file.

Steps:
  1. Annual climatology from monthly history files. As in function_cal_mean.py,
     ANN is the mean of the DJF, MAM, JJA and SON means, and DJF pairs December
     of year Y with January/February of year Y+1. A run from year S for N years
     therefore needs files from S-01 through (S+N)-02.
     (Alternatively, an existing *_ANN_climo.nc can be given.)
  2. Area-weighted means on the native (unstructured, ncol) grid over
     - every box_size x box_size lat/lon box   -> VAR_<ilat>_<ilon>
     - the whole globe                         -> VAR_GLB
     - a set of named regions                  -> VAR_<REGION>
     plus area fractions numb_* and weights_<ilat>_<ilon>_VAR.
  3. Perturbed parameter values read from the run's atm_in.

Only SE / unstructured grids (lat, lon, area on ncol) are supported for now.

Example:
  python build_regional.py --case mycase_dflt \\
      --hist-dir /glade/derecho/scratch/$USER/archive/mycase_dflt/atm/hist \\
      --atm-in /glade/derecho/scratch/$USER/mycase_dflt/run/atm_in \\
      --start-year 1979 --nyears 2 --params clubb_c8 micro_mg_dcs \\
      --outdir ./regional_files
"""

import argparse
import os
import re
import sys
import time

import numpy as np
import netCDF4

# Metrics written to the regional file, in the same order as draw_plots_hoz_2D.py
METRICS = ['SWCF', 'MSWCF', 'LWCF', 'PRECT', 'O500', 'RESTOM', 'TMQ', 'PSL',
           'CLDTOT', 'U10', 'LHFLX', 'SHFLX', 'FLNTC', 'FSNTC',
           'TGCLDIWP', 'TGCLDLWP']

# Raw history-file fields needed to compute METRICS (OMEGA: one level only)
SURFACE_FIELDS = ['SWCF', 'LWCF', 'PRECC', 'PRECL', 'FSNT', 'FLNT', 'TMQ',
                  'PSL', 'CLDTOT', 'U10', 'LHFLX', 'SHFLX', 'FLNTC', 'FSNTC',
                  'TGCLDIWP', 'TGCLDLWP']
OMEGA_LEVEL = 500.0  # hPa, nearest model level is used

# Named regions from CLUBB_PROF_20241229.py: name: (LatS, LatN, LonW, LonE)
NAMED_REGIONS = {
    'DYCOMS':        (20.0,  35.0, 226.0, 241.0),
    'HAWAII':        (10.0,  30.0, 200.0, 220.0),
    'VOCAL':         (-25.0, -15.0, 275.0, 285.0),
    'VOCAL_near':    (-35.0, -15.0, 282.0, 288.0),
    'Namibia':       (-20.0, -10.0,  -5.0,   5.0),
    'Namibia_near':  (-30.0, -20.0,   5.0,  15.0),
    'NP':            (45.0,  60.0,   1.0, 360.0),
    'SP':            (-60.0, -45.0,   1.0, 360.0),
    'EP':            (0.0,   15.0, 180.0, 260.0),
    'WP':            (-10.0,  10.0, 110.0, 165.0),
    'ITCZ':          (-10.0,  10.0, 110.0, 285.0),
    'LBA':           (-15.0,   5.0, 285.0, 320.0),
    'CAF':           (-10.0,  10.0,  10.0,  40.0),
    'PA':            (-5.0,   10.0, 270.0, 290.0),
}

SEASON_MONTHS = {'DJF': None, 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


# --------------------------------------------------------------------------
# Climatology
# --------------------------------------------------------------------------
def season_files(hist_dir, case, start_year, nyears, comp='cam', stream='h0a'):
    """Return {season: [monthly file paths]} using the function_cal_mean.py convention."""
    def fname(year, month):
        return os.path.join(hist_dir, f"{case}.{comp}.{stream}.{year:04d}-{month:02d}.nc")

    files = {}
    for season, months in SEASON_MONTHS.items():
        lst = []
        for yr in range(nyears):
            y = start_year + yr
            if season == 'DJF':
                lst += [fname(y + 1, 1), fname(y + 1, 2), fname(y, 12)]
            else:
                lst += [fname(y, m) for m in months]
        files[season] = lst
    return files


def _read_fields(path, lev_idx=None):
    """Read the surface fields (and OMEGA at one level) from one file as float64."""
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        out = {}
        for name in SURFACE_FIELDS:
            if name not in f.variables:
                raise KeyError(f"{name} not found in {path}")
            out[name] = np.asarray(f.variables[name][0, :], dtype=np.float64)
        if lev_idx is None:
            lev_idx = int(np.abs(f.variables['lev'][:] - OMEGA_LEVEL).argmin())
        out['OMEGA500'] = np.asarray(f.variables['OMEGA'][0, lev_idx, :], dtype=np.float64)
    return out, lev_idx


def _read_grid(path):
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        for name in ('lat', 'lon', 'area'):
            if name not in f.variables or f.variables[name].dimensions != ('ncol',):
                raise ValueError(f"{path}: expected {name}(ncol). Only SE/unstructured "
                                 "grids are supported for now.")
        return (np.asarray(f.variables['lat'][:], dtype=np.float64),
                np.asarray(f.variables['lon'][:], dtype=np.float64),
                np.asarray(f.variables['area'][:], dtype=np.float64))


def climatology_from_monthly(hist_dir, case, start_year, nyears, comp='cam', stream='h0a',
                             verbose=True):
    """ANN climatology (mean of the four seasonal means) of the needed fields."""
    files = season_files(hist_dir, case, start_year, nyears, comp, stream)
    missing = [p for lst in files.values() for p in lst if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} monthly history files are missing, e.g.\n  "
            + "\n  ".join(missing[:5])
            + f"\n(A run starting in {start_year} for {nyears} years needs files through "
              f"{start_year + nyears:04d}-02, because DJF uses Jan/Feb of the following year.)")

    lat, lon, area = _read_grid(files['MAM'][0])
    lev_idx = None
    seasonal = []
    for season, lst in files.items():
        acc = None
        for path in lst:
            fields, lev_idx = _read_fields(path, lev_idx)
            if acc is None:
                acc = fields
            else:
                for k in acc:
                    acc[k] += fields[k]
        seasonal.append({k: v / len(lst) for k, v in acc.items()})
        if verbose:
            print(f"  {season}: averaged {len(lst)} files", flush=True)
    ann = {k: sum(s[k] for s in seasonal) / len(seasonal) for k in seasonal[0]}
    return ann, lat, lon, area


def climatology_from_file(path):
    """Read the needed fields from an existing ANN climo file (e.g. made by NCO)."""
    lat, lon, area = _read_grid(path)
    fields, _ = _read_fields(path)
    return fields, lat, lon, area


def derive_metrics(fields):
    """Compute the METRICS fields from raw fields. Arithmetic follows draw_plots_hoz_2D.py
    (done in float32 there because the history fields are float32)."""
    f32 = {k: v.astype(np.float32) for k, v in fields.items()}
    m = {}
    for name in METRICS:
        if name == 'PRECT':
            m[name] = (f32['PRECC'] + f32['PRECL']) * 24 * 3600 * 1000  # mm/day
        elif name == 'RESTOM':
            m[name] = f32['FSNT'] - f32['FLNT']
        elif name == 'MSWCF':
            m[name] = f32['SWCF'] * (-1)
        elif name == 'O500':
            m[name] = f32['OMEGA500']
        else:
            m[name] = f32[name]
    return m


# --------------------------------------------------------------------------
# Regional averaging
# --------------------------------------------------------------------------
def box_masks(lat, lon, box_size):
    """{'<ilat>_<ilon>': mask}. ilat counts from the north pole, ilon from lon=0, both from 1."""
    nlat = int(round(180 / box_size))
    nlon = int(round(360 / box_size))
    masks = {}
    for ilat in range(1, nlat + 1):
        south = 90. - ilat * box_size
        north = 90. + box_size - ilat * box_size
        in_lat = (lat >= south) & (lat < north)
        for ilon in range(1, nlon + 1):
            west = 1.0 * ilon * box_size - box_size
            east = 1.0 * ilon * box_size
            masks[f"{ilat}_{ilon}"] = in_lat & (lon >= west) & (lon < east)
    return masks


def named_region_masks(lat, lon, regions=NAMED_REGIONS):
    return {name: (lon >= w) & (lon < e) & (lat >= s) & (lat < n)
            for name, (s, n, w, e) in regions.items()}


def regional_values(metrics, lat, lon, area, box_size):
    """Return an ordered dict {netcdf variable name: value} of all regional quantities."""
    total_area = np.sum(area)
    boxes = box_masks(lat, lon, box_size)
    regions = named_region_masks(lat, lon)
    for label, mask in list(boxes.items()) + list(regions.items()):
        if not mask.any():
            raise ValueError(f"Region {label} contains no grid columns.")

    out = {}
    for iv, name in enumerate(METRICS):
        field = metrics[name].astype(np.float64)
        fa = field * area
        out[f"{name}_GLB"] = np.sum(fa) / total_area
        for reg, mask in regions.items():
            out[f"{name}_{reg}"] = np.sum(fa[mask]) / np.sum(area[mask])
            if iv == 0:
                out[f"numb_{reg}"] = np.sum(area[mask]) / total_area
        for box, mask in boxes.items():
            box_area = np.sum(area[mask])
            out[f"{name}_{box}"] = np.sum(fa[mask]) / box_area
            out[f"weights_{box}_{name}"] = box_area / total_area
            if iv == 0:
                out[f"numb_{box}"] = box_area / total_area
    return out


# --------------------------------------------------------------------------
# Parameters from atm_in
# --------------------------------------------------------------------------
def read_namelist_values(atm_in):
    """Parse 'name = value' lines of a Fortran namelist into {lowercase name: raw string}."""
    values = {}
    pattern = re.compile(r'^\s*(\w+)\s*=\s*(.+?)\s*$')
    with open(atm_in) as f:
        for line in f:
            m = pattern.match(line.split('!')[0])
            if m:
                values[m.group(1).lower()] = m.group(2)
    return values


def to_float(raw):
    return float(re.sub(r'[dD]', 'e', raw.strip().rstrip(',')))


def parameter_values(atm_in, params):
    nml = read_namelist_values(atm_in)
    out = {}
    for p in params:
        if p.lower() not in nml:
            raise KeyError(f"Parameter {p} not found in {atm_in}")
        out[p] = to_float(nml[p.lower()])
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_regional_file(path, values, params, source=''):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with netCDF4.Dataset(tmp, 'w') as f:
        f.createDimension('col', 1)
        for name, val in list(values.items()) + list(params.items()):
            v = f.createVariable(name, 'f4', ('col',))
            v[0] = val
        f.title = 'QuadTune regional file'
        f.source = source
        f.history = f"{time.ctime()}: created by build_regional.py"
    os.replace(tmp, path)  # never leave a half-written regional file behind


def build_regional_file(case, outfile, atm_in, params, box_size=20,
                        hist_dir=None, start_year=None, nyears=None,
                        climo_file=None, comp='cam', stream='h0a', verbose=True):
    t0 = time.time()
    if climo_file:
        if verbose:
            print(f"{case}: reading climatology {climo_file}", flush=True)
        fields, lat, lon, area = climatology_from_file(climo_file)
        source = climo_file
    else:
        if verbose:
            print(f"{case}: computing ANN climatology from {hist_dir} "
                  f"(start {start_year}, {nyears} years)", flush=True)
        fields, lat, lon, area = climatology_from_monthly(
            hist_dir, case, start_year, nyears, comp, stream, verbose)
        source = f"{hist_dir} years {start_year}-{start_year + nyears - 1}"

    values = regional_values(derive_metrics(fields), lat, lon, area, box_size)
    pvals = parameter_values(atm_in, params)
    write_regional_file(outfile, values, pvals, source)
    if verbose:
        print(f"{case}: wrote {outfile} ({len(values) + len(pvals)} variables, "
              f"{time.time() - t0:.0f} s)", flush=True)
    return outfile


def default_outfile(outdir, case, box_size):
    # Same naming as draw_plots_hoz_2D.py: e.g. 20mycase_dflt_Regional.nc
    return os.path.join(outdir, f"{box_size:g}{case}_Regional.nc")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--case', required=True, help='case name (prefix of the history files)')
    p.add_argument('--atm-in', required=True, help="the run's atm_in file")
    p.add_argument('--params', nargs='+', required=True,
                   help='names of all parameters being tuned')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--hist-dir', help='directory with monthly history files')
    src.add_argument('--climo-file', help='existing ANN climatology file')
    p.add_argument('--start-year', type=int, help='first year of the averaging period')
    p.add_argument('--nyears', type=int, help='number of years to average')
    p.add_argument('--comp', default='cam', help='history file component name (default cam)')
    p.add_argument('--stream', default='h0a', help='history stream (default h0a)')
    p.add_argument('--box-size', type=float, default=20.0, help='box size in degrees (default 20)')
    p.add_argument('--outdir', default='.', help='output directory')
    p.add_argument('--outfile', help='output file (overrides --outdir)')
    a = p.parse_args(argv)

    if a.hist_dir and (a.start_year is None or a.nyears is None):
        p.error('--hist-dir requires --start-year and --nyears')
    if (180 / a.box_size) % 1 or (360 / a.box_size) % 1:
        p.error('--box-size must divide 180 evenly')
    box = int(a.box_size) if a.box_size.is_integer() else a.box_size

    outfile = a.outfile or default_outfile(a.outdir, a.case, box)
    try:
        build_regional_file(a.case, outfile, a.atm_in, a.params, box,
                            a.hist_dir, a.start_year, a.nyears, a.climo_file,
                            a.comp, a.stream)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == '__main__':
    main()
