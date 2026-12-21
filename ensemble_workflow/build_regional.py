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
import ast
import glob
import os
import re
import sys
import time

import numpy as np
import netCDF4
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_METRICS_FILE = os.path.join(HERE, 'metrics.yaml')

# Functions allowed in metric expressions
FUNCTIONS = {'sqrt': np.sqrt, 'abs': np.abs, 'maximum': np.maximum,
             'minimum': np.minimum, 'where': np.where}


# --------------------------------------------------------------------------
# Metric definitions (see metrics.yaml)
# --------------------------------------------------------------------------
class Metric:
    """One regional-file metric: an expression of history-file fields."""

    def __init__(self, name, expr, units='', long_name='', obs=None):
        self.name, self.expr = name, str(expr)
        self.units, self.long_name = units or '', long_name or ''
        self.obs = obs  # observation source (dict from metrics.yaml), or None
        self.fields = []  # [(history variable, level in hPa or None, key in expression)]
        try:
            tree = ast.parse(self.expr, mode='eval')
        except SyntaxError as e:
            hint = ("; in metrics.yaml, put an expression containing a comma in quotes, "
                    "e.g. expr: 'at(U, 200)'") if ',' not in self.expr else ''
            raise ValueError(f"metric {name}: can't parse expr {self.expr!r} ({e.msg}){hint}")
        fields = self.fields

        class _Levels(ast.NodeTransformer):
            """Replace at(FIELD, p) by a variable holding FIELD on the level nearest p hPa."""
            def visit_Call(self, node):
                if isinstance(node.func, ast.Name) and node.func.id == 'at':
                    a = node.args
                    if (len(a) != 2 or not isinstance(a[0], ast.Name)
                            or not isinstance(a[1], ast.Constant)
                            or not isinstance(a[1].value, (int, float))):
                        raise ValueError(f"metric {name}: write at(FIELD, pressure_in_hPa)")
                    var, lev = a[0].id, float(a[1].value)
                    key = f"{var}__at{lev:g}"
                    if (var, lev, key) not in fields:
                        fields.append((var, lev, key))
                    return ast.copy_location(ast.Name(id=key, ctx=ast.Load()), node)
                self.generic_visit(node)
                return node

        tree = ast.fix_missing_locations(_Levels().visit(tree))
        level_keys = {k for _, _, k in fields}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
                    raise ValueError(f"metric {name}: only these functions are allowed: "
                                     f"at, {', '.join(FUNCTIONS)}")
            elif isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda)):
                raise ValueError(f"metric {name}: expression {self.expr!r} is too complex")
            elif (isinstance(node, ast.Name) and node.id not in FUNCTIONS
                  and node.id not in level_keys and (node.id, None, node.id) not in fields):
                fields.append((node.id, None, node.id))
        if not fields:
            raise ValueError(f"metric {name}: expression uses no history fields")
        self._code = compile(tree, f'<metric {name}>', 'eval')

    def evaluate(self, fields32):
        ns = dict(FUNCTIONS)
        ns.update({k: fields32[k] for _, _, k in self.fields})
        return np.asarray(eval(self._code, {'__builtins__': {}}, ns))


def load_metrics(path=None, names=None):
    """Metrics from a metrics.yaml file: all of them, or the listed names in that order."""
    path = path or DEFAULT_METRICS_FILE
    with open(path) as f:
        table = yaml.safe_load(f) or {}
    obs_dirs = table.pop('_obs_dirs', None) or {}
    table = {k: v for k, v in table.items() if not str(k).startswith('_')}
    names = list(table) if names is None else list(names)
    unknown = [n for n in names if n not in table]
    if unknown:
        raise ValueError(f"metrics not defined in {path}: {', '.join(unknown)}")
    out = []
    for n in names:
        e = table[n] if isinstance(table[n], dict) else {'expr': table[n]}
        if 'expr' not in e:
            raise ValueError(f"{path}: metric {n} has no expr")
        obs = e.get('obs')
        if obs is not None:
            if not isinstance(obs, dict) or 'file' not in obs or 'expr' not in obs:
                raise ValueError(f"{path}: obs for {n} needs at least 'file' and 'expr'")
            obs = dict(obs)
            obs['file'] = _expand_obs_path(obs['file'], obs_dirs)
        out.append(Metric(n, e['expr'], e.get('units'), e.get('long_name'), obs))
    return out


def _expand_obs_path(path, obs_dirs):
    """Expand $NAME from the _obs_dirs table (or the environment) and ~."""
    path = re.sub(r'\$\{?(\w+)\}?',
                  lambda m: str(obs_dirs.get(m.group(1), os.environ.get(m.group(1), m.group(0)))),
                  str(path))
    return os.path.expanduser(path)


def needed_fields(metrics):
    """Unique (history variable, level, key) triples needed by the metrics."""
    out = []
    for m in metrics:
        for fld in m.fields:
            if fld not in out:
                out.append(fld)
    return out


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


def _read_fields(path, fields, lev_idx, all_times=False):
    """Read the needed fields from one file as float64. lev_idx caches level indices.
    all_times: sum over all time samples of the file (else the first sample only)."""
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        out = {}
        for var, lev, key in fields:
            if var not in f.variables:
                raise KeyError(f"{var} is not in {path}: add it to the history output "
                               f"(fincl1 in user_nl_cam) or drop the metrics that use it")
            v = f.variables[var]
            if lev is None:
                if v.dimensions[-1] != 'ncol' or len(v.dimensions) != 2:
                    raise ValueError(f"{var} has dimensions {v.dimensions}; a metric needs a "
                                     f"(time, ncol) field, or at({var}, p) for one level")
                out[key] = (np.asarray(v[:, :], dtype=np.float64).sum(axis=0) if all_times
                            else np.asarray(v[0, :], dtype=np.float64))
            else:
                if len(v.dimensions) != 3 or v.dimensions[1] != 'lev':
                    raise ValueError(f"at({var}, ...): {var} has no 'lev' dimension")
                if lev not in lev_idx:
                    lev_idx[lev] = int(np.abs(f.variables['lev'][:] - lev).argmin())
                out[key] = (np.asarray(v[:, lev_idx[lev], :], dtype=np.float64).sum(axis=0)
                            if all_times else np.asarray(v[0, lev_idx[lev], :], dtype=np.float64))
    return out


def output_files(hist_dir, case, comp='cam', stream='h0a'):
    """All history files of one stream of a case, in time order."""
    return sorted(glob.glob(os.path.join(hist_dir, f"{case}.{comp}.{stream}.*.nc")))


def mean_of_all_output(files, fields, verbose=True):
    """Mean of the needed fields over every time sample in the files (for runs too short
    for seasonal means, e.g. test runs of a few days)."""
    if not files:
        raise FileNotFoundError("no history files to average")
    lat, lon, area = _read_grid(files[0])
    lev_idx, acc, n = {}, None, 0
    for path in files:
        with netCDF4.Dataset(path) as f:
            n += len(f.dimensions['time'])
        values = _read_fields(path, fields, lev_idx, all_times=True)
        if acc is None:
            acc = values
        else:
            for k in acc:
                acc[k] += values[k]
    if verbose:
        print(f"  averaged {n} output times in {len(files)} files", flush=True)
    return {k: v / n for k, v in acc.items()}, lat, lon, area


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


def climatology_from_monthly(hist_dir, case, start_year, nyears, fields, comp='cam',
                             stream='h0a', verbose=True):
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
    lev_idx = {}
    seasonal = []
    for season, lst in files.items():
        acc = None
        for path in lst:
            values = _read_fields(path, fields, lev_idx)
            if acc is None:
                acc = values
            else:
                for k in acc:
                    acc[k] += values[k]
        seasonal.append({k: v / len(lst) for k, v in acc.items()})
        if verbose:
            print(f"  {season}: averaged {len(lst)} files", flush=True)
    ann = {k: sum(s[k] for s in seasonal) / len(seasonal) for k in seasonal[0]}
    return ann, lat, lon, area


def climatology_from_file(path, fields):
    """Read the needed fields from an existing ANN climo file (e.g. made by NCO)."""
    lat, lon, area = _read_grid(path)
    return _read_fields(path, fields, {}), lat, lon, area


def derive_metrics(fields, metrics):
    """{metric name: field on the grid}. The climatology is rounded to float32 first and the
    expressions are evaluated in float32, as in draw_plots_hoz_2D.py."""
    f32 = {k: v.astype(np.float32) for k, v in fields.items()}
    ncol = len(next(iter(f32.values())))
    out = {}
    for m in metrics:
        val = m.evaluate(f32)
        if val.shape != (ncol,):
            raise ValueError(f"metric {m.name} evaluates to shape {val.shape}, expected ({ncol},)")
        out[m.name] = val
    return out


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
    for iv, (name, values) in enumerate(metrics.items()):
        field = values.astype(np.float64)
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
def write_regional_file(path, values, params, source='', metrics=()):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    attrs = {}  # variable name -> metric, for units and long_name
    for m in metrics:
        for suffix in ['GLB'] + list(NAMED_REGIONS):
            attrs[f"{m.name}_{suffix}"] = m
    tmp = path + '.tmp'
    with netCDF4.Dataset(tmp, 'w') as f:
        f.createDimension('col', 1)
        for name, val in list(values.items()) + list(params.items()):
            v = f.createVariable(name, 'f4', ('col',))
            v[0] = val
            m = attrs.get(name) or attrs.get(re.sub(r'_\d+_\d+$', '_GLB', name))
            if m is not None and not name.startswith(('weights_', 'numb_')):
                if m.units:
                    v.units = m.units
                if m.long_name:
                    v.long_name = m.long_name
        f.title = 'QuadTune regional file'
        f.source = source
        f.history = f"{time.ctime()}: created by build_regional.py"
    os.replace(tmp, path)  # never leave a half-written regional file behind


def build_regional_file(case, outfile, atm_in, params, box_size=20,
                        hist_dir=None, start_year=None, nyears=None,
                        climo_file=None, comp='cam', stream='h0a', verbose=True,
                        metrics=None, files=None):
    """metrics: list of Metric (default: everything in metrics.yaml).
    files: average all time samples of these history files instead of building the
    seasonal climatology (hist_dir, start_year and nyears are then not used)."""
    t0 = time.time()
    metrics = load_metrics() if metrics is None else metrics
    fields_needed = needed_fields(metrics)
    if climo_file:
        if verbose:
            print(f"{case}: reading climatology {climo_file}", flush=True)
        fields, lat, lon, area = climatology_from_file(climo_file, fields_needed)
        source = climo_file
    elif files is not None:
        if verbose:
            print(f"{case}: mean of all output in {len(files)} files", flush=True)
        fields, lat, lon, area = mean_of_all_output(files, fields_needed, verbose)
        source = f"mean of all output times in {len(files)} files, {files[0]} to {files[-1]}"
    else:
        if verbose:
            print(f"{case}: computing ANN climatology from {hist_dir} "
                  f"(start {start_year}, {nyears} years)", flush=True)
        fields, lat, lon, area = climatology_from_monthly(
            hist_dir, case, start_year, nyears, fields_needed, comp, stream, verbose)
        source = f"{hist_dir} years {start_year}-{start_year + nyears - 1}"

    values = regional_values(derive_metrics(fields, metrics), lat, lon, area, box_size)
    pvals = parameter_values(atm_in, params)
    write_regional_file(outfile, values, pvals, source, metrics)
    if verbose:
        print(f"{case}: wrote {outfile} ({len(values) + len(pvals)} variables, "
              f"{time.time() - t0:.0f} s)", flush=True)
    return outfile


def default_outfile(outdir, case, box_size):
    # e.g. mycase_dflt_20x20_Regional.nc
    return os.path.join(outdir, f"{case}_{box_size:g}x{box_size:g}_Regional.nc")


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
    p.add_argument('--metrics-file', help=f'metric definitions (default {DEFAULT_METRICS_FILE})')
    p.add_argument('--metrics', nargs='+', help='metrics to include (default: all in the file)')
    a = p.parse_args(argv)

    if a.hist_dir and (a.start_year is None or a.nyears is None):
        p.error('--hist-dir requires --start-year and --nyears')
    if (180 / a.box_size) % 1 or (360 / a.box_size) % 1:
        p.error('--box-size must divide 180 evenly')
    box = int(a.box_size) if a.box_size.is_integer() else a.box_size

    outfile = a.outfile or default_outfile(a.outdir, a.case, box)
    try:
        metrics = load_metrics(a.metrics_file, a.metrics)
        build_regional_file(a.case, outfile, a.atm_in, a.params, box,
                            a.hist_dir, a.start_year, a.nyears, a.climo_file,
                            a.comp, a.stream, metrics=metrics)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e.args[0] if e.args else e}")


if __name__ == '__main__':
    main()
