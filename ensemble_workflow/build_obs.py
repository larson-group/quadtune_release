#!/usr/bin/env python
"""
Build the observational regional file that QuadTune compares the model against
(e.g. OBS_20x20.nc), from the obs sources given for each metric in metrics.yaml.

The boxes and named regions are exactly those of the model regional files
(build_regional.py), so model and observations are averaged the same way:
  - a grid cell belongs to a box if its center is in [south, north) x [west, east)
  - cells are weighted by cos(latitude) (lat/lon grids)
  - cells with missing data (fill values, NaN) are left out
  - weights_<ilat>_<ilon>_VAR is the fraction of the globe's area covered by
    valid data in that box (QuadTune normalizes these per variable)

An obs source in metrics.yaml looks like:

    PRECT:
      expr: (PRECC + PRECL) * 24 * 3600 * 1000      # model
      units: mm/day
      obs:
        dataset: GPCP v2.3 (1983-2025)
        file: $ADF_OBS/PRECT_GPCP_v2.3_monthly_climo_198301-202512.nc
        expr: PRECT                                   # in the model's units
        time: mean                                    # mean (default) or first

'time: mean' averages all time entries (e.g. 12 monthly climatologies, equally
weighted like the model's annual mean); 'time: first' uses the first entry
(for annual-mean files padded with empty months).

Example:
    python build_obs.py --box-size 20 --outfile OBS_20x20.nc
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_regional as br  # noqa: E402

LEVEL_DIMS = ('lev', 'plev', 'level', 'pressure')


def _level_index(f, var, lev_hPa):
    v = f.variables[var]
    dims = [d for d in v.dimensions if d in LEVEL_DIMS]
    if not dims:
        raise ValueError(f"at({var}, {lev_hPa:g}): {var} has no pressure-level dimension")
    d = dims[0]
    if d not in f.variables:
        raise ValueError(f"{var}: no coordinate variable for dimension {d}")
    p = np.asarray(f.variables[d][:], dtype=float)
    units = getattr(f.variables[d], 'units', '').strip().lower()
    if units == 'pa' or (units == '' and p.max() > 2000.):
        p = p / 100.
    i = int(np.argmin(np.abs(p - lev_hPa)))
    if abs(p[i] - lev_hPa) > 0.1 * lev_hPa:
        raise ValueError(f"at({var}, {lev_hPa:g}): nearest level is {p[i]:g} hPa")
    return dims[0], i


def read_obs_field(metric):
    """Evaluate the metric's obs expression: returns (2-D field with NaN for missing,
    1-D lat, 1-D lon in [0, 360))."""
    spec = metric.obs
    path = spec['file']
    if not os.path.exists(path):
        raise FileNotFoundError(f"{metric.name}: obs file {path} not found")
    mode = spec.get('time', 'mean')
    if mode not in ('mean', 'first'):
        raise ValueError(f"{metric.name}: obs time must be 'mean' or 'first'")
    obs_metric = br.Metric(f"{metric.name} (obs)", spec['expr'])
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(True)
        lat = np.asarray(f.variables['lat'][:], dtype=float)
        lon = np.asarray(f.variables['lon'][:], dtype=float) % 360.
        if lat.ndim != 1 or lon.ndim != 1:
            raise ValueError(f"{path}: only regular lat/lon grids are supported")
        values = {}
        for var, lev, key in obs_metric.fields:
            if var not in f.variables:
                raise KeyError(f"{metric.name}: {var} is not in {path}")
            v = f.variables[var]
            dims = list(v.dimensions)
            index = [slice(None)] * len(dims)
            if lev is not None:
                d, i = _level_index(f, var, lev)
                index[dims.index(d)] = i
            elif any(d in LEVEL_DIMS for d in dims):
                raise ValueError(f"{metric.name}: obs {var} has levels; use at({var}, p)")
            with warnings.catch_warnings():  # 'valid_min not used' notices
                warnings.simplefilter('ignore', UserWarning)
                a = v[tuple(index)]
            a = np.ma.filled(np.ma.asarray(a, dtype=float), np.nan)
            kept = [d for d, ix in zip(dims, index) if isinstance(ix, slice)]
            tdims = [k for k, d in enumerate(kept) if 'time' in d.lower()]
            if tdims:
                a = a[0] if mode == 'first' else np.mean(a, axis=tdims[0])
                kept.pop(tdims[0])
            if len(kept) != 2 or a.shape != (len(lat), len(lon)):
                raise ValueError(f"{metric.name}: obs {var} has dimensions {v.dimensions}; "
                                 f"expected (time,) lat, lon")
            values[key] = a
    field = np.asarray(obs_metric.evaluate(values), dtype=float)
    return field, lat, lon


def obs_regional_values(field, lat, lon, name, box_size, pi=np.pi, inclusive_edges=False):
    """{netcdf name: value} for one metric. pi and inclusive_edges exist only to
    reproduce older obs files (NCO, cos(lat*3.1415/180), edges counted twice)."""
    lat2, lon2 = np.meshgrid(lat, lon, indexing='ij')
    lat2, lon2, x = lat2.ravel(), lon2.ravel(), field.ravel()
    w = np.clip(np.cos(lat2 * pi / 180.), 0, None)
    valid = np.isfinite(x)
    xw = np.where(valid, x, 0.) * w
    wv = np.where(valid, w, 0.)
    total = np.sum(w)
    if inclusive_edges:
        boxes, regions = _inclusive_masks(lat2, lon2, box_size)
    else:
        boxes = br.box_masks(lat2, lon2, box_size)
        regions = br.named_region_masks(lat2, lon2)
    out, empty = {f"{name}_GLB": np.sum(xw) / np.sum(wv)}, []
    for label, mask in list(regions.items()) + list(boxes.items()):
        ws = np.sum(wv[mask])
        if ws == 0:
            empty.append(label)
            out[f"{name}_{label}"] = np.nan
        else:
            out[f"{name}_{label}"] = np.sum(xw[mask]) / ws
        if label in boxes:
            out[f"weights_{label}_{name}"] = ws / total
    return out, empty


def _inclusive_masks(lat, lon, box_size):
    nlat, nlon = int(round(180 / box_size)), int(round(360 / box_size))
    boxes = {}
    for ilat in range(1, nlat + 1):
        s, n = 90. - ilat * box_size, 90. + box_size - ilat * box_size
        for ilon in range(1, nlon + 1):
            w, e = 1.0 * ilon * box_size - box_size, 1.0 * ilon * box_size
            boxes[f"{ilat}_{ilon}"] = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    regions = {k: (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
               for k, (s, n, w, e) in br.NAMED_REGIONS.items()}
    return boxes, regions


def build_obs_file(outfile, metrics, box_size=20, verbose=True, **compat):
    """Write the obs regional file. Returns {metric: [boxes without data]}, plus a list of
    metrics without an obs source (left out of the file)."""
    t0 = time.time()
    values, owner, problems, no_obs = {}, {}, {}, []
    for m in metrics:
        if not m.obs:
            no_obs.append(m.name)
            continue
        field, lat, lon = read_obs_field(m)
        vals, empty = obs_regional_values(field, lat, lon, m.name, box_size, **compat)
        values.update(vals)
        owner.update({k: m for k in vals if not k.startswith('weights_')})
        if empty:
            problems[m.name] = empty
        if verbose:
            print(f"  {m.name:10s} {m.obs.get('dataset', os.path.basename(m.obs['file']))}"
                  + (f"  (no data in {len(empty)} boxes/regions)" if empty else ''), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    tmp = outfile + '.tmp'
    with netCDF4.Dataset(tmp, 'w') as f:
        f.createDimension('col', 1)
        for name, val in values.items():
            v = f.createVariable(name, 'f4', ('col',), fill_value=np.float32(1e20))
            v[0] = val
            m = owner.get(name)
            if m is not None:
                if m.units:
                    v.units = m.units
                src = m.obs
                v.source = f"{src.get('dataset', '')} {src['file']}: {src['expr']}".strip()
        f.title = 'QuadTune observational regional file'
        f.box_size = float(box_size)
        f.history = f"{time.ctime()}: created by build_obs.py"
    os.replace(tmp, outfile)
    if verbose:
        print(f"wrote {outfile} ({len(values)} variables, {time.time() - t0:.0f} s)")
        if no_obs:
            print(f"no obs source in metrics.yaml for: {', '.join(no_obs)} (not in the obs file)")
    return problems, no_obs


def compare_with_model(obs_file, model_file, metrics):
    """Sanity check: compare obs and model box values per metric. Returns warnings."""
    warnings = []
    with netCDF4.Dataset(obs_file) as fo, netCDF4.Dataset(model_file) as fm:
        for m in metrics:
            names = [v for v in fm.variables
                     if v.startswith(m.name + '_') and v[len(m.name) + 1:].replace('_', '').isdigit()]
            names = [v for v in names if v in fo.variables]
            if not names:
                continue
            o = np.array([float(fo[v][0]) for v in names])
            x = np.array([float(fm[v][0]) for v in names])
            ok = np.isfinite(o)
            if ok.sum() < 3:
                continue
            o, x = o[ok], x[ok]
            ratio = np.mean(np.abs(o)) / max(np.mean(np.abs(x)), 1e-30)
            corr = np.corrcoef(o, x)[0, 1] if np.std(o) > 0 and np.std(x) > 0 else np.nan
            if not 0.33 < ratio < 3:
                warnings.append(f"{m.name}: obs are {ratio:.3g} times the model in size "
                                f"(units mismatch?)")
            elif np.isfinite(corr) and corr < 0.3:
                warnings.append(f"{m.name}: obs and model box values are poorly correlated "
                                f"(r = {corr:.2f}; sign or definition mismatch?)")
    return warnings


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--box-size', type=float, default=20.0)
    p.add_argument('--outfile', help='default: OBS_<box>x<box>.nc')
    p.add_argument('--metrics-file', help=f'default {br.DEFAULT_METRICS_FILE}')
    p.add_argument('--metrics', nargs='+', help='default: all in the metrics file')
    p.add_argument('--compare-with', metavar='REGIONAL_FILE',
                   help="a model regional file (e.g. the default run's) to sanity-check against")
    a = p.parse_args(argv)
    box = int(a.box_size) if a.box_size.is_integer() else a.box_size
    try:
        metrics = br.load_metrics(a.metrics_file, a.metrics)
        out = a.outfile or f"OBS_{box:g}x{box:g}.nc"
        problems, _ = build_obs_file(out, metrics, box)
        for name, labels in problems.items():
            print(f"WARNING: {name}: no observations in {', '.join(labels[:8])}"
                  + (' ...' if len(labels) > 8 else ''))
        if a.compare_with:
            for w in compare_with_model(out, a.compare_with, metrics):
                print(f"WARNING: {w}")
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e.args[0] if e.args else e}")


if __name__ == '__main__':
    main()
