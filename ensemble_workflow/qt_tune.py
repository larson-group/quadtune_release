"""
Run QuadTune on an ensemble made by qt_ensemble.py.

write_config() turns the experiment's settings (experiment.yaml, including its
optional `tune:` section) into a QuadTune config file, <experiment>/tune/quadtune_config.py.
That file is an ordinary QuadTune config: it can be edited by hand for settings
the `tune:` section does not cover (and is then not overwritten unless asked).

run() runs QuadTune with it. The plots are a Dash web page; run() shows them
in a Jupyter notebook (show='jupyter'), serves them for a web browser
(show='browser'), or skips them (show='none', for a quick text-only run).

The `tune:` section of experiment.yaml (every key optional):

    tune:
      metrics: [SWCF, LWCF, PRECT]   # metrics to tune toward (need obs); default these three
      extra_metrics: [TMQ]           # also shown in the plots but not tuned
      params: [clubb_c8, ...]        # subset of the ensemble's params (default all)
      map_metric: SWCF               # metric drawn in the map plots (default the first)
      regularization: 0.0            # QuadTune reglrCoef: price of moving params from defaults
      penalty: [0.0, 0.0, 0.0]       # QuadTune penaltyCoef, one per tuned metric (default 0):
                                     # pushes those metrics' global-mean bias toward zero
      obs_offset: [0.0, 0.0, 0.0]    # one per tuned metric, in its units (default 0): tune
                                     # toward observations + offset
      weighted_regions: {'5_14': 2.0}   # extra weight for some boxes
      param_bounds: {clubb_c8: [4.0, 5.0]}  # limit the tuned values of some params
      plots: {threeDotFig: false}    # switch individual QuadTune plots on/off
      port: 8010                     # web port for the plots
      self_test: false               # QuadTune's check that it recovers a known parameter
                                     # shift (often fails with many params; off by default)
"""

import contextlib
import importlib
import math
import os
import pprint
import sys

import netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
TUNING_FILES = os.path.join(os.path.dirname(HERE), 'tuning_files')
CONFIG_MODULE = 'quadtune_config'
MARKER = '# Regenerated from experiment.yaml on every run; delete this line to keep hand edits.'

DEFAULT_METRICS = ['SWCF', 'LWCF', 'PRECT']

# QuadTune's plots (from config_example_cam.py), with the defaults used here
DEFAULT_PLOTS = {
    'paramsErrorBarsFig': True,          # Parameter values with error bars
    'biasesOrderedArrowFig': False,      # Predicted vs. actual global-model bias removal
    'threeDotFig': True,                 # Quadratic fnc for each metric and parameter
    'metricsBarChart': True,             # Visualization of tuning matrix eqn
    'paramsIncrsBarChart': True,         # Mean parameter contributions to removal of biases
    'paramsAbsIncrsBarChart': True,      # Squared parameter contributions to bias removal
    'paramsTotContrbBarChart': False,    # Linear + nonlinear contributions to bias removal
    'biasesVsDiagnosticScatterplot': False,  # Scatterplot of biases vs. other fields
    'dpMin2PtFig': False,                # Min param perturbation needed to remove 2 biases
    'dpMinMatrixScatterFig': False,      # Scatterplot of min param perturbation for 2-bias removal
    'projectionMatrixFigs': False,       # Color-coded projection matrix
    'biasesVsSensMagScatterplot': True,  # Biases vs. parameter sensitivities
    'biasesVsSvdScatterplot': False,     # Left SV1*bias vs. left SV2*bias
    'paramsCorrArrayFig': True,          # Color-coded matrix showing correlations among parameters
    'sensMatrixAndBiasVecFig': False,    # Color-coded matrix equation
    'PcaBiplot': False,                  # Principal components biplot
    'PcSensMap': True,                   # Maps of sensitivities to parameters and left singular vectors
    'vhMatrixFig': True,                 # Color-coded matrix of right singular vectors
    'lossFncVsParamFig': True,           # 2D loss function plots
    'PureSensCurvGallery': True,         # Maps of each parameter's sensitivity and curvature
    'SST4KPanelGallery': False,          # needs SST4K runs; not supported here
}

HIGHLIGHTED_BOXES = ['5_5', '4_8', '5_9', '5_14', '5_17', '5_1', '5_18',
                     '5_2', '6_14', '6_13', '6_15', '7_5']


class TuneError(ValueError):
    pass


def config_path(exp):
    return os.path.join(exp.dir, 'tune', CONFIG_MODULE + '.py')


def tune_settings(exp, overrides=None):
    """The experiment's `tune:` settings, updated with overrides (a dict of the same
    keys, e.g. from a notebook), with defaults filled in, checked."""
    t = dict(exp.c.get('tune') or {})
    t.update(overrides or {})
    known = {'metrics', 'extra_metrics', 'params', 'map_metric', 'regularization', 'penalty',
             'obs_offset',
             'weighted_regions', 'param_bounds', 'plots', 'port', 'self_test'}
    unknown = set(t) - known
    if unknown:
        raise TuneError(f"tune: unknown setting(s) {', '.join(sorted(unknown))}")
    by_name = {m.name: m for m in exp.metrics}
    metrics = list(t.get('metrics') or [m for m in DEFAULT_METRICS if m in by_name])
    extra = list(t.get('extra_metrics') or [])
    if not metrics:
        raise TuneError("tune: no metrics to tune (set tune: metrics: [...])")
    for m in metrics + extra:
        if m not in by_name:
            raise TuneError(f"tune: {m} is not among the experiment's metrics "
                            f"({', '.join(by_name)})")
        if not by_name[m].obs:
            raise TuneError(f"tune: {m} has no observations in the metrics file")
    allm = metrics + extra
    if len(set(allm)) != len(allm):
        raise TuneError("tune: a metric is listed twice")
    # QuadTune matches metrics by name *containing* the metric (e.g. 'SWCF' also
    # picks up 'MSWCF_1_1'), so no metric name may contain another.
    for a in allm:
        for b in allm:
            if a != b and a in b:
                raise TuneError(f"tune: QuadTune can't use {a} and {b} together "
                                f"(it would mix up their values, since '{b}' contains '{a}')")
    params = list(t.get('params') or exp.params)
    for p in params:
        if p not in exp.params:
            raise TuneError(f"tune: param {p} is not in the ensemble ({', '.join(exp.params)})")
    if len(params) < 2:
        raise TuneError("tune: QuadTune needs at least 2 params")
    penalty = _per_metric(t.get('penalty'), metrics, extra, 'penalty')
    offset = _per_metric(t.get('obs_offset'), metrics, extra, 'obs_offset')
    bounds = {k: [float(x) for x in v] for k, v in (t.get('param_bounds') or {}).items()}
    for k, v in bounds.items():
        if k not in params or len(v) != 2 or v[0] >= v[1]:
            raise TuneError(f"tune: param_bounds for {k} must be [low, high] for a tuned param")
    plots = dict(DEFAULT_PLOTS)
    for k, v in (t.get('plots') or {}).items():
        if k not in plots:
            raise TuneError(f"tune: unknown plot {k} (known: {', '.join(plots)})")
        plots[k] = bool(v)
    map_metric = t.get('map_metric') or metrics[0]
    if map_metric not in allm:
        raise TuneError(f"tune: map_metric {map_metric} is not tuned or shown")
    nlat, nlon = 180 / exp.box_size, 360 / exp.box_size
    wr = {str(k): float(v) for k, v in (t.get('weighted_regions') or {}).items()}
    for k in wr:
        i, _, j = k.partition('_')
        if not (i.isdigit() and j.isdigit() and 1 <= int(i) <= nlat and 1 <= int(j) <= nlon):
            raise TuneError(f"tune: weighted_regions: {k} is not a box name like '5_14'")
    return dict(metrics=metrics, extra_metrics=extra, params=params, map_metric=map_metric,
                regularization=float(t.get('regularization', 0.0)),
                penalty=penalty, obs_offset=offset,
                weighted_regions=wr, param_bounds=bounds, plots=plots,
                port=int(t.get('port', 8010)), self_test=bool(t.get('self_test', False)))


def _per_metric(value, metrics, extra, what):
    """One number per tuned metric (a list in the order of metrics, or {metric: number}),
    padded with zeros for the extra metrics, which QuadTune gives (almost) no weight."""
    if value is None:
        vals = [0.0] * len(metrics)
    elif isinstance(value, dict):
        for k in value:
            if k not in metrics:
                raise TuneError(f"tune: {what} given for {k}, which is not a tuned metric "
                                f"(tuned: {', '.join(metrics)})")
        vals = [float(value.get(m, 0.0)) for m in metrics]
    else:
        vals = [float(x) for x in (value if isinstance(value, (list, tuple)) else [value])]
        if len(vals) != len(metrics):
            raise TuneError(f"tune: {what} has {len(vals)} value(s), but {len(metrics)} metrics "
                            f"are tuned ({', '.join(metrics)}): give one value per tuned "
                            f"metric, in the same order")
    return vals + [0.0] * len(extra)


def param_scale(value):
    """Power of ten that brings a parameter value to between 1 and 10 (for plot labels)."""
    if not value:
        return 1.0
    return 10.0 ** (-math.floor(math.log10(abs(value))))


def check_files(exp, s):
    """All input files exist; returns {param: default value}."""
    dflt = exp.regional_file('dflt')
    missing = [f for f in [dflt, exp.obs_file()]
               + [exp.regional_file(p + sfx) for p in s['params'] for sfx in 'mp']
               if not os.path.exists(f)]
    if missing:
        raise TuneError("missing input file(s) (run `qt_ensemble.py regional` first):\n  "
                        + '\n  '.join(missing))
    with netCDF4.Dataset(dflt) as f:
        defaults = {}
        for p in s['params']:
            if p not in f.variables:
                raise TuneError(f"{dflt} has no value for param {p}")
            defaults[p] = float(f[p][0])
        for m in s['metrics'] + s['extra_metrics']:
            if f"{m}_GLB" not in f.variables:
                raise TuneError(f"{dflt} has no metric {m} (rebuild the regional files "
                                f"with `qt_ensemble.py regional --force`)")
    with netCDF4.Dataset(exp.obs_file()) as f:
        for m in s['metrics'] + s['extra_metrics']:
            if f"{m}_GLB" not in f.variables:
                raise TuneError(f"{exp.obs_file()} has no observations of {m} (rebuild it "
                                f"with `qt_ensemble.py regional --member obs --force`)")
    for p, (lo, hi) in s['param_bounds'].items():
        if not lo <= defaults[p] <= hi:
            raise TuneError(f"tune: param_bounds for {p} must include the default value {defaults[p]:g}")
    return defaults


CONFIG_TEMPLATE = '''\
"""
QuadTune config for experiment {name}, written by ensemble_workflow/qt_tune.py
from {experiment}.
Change settings in the `tune:` section of experiment.yaml. To edit this file
by hand instead, delete the line below, so that it is no longer regenerated.
"""
{marker}
from typing import Callable
import sys

import numpy as np

# ---- Settings from experiment.yaml -------------------------------------------
TUNED_METRICS = {metrics!r}
EXTRA_METRICS = {extra!r}          # shown in plots, not tuned
BOX_SIZE = {box}
REGIONAL_PREFIX = {prefix!r}       # + {dflt_suffix!r} etc.
OBS_FILE = {obs!r}
PARAMS_NAMES_SCALES_AND_SUFFIXES = {params}
REGULARIZATION = {reglr!r}
PENALTY = {penalty!r}               # one per metric, tuned then extra
OBS_OFFSET = {offset!r}            # one per metric, tuned then extra
WEIGHTED_REGIONS = {wr!r}
PARAM_BOUNDS = {bounds!r}
PLOTS = {plots}
MAP_METRIC = {map_metric!r}
SELF_TEST = {self_test!r}            # QuadTune's parameter-recovery check (debug_level 1)
HIGHLIGHTED_BOXES = {highlighted!r}
# ------------------------------------------------------------------------------


def config_core():
    from set_up_inputs import setUp_x_ObsMetricValsDict, calcObsGlobalAvgCol

    doBootstrapSampling = False
    doPiecewise = False
    beVerbose = False
    doSensParamBounds = False
    doCustomParamBounds = bool(PARAM_BOUNDS)
    customParamBounds = dict(PARAM_BOUNDS)
    reglrCoef = REGULARIZATION
    doCreatePlots = True
    doMaximizeRatio = False
    debug_level = 1 if SELF_TEST else 0
    recovery_test_dparam = 0.3

    boxSize = BOX_SIZE
    numBoxesInMap = np.rint((360 / boxSize) * (180 / boxSize))
    varPrefixes = TUNED_METRICS + EXTRA_METRICS
    penaltyCoef = np.array(PENALTY)
    # QuadTune tunes the first numMetricsToTune metrics (whole maps of the tuned
    # variables); the rest are shown but get a negligible weight.
    numMetricsToTune = (numBoxesInMap * len(TUNED_METRICS)).astype(int)

    doWeightRegions = bool(WEIGHTED_REGIONS)
    weightedRegionsDict = dict(WEIGHTED_REGIONS)

    doObsOffset = any(x != 0 for x in OBS_OFFSET)
    obsOffset = np.array(OBS_OFFSET, dtype=float)
    obsOffsetCol = (obsOffset[:, np.newaxis] * np.ones((1, numBoxesInMap.astype(int)))).reshape(-1, 1)

    folder_name = REGIONAL_PREFIX
    defaultNcFilename = folder_name + {dflt_suffix!r}
    globTunedNcFilename = defaultNcFilename
    paramsNamesScalesAndSuffixes = [list(x) for x in PARAMS_NAMES_SCALES_AND_SUFFIXES]

    interactParamsNamesAndFilenamesType = np.dtype([('jParamName', object),
                                                    ('kParamName', object),
                                                    ('filename', object)])
    interactParamsNamesAndFilenames = np.array([], dtype=interactParamsNamesAndFilenamesType)
    transformedParamsNames = np.array([''])
    prescribedParamsNamesScalesAndValues = []

    obsMetricValsDict, obsWeightsDict = \\
        setUp_x_ObsMetricValsDict(varPrefixes, suffix='_[0-9]+_', obsPathAndFilename=OBS_FILE)
    obsGlobalAvgCol, obsGlobalStdCol, obsWeightsCol = \\
        calcObsGlobalAvgCol(varPrefixes, obsMetricValsDict, obsWeightsDict)
    metricsNorms = np.copy(obsGlobalAvgCol)
    metricsNamesWeightsAndNormsCustom = []

    return (numMetricsToTune,
            varPrefixes, boxSize,
            doCreatePlots, metricsNorms,
            obsMetricValsDict,
            obsOffsetCol, obsGlobalAvgCol, doObsOffset,
            obsWeightsCol,
            transformedParamsNames,
            defaultNcFilename, globTunedNcFilename,
            interactParamsNamesAndFilenames,
            doMaximizeRatio,
            doPiecewise,
            reglrCoef, penaltyCoef, doBootstrapSampling,
            paramsNamesScalesAndSuffixes, folder_name,
            prescribedParamsNamesScalesAndValues,
            metricsNamesWeightsAndNormsCustom,
            debug_level, recovery_test_dparam,
            doSensParamBounds, doCustomParamBounds, customParamBounds,
            doWeightRegions, weightedRegionsDict, beVerbose)


def config_plots(beVerbose: bool, varPrefixes: list, paramsNames: list):

    def abbreviateParamsNames(paramsNames):
        """Shorter parameter names for the plots."""
        paramsAbbrv = np.char.replace(paramsNames, 'clubb_', '')
        paramsAbbrv = np.char.replace(paramsAbbrv, 'c_invrs_tau_', '')
        paramsAbbrv = np.char.replace(paramsAbbrv, 'wpxp_n2', 'n2')
        paramsAbbrv = np.char.replace(paramsAbbrv, 'altitude', 'alt')
        paramsAbbrv = np.char.replace(paramsAbbrv, 'threshold', 'thres')
        paramsAbbrv = np.char.replace(paramsAbbrv, 'thresh', 'thres')
        return paramsAbbrv

    class _Plots(dict):
        def __missing__(self, key):  # plots added to QuadTune later are off by default
            return False

    createPlotType = _Plots(PLOTS)
    mapVarIdx = varPrefixes.index(MAP_METRIC)
    highlightedMetricsToPlot = np.char.add(MAP_METRIC + '_', np.array(HIGHLIGHTED_BOXES))
    return createPlotType, highlightedMetricsToPlot, mapVarIdx, abbreviateParamsNames


def config_bootstrap(beVerbose: bool) -> int:
    return 100


def config_additional(beVerbose: bool):
    return '', ''
'''


def write_config(exp, rewrite=False, quiet=False, overrides=None):
    """Write <experiment>/tune/quadtune_config.py. Returns its path."""
    path = config_path(exp)
    s = tune_settings(exp, overrides)
    defaults = check_files(exp, s)
    if os.path.exists(path) and not rewrite:
        with open(path) as f:
            if MARKER not in f.read():
                if not quiet:
                    print(f"Using {path} as edited by hand (--rewrite-config replaces it)")
                return path
    params = [(p, param_scale(defaults[p]), exp.regional_suffix(p + 'm'), exp.regional_suffix(p + 'p'))
              for p in s['params']]
    text = CONFIG_TEMPLATE.format(
        name=exp.name, experiment=exp.config_path, metrics=s['metrics'], extra=s['extra_metrics'],
        box=f"{exp.box_size:g}", prefix=os.path.join(exp.regional_dir, exp.name + '_'),
        dflt_suffix=exp.regional_suffix('dflt'),
        obs=exp.obs_file(),
        params='[\n' + ''.join(f"    {x!r},\n" for x in params) + ']',
        reglr=s['regularization'], penalty=s['penalty'], offset=s['obs_offset'], wr=s['weighted_regions'],
        bounds=s['param_bounds'], plots=pprint.pformat(s['plots'], sort_dicts=False),
        map_metric=s['map_metric'], self_test=s['self_test'], marker=MARKER,
        highlighted=[b for b in HIGHLIGHTED_BOXES
                     if int(b.split('_')[0]) <= 180 / exp.box_size
                     and int(b.split('_')[1]) <= 360 / exp.box_size])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        f.write(text)
    os.replace(path + '.tmp', path)
    if not quiet:
        print(f"Wrote {path}")
    return path


@contextlib.contextmanager
def _dash_run_options(**opts):
    """Make QuadTune's Dash app run with our options (port, Jupyter display, or not at all)."""
    import dash
    orig = dash.Dash.run
    captured = {}

    def run(self, *a, **kw):
        captured['app'] = self
        if opts.get('skip'):
            return None
        kw.update({k: v for k, v in opts.items() if k != 'skip'})
        return orig(self, *a, **kw)

    dash.Dash.run = run
    try:
        yield captured
    finally:
        dash.Dash.run = orig


def jupyter_base_url():
    """Address prefix of the Jupyter server this kernel belongs to, as the browser sees
    it, or None outside Jupyter. On it, jupyter-server-proxy serves <prefix>proxy/<port>/."""
    prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX')  # JupyterHub
    if prefix:
        return prefix.rstrip('/') + '/'
    # NCAR's Open OnDemand Jupyter: the server's base_url is /node/<host>/<port>/, which
    # NCAR also gives Dask as its dashboard link
    link = os.environ.get('DASK_DISTRIBUTED__DASHBOARD__LINK', '')
    if link.startswith('/') and '/proxy/' in link:
        return link.split('/proxy/')[0] + '/'
    if 'ondemand' in os.environ.get('PBS_O_HOST', '') and os.environ.get('host') \
            and os.environ.get('port'):
        return f"/node/{os.environ['host']}/{os.environ['port']}/"
    return None


def _setup_jupyter_proxy():
    """Tell Dash where the browser reaches it: through jupyter-server-proxy at
    <server prefix>proxy/<port>/. (Dash finds that prefix itself only with a
    JupyterLab extension that NCAR's Jupyter lacks.)"""
    from dash import _jupyter
    prefix = jupyter_base_url()
    if prefix:
        _jupyter._jupyter_config.update(base_subpath=prefix, server_url='')


_last_port = None


def _port_free(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def _choose_port(preferred):
    """The preferred port, or the next free one (nodes are shared with other users).
    A notebook rerun reuses its previous port (Dash replaces its own old server there)."""
    if _last_port is not None and preferred == _last_port:
        return preferred
    for port in range(preferred, preferred + 100):
        if _port_free(port):
            return port
    raise TuneError(f"no free port between {preferred} and {preferred + 99}")


def plots_url(port=None):
    """Address of the plots page: through the Jupyter proxy in a notebook, else local."""
    port = port or _last_port or 8010
    prefix = jupyter_base_url()
    if prefix:
        return f"{prefix}proxy/{port}/"
    return f"http://127.0.0.1:{port}/"


def run(exp, show='browser', settings=None, rewrite_config=False, port=None, jupyter_height=900):
    """Run QuadTune for the experiment. show: 'browser', 'jupyter' or 'none'.
    settings: overrides of the experiment's `tune:` settings (dict).
    Returns the Dash app."""
    try:
        import dash  # noqa: F401
    except ImportError:
        raise TuneError("QuadTune needs the dash and plotly packages, which this Python "
                        f"({sys.executable}) doesn't have. Use a conda environment with "
                        "QuadTune's requirements (quadtune/requirements.txt).")
    path = write_config(exp, rewrite=rewrite_config, overrides=settings)
    s = tune_settings(exp, settings)
    global _last_port
    port = _choose_port(port or s['port']) if show != 'none' else None
    for d in (TUNING_FILES, os.path.dirname(path)):
        if d not in sys.path:
            sys.path.insert(0, d)
    sys.modules.pop(CONFIG_MODULE, None)  # pick up edits when rerun in a notebook
    import quadtune_driver
    importlib.reload(quadtune_driver)
    if show == 'jupyter':
        _setup_jupyter_proxy()
        opts = dict(jupyter_mode='inline', jupyter_height=jupyter_height,
                    host='127.0.0.1', port=port, debug=False)
    elif show == 'browser':
        # only reachable from this machine (e.g. through an ssh tunnel), not the network
        opts = dict(host='127.0.0.1', port=port, debug=False)
        print(f"\nWhen QuadTune is done, the plots are served at http://127.0.0.1:{port}/ on "
              f"{os.uname().nodename}. From your own computer, open a tunnel first:\n"
              f"  ssh -L {port}:localhost:{port} {os.environ.get('USER', 'you')}@{os.uname().nodename}\n"
              f"then browse to http://localhost:{port}/ (Ctrl-C here stops the server).\n")
    elif show == 'none':
        opts = dict(skip=True)
    else:
        raise TuneError(f"show must be 'browser', 'jupyter' or 'none', not {show!r}")
    if port is not None:
        if port != s['port']:
            print(f"(port {s['port']} is in use; the plots use port {port})")
        _last_port = port
    cwd = os.getcwd()
    os.chdir(os.path.dirname(path))  # QuadTune writes some files to the current folder
    try:
        with _dash_run_options(**opts) as captured:
            quadtune_driver.main(['-c', CONFIG_MODULE])
    finally:
        os.chdir(cwd)
    return captured.get('app')
