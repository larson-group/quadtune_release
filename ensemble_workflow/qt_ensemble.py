#!/usr/bin/env python
"""
qt_ensemble: run a QuadTune perturbed-parameter ensemble with CAM/CESM.

Everything about an experiment lives in one settings file (experiment.yaml);
the folder containing it is the "experiment folder" (logs, regional files).

  qt_ensemble.py init     write a starter experiment.yaml for a default case
  qt_ensemble.py check    sanity-check the settings and the default case (changes nothing)
  qt_ensemble.py submit   create, check and submit one CESM case per perturbed parameter value,
                          plus a small follow-up job per case that builds its regional file
  qt_ensemble.py status   show progress of every ensemble member
  qt_ensemble.py regional build any regional files that are ready but not yet built

Typical use (on Derecho):
  python qt_ensemble.py init /glade/work/$USER/qt_experiments/mytune --default-case /glade/derecho/scratch/$USER/mycase_dflt
  (edit /glade/work/$USER/qt_experiments/mytune/experiment.yaml)
  python qt_ensemble.py check  -c /glade/work/$USER/qt_experiments/mytune
  python qt_ensemble.py submit -c /glade/work/$USER/qt_experiments/mytune --dry-run
  python qt_ensemble.py submit -c /glade/work/$USER/qt_experiments/mytune
  python qt_ensemble.py status -c /glade/work/$USER/qt_experiments/mytune
"""

import argparse
import datetime
import getpass
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

import netCDF4
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_regional  # noqa: E402
import build_obs  # noqa: E402
import qt_tune  # noqa: E402


class SetupError(Exception):
    pass


# ==========================================================================
# Reading a CESM case without xmlquery (xmlquery refuses to run on a
# different machine than the case's, e.g. on Casper for a Derecho case)
# ==========================================================================
class Case:
    def __init__(self, caseroot):
        self.root = os.path.abspath(caseroot)
        if not os.path.exists(os.path.join(self.root, 'env_case.xml')):
            raise SetupError(f"{self.root} is not a CESM case directory (no env_case.xml)")
        self._raw = {}
        for f in sorted(glob.glob(os.path.join(self.root, 'env_*.xml'))):
            for e in ET.parse(f).iter('entry'):
                v = e.get('value')
                if v is None:
                    vv = e.find('./values/value')
                    v = vv.text if vv is not None else None
                if v is not None:
                    self._raw.setdefault(e.get('id'), v)

    def get(self, name, default=None):
        if name not in self._raw:
            return default
        val = self._raw[name]
        for _ in range(10):  # resolve $VAR, ${VAR}, $ENV{VAR}
            new = re.sub(r'\$ENV\{(\w+)\}', lambda m: os.environ.get(m.group(1), ''), val)
            new = re.sub(r'\$\{?(\w+)\}?',
                         lambda m: self._raw.get(m.group(1), os.environ.get(m.group(1), m.group(0))),
                         new)
            if new == val:
                break
            val = new
        return val

    @property
    def name(self):
        return self.get('CASE')

    def job_wallclock(self, job='case.run'):
        """JOB_WALLCLOCK_TIME of one batch job (env_workflow.xml has one per job)."""
        path = os.path.join(self.root, 'env_workflow.xml')
        if os.path.exists(path):
            for g in ET.parse(path).iter('group'):
                if g.get('id') == job:
                    for e in g.iter('entry'):
                        if e.get('id') == 'JOB_WALLCLOCK_TIME' and e.get('value'):
                            return e.get('value')
        return self.get('JOB_WALLCLOCK_TIME')

    def speed(self):
        """(simulated years per wall-clock day, where it came from), from the newest
        CIME timing file or, for a run still in its first segment, the coupler log."""
        timing = sorted(glob.glob(os.path.join(self.root, 'timing', 'cesm_timing.*')),
                        key=os.path.getmtime)
        for path in reversed(timing):
            with open(path, errors='replace') as f:
                m = re.search(r'Model Throughput:\s*([\d.]+)\s*simulated_years/day', f.read())
            if m and float(m.group(1)) > 0:
                return float(m.group(1)), os.path.basename(path)
        rundir = self.get('RUNDIR') or ''
        logs = sorted(glob.glob(os.path.join(rundir, 'med.log.*')) +
                      glob.glob(os.path.join(rundir, 'cpl.log.*')), key=os.path.getmtime)
        for path in reversed(logs):
            if path.endswith('.gz'):
                continue
            last = None
            with open(path, errors='replace') as f:
                for line in f:
                    m = re.search(r'avg dt =\s*([\d.]+)\s*s/day', line)
                    if m:
                        last = float(m.group(1))
            if last:
                return 86400.0 / (last * 365.0), f"{os.path.basename(path)} (run in progress)"
        return None, None

    def startup_seconds(self):
        """Model initialization + finalization time of the latest timing file, or None."""
        timing = sorted(glob.glob(os.path.join(self.root, 'timing', 'cesm_timing.*')),
                        key=os.path.getmtime)
        for path in reversed(timing):
            with open(path, errors='replace') as f:
                text = f.read()
            m1 = re.search(r'Init Time\s*:\s*([\d.]+)', text)
            m2 = re.search(r'Final Time\s*:\s*([\d.]+)', text)
            if m1:
                return float(m1.group(1)) + (float(m2.group(1)) if m2 else 0.0)
        return None

    def hist_dir(self):
        if self.get('DOUT_S', 'FALSE').upper() == 'TRUE':
            return os.path.join(self.get('DOUT_S_ROOT'), 'atm', 'hist')
        return self.get('RUNDIR')

    def atm_in(self, prefer='run'):
        """atm_in actually used by the run, or the one from preview_namelists."""
        run = os.path.join(self.get('RUNDIR'), 'atm_in')
        moved = os.path.join(self.root, 'run', 'atm_in')  # case moved together with its run dir
        docs = os.path.join(self.root, 'CaseDocs', 'atm_in')
        order = [run, moved, docs] if prefer == 'run' else [docs, run, moved]
        for p in order:
            if os.path.exists(p):
                return p
        return None

    def events(self):
        """[(event, job ids)] from CaseStatus, e.g. ('model execution starting', ['8622734.desched1'])."""
        path = os.path.join(self.root, 'CaseStatus')
        out = []
        if os.path.exists(path):
            with open(path, errors='replace') as f:
                for line in f:
                    m = re.match(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d: (.*)$', line.strip())
                    if not m:
                        continue
                    text = m.group(1)
                    ids = re.findall(r'(\d+\.desched\d*|\d+\.casper\S*)', text)
                    ev = re.match(r'^(model execution \w+|[\w.]+ \w+)', text)
                    if ev:
                        out.append((ev.group(1), ids))
        return out

    def model_date(self):
        """Latest model date written to the coupler/mediator log in the run directory."""
        rundir = self.get('RUNDIR') or ''
        logs = [p for p in glob.glob(os.path.join(rundir, 'med.log.*')) +
                glob.glob(os.path.join(rundir, 'cpl.log.*')) if not p.endswith('.gz')]
        if not logs:
            return None
        path = max(logs, key=os.path.getmtime)
        with open(path, 'rb') as f:
            f.seek(max(0, os.path.getsize(path) - 20000))
            tail = f.read().decode(errors='replace')
        dates = re.findall(r'[Mm]odel [Dd]ate[:=\s]+(\d{4,})-?(\d\d)-?(\d\d)', tail)
        return tuple(int(x) for x in dates[-1]) if dates else None

    def last_status(self):
        """Last event recorded in CaseStatus, e.g. 'case.run success'."""
        path = os.path.join(self.root, 'CaseStatus')
        if not os.path.exists(path):
            return ''
        last = ''
        with open(path) as f:
            for line in f:
                m = re.match(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d: (.*)$', line.strip())
                if m:
                    last = m.group(1)
        return re.sub(r'\s+\S+\.desched\d*$', '', last).strip()


# ==========================================================================
# Namelist helpers
# ==========================================================================
def read_nml(path):
    """{lowercase name: normalized value} for every 'name = value' line."""
    out = {}
    for k, v in build_regional.read_namelist_values(path).items():
        try:
            out[k] = build_regional.to_float(v)
        except ValueError:
            out[k] = v.strip()
    return out


def fmt_value(v):
    if isinstance(v, bool):
        raise SetupError("logical parameters are not supported")
    if isinstance(v, int):
        return str(v)
    return repr(float(v))


def set_user_nl(path, name, value):
    """Set 'name = value' in a user_nl file, replacing an existing setting or appending."""
    with open(path) as f:
        lines = f.readlines()
    pat = re.compile(rf'^\s*{re.escape(name)}\s*=', re.IGNORECASE)
    hits = [i for i, l in enumerate(lines) if pat.match(l)]
    if len(hits) > 1:
        raise SetupError(f"{name} is set more than once in {path}")
    new = f"{name} = {value}\n"
    if hits:
        lines[hits[0]] = new
    else:
        if lines and not lines[-1].endswith('\n'):
            lines[-1] += '\n'
        lines += ["! added by qt_ensemble\n", new]
    with open(path, 'w') as f:
        f.writelines(lines)


def user_nl_setting(path, name):
    """Value string of name in user_nl file, or None."""
    if not os.path.exists(path):
        return None
    pat = re.compile(rf'^\s*{re.escape(name)}\s*=\s*(.*?)\s*$', re.IGNORECASE)
    with open(path) as f:
        for line in f:
            m = pat.match(line.split('!')[0])
            if m:
                return m.group(1)
    return None


# ==========================================================================
# Experiment settings
# ==========================================================================
def experiment_file(path):
    """The experiment's settings file: path itself, or <path>/experiment.yaml for a folder."""
    path = os.path.abspath(os.path.expandvars(os.path.expanduser(str(path))))
    if os.path.isdir(path) or not path.endswith(('.yaml', '.yml')):
        return os.path.join(path, 'experiment.yaml')
    return path


def check_name(name):
    """Experiment names become part of CESM case names."""
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*', name or ''):
        raise SetupError(f"experiment name {name!r}: use letters, digits, '_', '-' or '.', "
                         f"starting with a letter (it becomes part of the case names)")
    return name


class Experiment:
    def __init__(self, config_path):
        self.config_path = experiment_file(config_path)
        self.dir = os.path.dirname(self.config_path)
        if not os.path.exists(self.config_path):
            raise SetupError(f"no experiment settings file {self.config_path}")
        with open(self.config_path) as f:
            c = yaml.safe_load(f) or {}
        self.c = c
        # How each run's output is averaged into its regional file: 'seasonal' (the annual
        # mean of seasonal means over nyears years of monthly output) or 'all_output' (the
        # mean of every output time of the run, e.g. for short test runs)
        self.averaging = c.get('averaging') or 'seasonal'
        if self.averaging not in ('seasonal', 'all_output'):
            raise SetupError(f"averaging must be 'seasonal' or 'all_output', got {self.averaging!r}")
        required = ('name', 'default_case', 'params') + \
            (('nyears',) if self.averaging == 'seasonal' else ())
        for key in required:
            if key not in c or c[key] in (None, '', {}):
                raise SetupError(f"{config_path}: '{key}' must be set")
        self.name = str(c['name'])
        self.default = Case(os.path.expandvars(os.path.expanduser(c['default_case'])))
        self.params = {}
        for p, rng in c['params'].items():
            if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
                raise SetupError(f"params: {p} needs [low, high], got {rng!r}")
            self.params[str(p)] = list(rng)
        self.tied = {str(k): [str(x) for x in v] for k, v in (c.get('tied_params') or {}).items()}
        # params whose low and high values are both above (or both below) the default
        self.one_sided = [str(x) for x in (c.get('one_sided_params') or [])]
        self.ensemble_root = os.path.expandvars(os.path.expanduser(
            c.get('ensemble_root') or os.path.dirname(self.default.root)))
        self.nyears = int(c.get('nyears') or 1)
        self.start_year = int(c.get('start_year') or
                              int(self.default.get('RUN_STARTDATE', '1-01-01').split('-')[0]))
        self.box_size = c.get('box_size', 20)
        try:
            ok = float(self.box_size) > 0 and (180 / float(self.box_size)) % 1 == 0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise SetupError(f"box_size must be a number of degrees that divides 180 evenly "
                             f"(e.g. 20 or 30), got {self.box_size!r}")
        self.box_size = float(self.box_size)
        self.regional_dir = os.path.join(self.dir, 'regional_files')
        self.log_dir = os.path.join(self.dir, 'logs')
        self.regional_queue = c.get('regional_queue', 'develop')
        self.project = c.get('project') or self.default.get('PROJECT')
        # Metrics in the regional files: a list of names from the metrics file
        # (default: all), and optionally your own metrics file
        mf = c.get('metrics_file')
        self.metrics_file = os.path.join(self.dir, os.path.expanduser(mf)) if mf else None
        self.metrics = build_regional.load_metrics(self.metrics_file, c.get('metrics'))
        self.history_root = c.get('history_root')
        # Run length of the ensemble members (default: same as the default case)
        self.run_length = {k.upper(): c[k] for k in ('stop_option', 'stop_n', 'resubmit')
                           if c.get(k) is not None}
        self.wallclock = c.get('wallclock')  # e.g. '06:00:00' for each member's case.run job
        if self.wallclock is not None and not re.fullmatch(r'\d+:\d\d(:\d\d)?', str(self.wallclock)):
            raise SetupError(f"wallclock must look like 06:00:00, got {self.wallclock!r}")
        if self.history_root:
            self.history_root = os.path.expandvars(os.path.expanduser(self.history_root))
        # clone_default: also rerun the default settings as a new case (<name>_dflt) with the
        # experiment's run length and user_nl_cam settings, instead of using the default
        # case's own output
        self.clone_default = bool(c.get('clone_default', False))
        # Extra user_nl_cam settings for every new case, e.g. {'nhtfrq': '-24'}
        self.user_nl_cam = {str(k): (', '.join(str(x) for x in v) if isinstance(v, (list, tuple))
                                     else str(v)) for k, v in (c.get('user_nl_cam') or {}).items()}
        self.note = c.get('note')  # shown by check and status

    def hist_dir(self, case):
        """Monthly history files of a case: the archive (or run) directory from the case
        settings, or <history_root>/<case>/atm/hist if output was moved elsewhere."""
        if self.history_root:
            return os.path.join(self.history_root, case.name, 'atm', 'hist')
        return case.hist_dir()

    def members(self):
        """[(member label, caseroot, param or None, value or None)], default first."""
        dflt_root = (os.path.join(self.ensemble_root, f"{self.name}_dflt") if self.clone_default
                     else self.default.root)
        out = [('dflt', dflt_root, None, None)]
        for p, (lo, hi) in self.params.items():
            for suffix, val in (('m', lo), ('p', hi)):
                label = f"{p}{suffix}"
                out.append((label, os.path.join(self.ensemble_root, f"{self.name}_{label}"), p, val))
        return out

    def new_cases(self):
        """The members that are new cases (cloned from the default case)."""
        return self.members() if self.clone_default else self.members()[1:]

    @property
    def box_tag(self):
        """Box size in file names, e.g. 20x20 (degrees latitude x longitude)."""
        return f"{self.box_size:g}x{self.box_size:g}"

    def regional_suffix(self, label):
        return f"{label}_{self.box_tag}_Regional.nc"

    def regional_file(self, label):
        """e.g. regional_files/mytune_clubb_c8m_20x20_Regional.nc"""
        self._rename_old_files()
        return os.path.join(self.regional_dir, f"{self.name}_{self.regional_suffix(label)}")

    def obs_file(self):
        """e.g. regional_files/OBS_20x20.nc"""
        self._rename_old_files()
        return os.path.join(self.regional_dir, f"OBS_{self.box_tag}.nc")

    def _rename_old_files(self):
        """Files named the old way (20mytune_dflt_Regional.nc, 20_OBS.nc) get the new names."""
        if getattr(self, '_renamed', False) or not os.path.isdir(self.regional_dir):
            return
        self._renamed = True
        b, d = f"{self.box_size:g}", self.regional_dir
        old_new = [(f"{b}{self.name}_{label}_Regional.nc", f"{self.name}_{self.regional_suffix(label)}")
                   for label, *_ in self.members()]
        old_new.append((f"{b}_OBS.nc", f"OBS_{self.box_tag}.nc"))
        for old, new in old_new:
            if os.path.exists(os.path.join(d, old)) and not os.path.exists(os.path.join(d, new)):
                try:
                    os.rename(os.path.join(d, old), os.path.join(d, new))
                except OSError:
                    pass

    def changes_for(self, param, value):
        """All namelist settings a member changes: the parameter plus tied parameters."""
        if param is None:
            return {}
        ch = {param: value}
        for t in self.tied.get(param, []):
            ch[t] = value
        return ch


# ==========================================================================
# check
# ==========================================================================
def member_setting(exp, name):
    """Run-length setting the ensemble members will use."""
    return str(exp.run_length.get(name, exp.default.get(name, '')))


def run_months(exp):
    """Number of months each member will run in total, or None if unknown."""
    opt = member_setting(exp, 'STOP_OPTION')
    n = int(member_setting(exp, 'STOP_N') or 0) * (int(member_setting(exp, 'RESUBMIT') or 0) + 1)
    return {'nyears': 12 * n, 'nyear': 12 * n, 'nmonths': n, 'nmonth': n}.get(opt)


def do_check(exp, quiet=False):
    """Return (errors, warnings) lists of strings."""
    errors, warnings = [], []
    d = exp.default
    say = (lambda s: None) if quiet else print

    if exp.note:
        say(f"NOTE: {exp.note}\n")
    say(f"Default case: {d.root}")
    say(f"  CESM source: {d.get('SRCROOT')}")
    say(f"  grid {d.get('ATM_GRID')}, start {d.get('RUN_STARTDATE')}, project {exp.project}")
    say(f"  ensemble members will run {member_setting(exp, 'STOP_N')} "
        f"{member_setting(exp, 'STOP_OPTION')} x {int(member_setting(exp, 'RESUBMIT') or 0) + 1}"
        f"{' (from experiment.yaml)' if exp.run_length else ' (same as the default case)'}")

    if d.get('COMP_ATM') != 'cam':
        errors.append(f"default case atmosphere is {d.get('COMP_ATM')}, not cam")
    if d.get('BUILD_COMPLETE', 'FALSE').upper() != 'TRUE':
        errors.append("default case is not built (run ./case.build there first); "
                      "ensemble members reuse its executable")
    if not d.get('ATM_GRID', '').startswith('ne'):
        errors.append(f"grid {d.get('ATM_GRID')}: only spectral-element (ne*) grids are supported so far")

    user_nl = os.path.join(d.root, 'user_nl_cam')
    interp = user_nl_setting(user_nl, 'interpolate_output')
    if interp and '.true.' in interp.lower():
        errors.append("user_nl_cam sets interpolate_output = .true.; regional files need "
                      "native-grid output")
    nhtfrq = user_nl_setting(user_nl, 'nhtfrq')
    seasonal = exp.averaging == 'seasonal'
    if seasonal and 'nhtfrq' not in exp.user_nl_cam and nhtfrq and nhtfrq.split(',')[0].strip() not in ('0', ''):
        errors.append(f"user_nl_cam sets nhtfrq = {nhtfrq}; the first history file must be monthly (0)")
    mfilt = user_nl_setting(user_nl, 'mfilt')
    if seasonal and 'mfilt' not in exp.user_nl_cam and mfilt and mfilt.split(',')[0].strip() not in ('1', ''):
        errors.append(f"user_nl_cam sets mfilt = {mfilt}; one month per history file (1) is required")

    if exp.user_nl_cam:
        say("  every new case also gets in user_nl_cam: "
            + '; '.join(f"{k} = {v}" for k, v in exp.user_nl_cam.items()))
    if exp.clone_default:
        say(f"  the default settings are rerun as a new case too ({exp.name}_dflt)")

    # Run length vs. averaging period (DJF needs Jan/Feb of the year after the last year)
    y0, m0 = (int(x) for x in d.get('RUN_STARTDATE', '0001-01-01').split('-')[:2])
    if not seasonal:
        say("  regional files: the mean of all output times of each run")
    need = (exp.start_year + exp.nyears - y0) * 12 + 2 - (m0 - 1)
    have = run_months(exp)
    extended = d.get('CONTINUE_RUN', 'FALSE').upper() == 'TRUE' and not exp.run_length
    if not seasonal:
        if have is None and member_setting(exp, 'STOP_OPTION') not in ('ndays', 'nday', 'nhours',
                                                                      'nhour', 'nsteps', 'nstep'):
            warnings.append(f"can't verify run length for STOP_OPTION="
                            f"{member_setting(exp, 'STOP_OPTION')}")
    else:
        say(f"  averaging years {exp.start_year}-{exp.start_year + exp.nyears - 1} "
            f"(needs output through {exp.start_year + exp.nyears:04d}-02: {need} months of run)")
        if exp.start_year < y0:
            errors.append(f"start_year {exp.start_year} is before the run starts ({y0})")
        if have is None:
            warnings.append(f"can't verify run length for STOP_OPTION={member_setting(exp, 'STOP_OPTION')}")
        elif have < need and extended:
            errors.append(f"the default case was extended (CONTINUE_RUN=TRUE), so its STOP_N/"
                          f"STOP_OPTION ({have} months) only describe its last segment. Set stop_option "
                          f"and stop_n in experiment.yaml to the members' full length ({need} months "
                          f"or more)")
        elif have < need:
            errors.append(f"members would run {have} months but {need} are needed. Increase "
                          + ("stop_n in experiment.yaml" if exp.run_length else
                             "STOP_N in the default case (or set stop_n in experiment.yaml)")
                          + ", or reduce nyears")
    if int(member_setting(exp, 'RESUBMIT') or 0) > 0:
        warnings.append("RESUBMIT > 0: regional files can't be built automatically after the "
                        "last segment; run 'qt_ensemble.py regional' when the runs finish")

    # Parameters
    atm_in = d.atm_in(prefer='docs')
    if not atm_in:
        errors.append("no atm_in for the default case (run ./preview_namelists there)")
        nml = {}
    else:
        nml = read_nml(atm_in)
    say(f"\nParameters ({len(exp.params)}; {len(exp.new_cases())} new runs):")
    say(f"  {'name':32s} {'low':>12s} {'default':>12s} {'high':>12s}")
    for p, (lo, hi) in exp.params.items():
        dv = nml.get(p.lower())
        say(f"  {p:32s} {lo!s:>12s} {dv if dv is not None else 'MISSING'!s:>12s} {hi!s:>12s}")
        if nml and dv is None:
            errors.append(f"{p} is not in the default case's atm_in (misspelled, or not a "
                          f"namelist parameter in this CAM version?)")
            continue
        if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
            errors.append(f"{p}: low and high must be numbers")
            continue
        if lo >= hi:
            errors.append(f"{p}: low ({lo}) must be less than high ({hi})")
        elif isinstance(dv, float):
            if dv in (lo, hi):
                errors.append(f"{p}: the default value {dv:g} equals one of the perturbed "
                              f"values; QuadTune needs three different values")
            elif not lo < dv < hi and p not in exp.one_sided:
                side = 'larger' if lo > dv else 'smaller'
                errors.append(f"{p}: both perturbed values ({lo:g}, {hi:g}) are {side} than the "
                              f"default ({dv:g}). QuadTune can work with that; if it's intended, "
                              f"confirm it by adding {p} to one_sided_params")
            elif lo < dv < hi and p in exp.one_sided:
                warnings.append(f"{p} is in one_sided_params, but the default {dv:g} lies "
                                f"between low and high (remove it from one_sided_params)")
        for t in exp.tied.get(p, []):
            if nml and t.lower() not in nml:
                errors.append(f"tied parameter {t} (follows {p}) is not in atm_in")
    for t in exp.tied:
        if t not in exp.params:
            errors.append(f"tied_params: {t} is not one of the tuned params")
    for t in exp.one_sided:
        if t not in exp.params:
            errors.append(f"one_sided_params: {t} is not one of the tuned params")

    # Cost and wall-clock time of the new runs
    est = estimate_cost(exp)
    say("")
    say(cost_summary(est))
    if est['ypd'] and est['wall_hours'] and est['wallclock_hours'] and \
            est['wall_hours'] > 0.95 * est['wallclock_hours']:
        warnings.append(f"each run needs about {est['wall_hours']:.1f} h at the default case's "
                        f"speed, but its wall-clock limit is {est['wallclock']}: set wallclock "
                        f"in experiment.yaml, or use RESUBMIT")

    # Metrics and the history fields they need
    say(f"\nMetrics ({len(exp.metrics)}): {' '.join(m.name for m in exp.metrics)}")
    no_obs = [m.name for m in exp.metrics if not m.obs]
    if no_obs:
        warnings.append(f"no observations defined for {', '.join(no_obs)}: QuadTune can't "
                        f"tune toward them (add an obs entry in the metrics file, or drop them)")
    for m in exp.metrics:
        if m.obs and not os.path.exists(m.obs['file']):
            errors.append(f"{m.name}: obs file {m.obs['file']} not found")
    sample = sample_history_file(exp, d)
    status_text = ''
    if os.path.exists(os.path.join(d.root, 'CaseStatus')):
        with open(os.path.join(d.root, 'CaseStatus'), errors='replace') as f:
            status_text = f.read()
    if sample is None and not exp.clone_default and 'case.submit' not in status_text \
            and 'case.run' not in status_text:
        warnings.append("the default case hasn't been submitted yet. Its own run is the "
                        "reference point of the ensemble: submit it too (./case.submit there)")
    if sample is None:
        warnings.append("the default case has no monthly history output yet, so the metrics' "
                        "fields can't be checked against it")
    else:
        try:
            with netCDF4.Dataset(sample) as f:
                for var, lev, _ in build_regional.needed_fields(exp.metrics):
                    users = [m.name for m in exp.metrics if any(x[0] == var for x in m.fields)]
                    if var not in f.variables:
                        errors.append(f"{var} (needed by {', '.join(users)}) is not in the history "
                                      f"output; add it to fincl1 in user_nl_cam, or drop those metrics")
                    elif lev is not None and 'lev' not in f.variables[var].dimensions:
                        errors.append(f"at({var}, {lev:g}) used by {', '.join(users)}, but {var} "
                                      f"has no vertical levels")
                    elif lev is None and len(f.variables[var].dimensions) != 2:
                        errors.append(f"{var} (needed by {', '.join(users)}) is 3-D; use at({var}, p)")
            say(f"  fields checked against {sample}")
        except OSError as e:
            warnings.append(f"couldn't read {sample}: {e}")

    # Existing members
    existing = [label for label, root, p, _ in exp.new_cases() if os.path.exists(root)]
    for label, root, p, v in exp.new_cases():
        if p is not None and os.path.exists(root):
            try:
                path = Case(root).atm_in(prefer='docs')
            except SetupError:
                continue
            have = read_nml(path).get(p.lower()) if path else None
            if have is not None and have != float(v):
                errors.append(f"{label}: the existing case {root} has {p} = {have:g}, but the "
                              f"settings say {v:g}. Changing a value after its run exists needs "
                              f"a new experiment name (or delete that case)")
    if existing:
        warnings.append(f"{len(existing)} ensemble case directories already exist and will "
                        f"be skipped by submit: {', '.join(existing)}")
    if not quiet:
        report(errors, warnings)
    return errors, warnings


def _hours(hms):
    try:
        parts = [int(x) for x in str(hms).split(':')]
    except ValueError:
        return None
    parts += [0] * (3 - len(parts))
    return parts[0] + parts[1] / 60 + parts[2] / 3600


def estimate_cost(exp, members=None):
    """Approximate core-hours of the ensemble runs, from the default case's speed.
    members: the runs to count (default: those not created yet)."""
    d = exp.default
    if members is None:
        members = [m for m in exp.new_cases() if not os.path.exists(m[1])]
    ypd, source = d.speed()
    startup = d.startup_seconds()
    months = run_months(exp)
    if months is None and member_setting(exp, 'STOP_OPTION') in ('ndays', 'nday'):
        months = int(member_setting(exp, 'STOP_N') or 0) * \
            (int(member_setting(exp, 'RESUBMIT') or 0) + 1) * 12 / 365.0
    pes = int(d.get('TOTALPES') or 0)
    per_node = int(d.get('MAX_TASKS_PER_NODE') or 128)
    charged = -(-pes // per_node) * per_node if pes else 0  # whole nodes are charged
    est = dict(n=len(members), ypd=ypd, source=source, pes=pes, charged_cores=charged,
               years=months / 12 if months else None,
               wallclock=exp.wallclock or d.job_wallclock('case.run'),
               per_year=None, per_member=None, total=None, wall_hours=None,
               startup_hours=(startup or 0) / 3600.0)
    est['wallclock_hours'] = _hours(est['wallclock']) if est['wallclock'] else None
    if ypd and charged:
        est['per_year'] = charged * 24.0 / ypd
        if est['years']:
            segments = int(member_setting(exp, 'RESUBMIT') or 0) + 1
            est['wall_hours'] = est['years'] / segments / ypd * 24.0 + est['startup_hours']
            est['per_member'] = est['per_year'] * est['years'] + \
                charged * est['startup_hours'] * segments
            est['total'] = est['per_member'] * est['n']
    return est


def _fmt_hours(h):
    return f"{h:.1f} h" if h >= 1 else f"{h * 60:.0f} min"


def cost_summary(est):
    if not est['n']:
        return "Cost: no new runs to submit."
    if not est['ypd']:
        return (f"Cost: unknown. The default case has no timing information yet (no finished "
                f"run segment and no coupler log); {est['n']} new runs.")
    lines = [f"Cost estimate (from the default case's speed, {est['ypd']:.2f} simulated years/day, "
             f"{est['source']}):",
             f"  {est['charged_cores']} cores -> {est['per_year']:,.0f} core-hours per simulated year"]
    if est['total'] is not None:
        lines.append(f"  {est['n']} runs x {est['years']:.3g} years -> about "
                     f"{est['total']:,.0f} core-hours in total "
                     f"(~{_fmt_hours(est['wall_hours'])} of wall-clock time per run segment"
                     + (f" incl. {_fmt_hours(est['startup_hours'])} of model startup" if est['startup_hours']
                        else " plus startup") + f", limit {est['wallclock']})")
    else:
        lines.append(f"  {est['n']} runs; run length unknown")
    return '\n'.join(lines)


def confirmation_number(est):
    """What the user types to confirm a submission: the estimated core-hours, rounded."""
    return int(round(est['total'])) if est['total'] is not None else est['n']


def report(errors, warnings):
    print()
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR:   {e}")
    if not errors and not warnings:
        print("All checks passed.")
    elif not errors:
        print("No errors.")


# ==========================================================================
# submit
# ==========================================================================
def run(cmd, cwd=None, log=None):
    """Run a command; append its output to log; raise on failure."""
    p = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        with open(log, 'a') as f:
            f.write(f"\n$ {cmd if isinstance(cmd, str) else ' '.join(map(shlex.quote, cmd))}"
                    f"  (in {cwd or os.getcwd()})\n{p.stdout}")
    if p.returncode != 0:
        tail = '\n'.join(p.stdout.strip().splitlines()[-15:])
        raise SetupError(f"command failed: {cmd}\n{tail}" + (f"\n(full log: {log})" if log else ''))
    return p.stdout


def verify_namelist(exp, member_case, changes):
    """Compare the member's atm_in (from preview_namelists) to the default's:
    exactly the intended settings may differ."""
    dflt = read_nml(exp.default.atm_in(prefer='docs'))
    new = read_nml(os.path.join(member_case.root, 'CaseDocs', 'atm_in'))
    want = {k.lower(): (float(v) if not isinstance(v, int) else float(v)) for k, v in changes.items()}
    problems = []
    for k, v in want.items():
        if new.get(k) != v:
            problems.append(f"{k}: expected {v}, atm_in has {new.get(k)}")
    extra = {k.lower() for k in exp.user_nl_cam}
    for k in extra:
        if k not in new:
            problems.append(f"{k}: set in user_nl_cam, but not in atm_in")
    for k in set(dflt) | set(new):
        if k in want or k in extra or dflt.get(k) == new.get(k):
            continue
        a, b = str(dflt.get(k)), str(new.get(k))
        if exp.default.name in a and a.replace(exp.default.name, member_case.name) == b:
            continue  # setting that just contains the case name
        problems.append(f"{k} also differs: default {a}, member {b}")
    return problems


def regional_job_script(exp, label):
    py = sys.executable
    return f"""#!/bin/bash
#PBS -N qtreg_{label[:20]}
#PBS -A {exp.project}
#PBS -q {exp.regional_queue}
#PBS -l select=1:ncpus=1:mem=8GB
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o {exp.log_dir}/regional_{label}.log
{shlex.quote(py)} {shlex.quote(os.path.join(HERE, 'qt_ensemble.py'))} regional -c {shlex.quote(exp.config_path)} --member {label}
"""


def record_jobs(exp, label, jobs):
    path = os.path.join(exp.dir, 'jobs.json')
    data = json.load(open(path)) if os.path.exists(path) else {}
    data[label] = {'time': datetime.datetime.now().isoformat(timespec='seconds'), **jobs}
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)


def do_submit(exp, dry_run=False, only=None, assume_yes=False, no_regional=False):
    errors, warnings = do_check(exp)
    if errors:
        sys.exit("\nFix the errors above before submitting.")

    host, mach = os.environ.get('NCAR_HOST'), exp.default.get('MACH')
    if not dry_run and host and mach and host != mach:
        sys.exit(f"\nThe default case is a {mach} case but this is {host}: "
                 f"log in to {mach} to submit (or use --dry-run to preview).")

    todo = [m for m in exp.new_cases() if not os.path.exists(m[1])
            and (only is None or m[2] in only or m[0] in only)]
    if not todo:
        print("\nNothing to submit: all ensemble cases already exist.")
        return
    create_clone = os.path.join(exp.default.get('CIMEROOT'), 'scripts', 'create_clone')
    print(f"\n{'Would submit' if dry_run else 'About to submit'} {len(todo)} runs:")
    for label, root, p, v in todo:
        ch = ', '.join(f"{k} = {fmt_value(x)}" for k, x in exp.changes_for(p, v).items())
        print(f"  {os.path.basename(root):45s} {ch or '(default parameter values)'}")
    if exp.user_nl_cam:
        print("  and in every one: " + '; '.join(f"{k} = {x}" for k, x in exp.user_nl_cam.items()))
    if dry_run:
        print(f"\nFor each run: {create_clone} --keepexe --clone {exp.default.root} --case <new case>,"
              f"\n  ./xmlchange CONTINUE_RUN=FALSE{''.join(',' + k + '=' + str(x) for k, x in exp.run_length.items())}"
              f"{' JOB_WALLCLOCK_TIME=' + str(exp.wallclock) if exp.wallclock else ''},"
              f"\n  set the values in user_nl_cam, ./case.setup, ./preview_namelists, check that"
              f"\n  atm_in differs from the default only as intended, ./case.submit, and then"
              f"\n  {'(no regional job: --no-regional)' if no_regional else 'qsub a regional-file job (' + exp.regional_queue + ' queue) that waits for the run to finish'}.")
        print(f"Regional files will go to {exp.regional_dir}")
        return
    est = estimate_cost(exp, todo)
    print("\n" + cost_summary(est))
    if not assume_yes:
        if warnings:
            print("\nThere are warnings above.")
        code = confirmation_number(est)
        what = "the estimated core-hours" if est['total'] is not None else "the number of runs"
        if input(f"\nTo submit, type {what} ({code}): ").strip().replace(',', '') != str(code):
            sys.exit("Stopped (nothing submitted).")

    os.makedirs(exp.log_dir, exist_ok=True)
    os.makedirs(exp.regional_dir, exist_ok=True)
    failed = []
    for label, root, p, v in todo:
        name = os.path.basename(root)
        log = os.path.join(exp.log_dir, f"setup_{label}.log")
        print(f"\n{name}:", flush=True)
        try:
            print("  cloning", flush=True)
            run([create_clone, '--keepexe', '--clone', exp.default.root, '--case', root], log=log)
            xml = ['CONTINUE_RUN=FALSE'] + [f"{k}={x}" for k, x in exp.run_length.items()]
            run(['./xmlchange', ','.join(xml)], cwd=root, log=log)
            if exp.wallclock:
                run(['./xmlchange', f'JOB_WALLCLOCK_TIME={exp.wallclock}', '--subgroup', 'case.run'],
                    cwd=root, log=log)
            changes = exp.changes_for(p, v)
            for k, x in changes.items():
                set_user_nl(os.path.join(root, 'user_nl_cam'), k, fmt_value(x))
            for k, x in exp.user_nl_cam.items():
                set_user_nl(os.path.join(root, 'user_nl_cam'), k, x)
            print("  case.setup + preview_namelists", flush=True)
            run(['./case.setup'], cwd=root, log=log)
            run(['./preview_namelists'], cwd=root, log=log)
            problems = verify_namelist(exp, Case(root), changes)
            if problems:
                raise SetupError("namelist check failed (case left in place, not submitted):\n  "
                                 + "\n  ".join(problems))
            print("  case.submit", flush=True)
            out = run(['./case.submit'], cwd=root, log=log)
            jobs = dict(re.findall(r'Submitted job (\S+) with id (\S+)', out))
            print("  jobs: " + ', '.join(f"{k} {i}" for k, i in jobs.items()))
            wait_for = jobs.get('case.st_archive') or jobs.get('case.run')
            if not no_regional and wait_for:
                script = os.path.join(exp.log_dir, f"regional_{label}.pbs")
                with open(script, 'w') as f:
                    f.write(regional_job_script(exp, label))
                rid = run(['qsub', '-W', f'depend=afterok:{wait_for}', script], log=log).strip()
                jobs['regional'] = rid
                print(f"  regional-file job {rid} (starts after {wait_for})")
            record_jobs(exp, label, jobs)
        except SetupError as e:
            print(f"  FAILED: {e}")
            failed.append(name)
    print(f"\nSubmitted {len(todo) - len(failed)} of {len(todo)} runs.")
    if failed:
        print("Failed: " + ', '.join(failed) + "\nFix the problem, delete the failed case "
              "directories, and run submit again (existing cases are skipped).")
    print(f"Check progress with: qt_ensemble.py status -c {exp.dir}")


# ==========================================================================
# status / regional
# ==========================================================================
def sample_history_file(exp, case):
    """One monthly CAM history file of the case (archive or run directory), or None."""
    for d in (exp.hist_dir(case), case.get('RUNDIR') or ''):
        for stream in ('h0a', 'h0'):
            found = sorted(glob.glob(os.path.join(d, f"{case.name}.cam.{stream}.*-*.nc")))
            found = [p for p in found if re.search(r'\.\d{4}-\d\d\.nc$', p)]
            if found:
                return found[0]
    return None


def output_stream(exp, case):
    """History stream of the regional files' output: h0a (CAM7) or h0 (older CAM)."""
    for d in (exp.hist_dir(case), case.get('RUNDIR') or ''):
        if glob.glob(os.path.join(d, f"{case.name}.cam.h0a.*.nc")):
            return 'h0a'
        if glob.glob(os.path.join(d, f"{case.name}.cam.h0.*.nc")):
            return 'h0'
    return 'h0a'


def run_finished(case):
    """(model run finished, and archived if archiving is on) from the case's CaseStatus."""
    names = [e for e, _ in case.events()]

    def last(*evs):
        idx = [i for i, e in enumerate(names) if e in evs]
        return idx[-1] if idx else -1
    i_ok = last('model execution success', 'case.run success')
    i_start = last('case.submit success', 'case.run starting', 'model execution starting')
    finished = i_ok >= 0 and i_ok > i_start
    archived = case.get('DOUT_S', 'FALSE').upper() != 'TRUE' or last('st_archive success') > i_ok
    return finished, finished and archived


def history_progress(exp, case):
    """Monthly files of the averaging period: (number archived, number still in the run
    directory, number needed, stream). For averaging 'all_output': all files of the
    output stream, and None needed."""
    hist, rundir = exp.hist_dir(case), case.get('RUNDIR') or ''
    if exp.averaging == 'all_output':
        stream = output_stream(exp, case)
        arch = build_regional.output_files(hist, case.name, 'cam', stream)
        names = {os.path.basename(f) for f in arch}
        run = [f for f in build_regional.output_files(rundir, case.name, 'cam', stream)
               if os.path.basename(f) not in names] if rundir and rundir != hist else []
        return len(arch), len(run), None, stream
    stream = 'h0a'
    sample = sample_history_file(exp, case)
    if sample and '.cam.h0.' in sample:
        stream = 'h0'
    files = build_regional.season_files('', case.name, exp.start_year, exp.nyears, 'cam', stream)
    names = [p for lst in files.values() for p in lst]
    archived = sum(os.path.exists(os.path.join(hist, n)) for n in names)
    in_run = sum(os.path.exists(os.path.join(rundir, n)) and not os.path.exists(os.path.join(hist, n))
                 for n in names) if rundir and rundir != hist else 0
    return archived, in_run, len(names), stream


def job_states(ids):
    """{job id: (state letter, exit status or None)} from PBS, for jobs it still knows."""
    ids = [i for i in ids if i]
    if not ids:
        return {}
    try:
        out = subprocess.run(['qstat', '-x', '-f'] + ids, capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    states = {}
    for block in out.split('Job Id: ')[1:]:
        jid = block.split()[0]
        st = re.search(r'job_state = (\w)', block)
        ex = re.search(r'Exit_status = (-?\d+)', block)
        states[jid.split('.')[0]] = (st.group(1) if st else None, int(ex.group(1)) if ex else None)
    return states


def _state(states, jid):
    return states.get((jid or '').split('.')[0], (None, None))


def run_state(exp, label, case, jobs, states, complete):
    """Plain-words status of one run."""
    events = case.events()
    names = [e for e, _ in events]

    def last(*evs):
        idx = [i for i, e in enumerate(names) if e in evs]
        return idx[-1] if idx else -1

    if label == 'dflt' and complete and not exp.clone_default:
        return 'output complete'
    i_sub, i_run = last('case.submit success'), last('case.run starting', 'model execution starting')
    i_ok, i_err = last('model execution success', 'case.run success'), \
        last('model execution error', 'case.run error')
    i_arc, i_arc_ok, i_arc_err = last('st_archive starting'), last('st_archive success'), \
        last('st_archive error')
    run_id = jobs.get('case.run') or (events[i_run][1][0] if i_run >= 0 and events[i_run][1] else None)
    arc_id = jobs.get('case.st_archive')
    run_st, run_exit = _state(states, run_id)
    if max(i_err, i_arc_err) > max(i_ok, i_arc_ok, i_run, i_sub):
        return 'FAILED (model run)' if i_err > i_arc_err else 'FAILED (archiving)'
    if i_arc_ok >= 0 and i_arc_ok > max(i_run, i_sub):
        return 'done'
    if i_arc >= 0 and i_arc > max(i_run, i_ok, i_sub):
        return 'archiving'
    if i_ok >= 0 and i_ok > i_run:
        arc_st, _ = _state(states, arc_id)
        return 'run done, archiving' if arc_st in ('Q', 'R', 'H') else 'run done'
    if i_run >= 0 and i_run > i_sub:
        if run_st == 'F' or (run_st is None and run_id and states and run_exit is not None):
            return f"FAILED (run ended{', exit ' + str(run_exit) if run_exit else ''})"
        date = case.model_date()
        if date:
            y0, m0 = (int(x) for x in case.get('RUN_STARTDATE', '0001-01-01').split('-')[:2])
            month = (date[0] - y0) * 12 + date[1] - m0 + 1
            total = run_months(exp) if label != 'dflt' else None
            return f"running (month {month}{' of ' + str(total) if total else ''})"
        return 'running'
    if i_sub >= 0:
        return {'Q': 'waiting in queue', 'H': 'held in queue', 'R': 'starting'}.get(run_st, 'submitted')
    return 'set up, not submitted'


def _qstat_blocks(ids):
    """{job id: {field: value}} from `qstat -f`, continuation lines joined."""
    if not ids:
        return {}
    try:
        out = subprocess.run(['qstat', '-f'] + ids, capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = out.replace('\n\t', '')
    jobs = {}
    for block in out.split('Job Id: ')[1:]:
        lines = block.split('\n')
        fields = {}
        for line in lines[1:]:
            if ' = ' in line:
                k, v = line.strip().split(' = ', 1)
                fields[k] = v
        jobs[lines[0].strip()] = fields
    return jobs


def _my_queued_jobs():
    """Ids of the user's unfinished jobs, on this machine's PBS server and Derecho's."""
    servers = [[]] if os.environ.get('NCAR_HOST') == 'derecho' else [[], ['@desched1']]
    ids = []
    for srv in servers:
        where = srv[0][1:] if srv else 'this machine'
        try:
            p = subprocess.run(['qstat', '-w', '-u', getpass.getuser()] + srv,
                               capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise SetupError(f"could not list your jobs on {where} ({e}); try again")
        if p.returncode != 0 and p.stderr.strip():
            raise SetupError(f"could not list your jobs on {where}: {p.stderr.strip()}")
        ids += [ln.split()[0] for ln in p.stdout.splitlines() if re.match(r'\d+\.\S+\s', ln)]
    return list(dict.fromkeys(ids))


def ensemble_jobs(exp):
    """The experiment's unfinished jobs: [(id, name, state, what)]. A job belongs to the
    experiment if it runs in one of its member cases (run, archive, resubmits), writes its
    log into the experiment folder (regional-file and submit jobs), or is recorded in
    jobs.json / submit_job.json. The default case's own jobs are never included."""
    def forms(path):  # the path as written and with links resolved
        return {os.path.abspath(path), os.path.realpath(path)}
    roots = {f: label for label, r, p, v in exp.new_cases() for f in forms(r)}
    dflt_roots = forms(exp.default.root)
    exp_dirs = [d + '/' for d in forms(exp.dir)]
    recorded = {}
    path = os.path.join(exp.dir, 'jobs.json')
    if os.path.exists(path):
        for label, rec in json.load(open(path)).items():
            for k, i in rec.items():
                if k not in ('time', 'cancelled'):
                    recorded[i.split('.')[0]] = label
    sub = os.path.join(exp.dir, 'submit_job.json')
    if os.path.exists(sub):
        recorded[json.load(open(sub))['job'].split('.')[0]] = 'submit job'
    found = []
    # recorded jobs are looked up directly too: PBS's job list can lag a minute behind
    ids = _my_queued_jobs()
    listed = {i.split('.')[0] for i in ids}
    ids += [f"{r}.desched1" for r in recorded if r not in listed]
    for jid, f in _qstat_blocks(ids).items():
        if f.get('job_state') in ('F', 'E', 'X', None):
            continue
        wd = re.search(r'PBS_O_WORKDIR=([^,]+)', f.get('Variable_List', ''))
        wd = os.path.abspath(wd.group(1)) if wd else ''
        if wd in dflt_roots or os.path.realpath(wd or '.') in dflt_roots:
            continue
        paths = ' '.join(f.get(k, '') for k in ('Output_Path', 'Error_Path', 'Submit_arguments'))
        what = roots.get(wd) or roots.get(os.path.realpath(wd or '.')) or recorded.get(jid.split('.')[0])
        if not what and any(d in paths for d in exp_dirs):
            what = 'experiment folder'
        if what:
            found.append((jid, f.get('Job_Name', '?'), f['job_state'], what))
    # the submit job first: it would otherwise go on creating and submitting runs
    found.sort(key=lambda j: (j[1].split('_')[0] != 'qtsubmit', j[0]))
    return found


def list_jobs(jobs):
    names = {'Q': 'queued', 'H': 'held (waiting for another job)', 'R': 'running',
             'W': 'waiting', 'B': 'running (array)', 'S': 'suspended'}
    for jid, name, st, what in jobs:
        print(f"  {jid:22s} {name:34s} {names.get(st, st):32s} {what}")


def do_cancel(exp, confirm=None, assume_yes=False):
    """Cancel (qdel) all of the experiment's unfinished jobs. Returns the number cancelled.
    Without assume_yes: on the command line it asks; otherwise confirm must equal the
    number of jobs."""
    jobs = ensemble_jobs(exp)
    if not jobs:
        print(f"PBS lists no queued or running jobs of experiment {exp.name} (its default "
              "case's own jobs are never cancelled here).")
        return 0
    print(f"Jobs of experiment {exp.name}:")
    list_jobs(jobs)
    n = len(jobs)
    if not assume_yes:
        if confirm is None and sys.stdin.isatty() and not _in_notebook():
            confirm = input(f"\nTo cancel these {n} jobs, type {n}: ").strip()
        if str(confirm).strip() != str(n):
            how = (f"set CANCEL = {n}" if _in_notebook() else
                   f"type {n} when asked, or add -y")
            print(f"\nNothing cancelled. To cancel these {n} jobs, {how}.")
            return 0
    ids = [j[0] for j in jobs]
    p = subprocess.run(['qdel'] + ids, capture_output=True, text=True)
    # qdel names each job it could not delete; "has finished" means it is gone anyway.
    # (PBS's job lists can take a minute to show the change, so they are not re-read here.)
    msgs = [ln for ln in (p.stderr + p.stdout).splitlines() if ln.strip()]
    failed = {}
    for ln in msgs:
        for jid in ids:
            if jid.split('.')[0] in ln and 'finished' not in ln.lower():
                failed[jid] = ln.strip()
    if p.returncode != 0 and not failed and not all('finished' in m.lower() for m in msgs):
        failed = {jid: (msgs[0] if msgs else f"qdel exit {p.returncode}") for jid in ids}
    left = [j for j in jobs if j[0] in failed]
    stamp = datetime.datetime.now().isoformat(timespec='seconds')
    path = os.path.join(exp.dir, 'jobs.json')
    if os.path.exists(path):
        data = json.load(open(path))
        cancelled_labels = {j[3] for j in jobs}
        for label in data:
            if label in cancelled_labels:
                data[label]['cancelled'] = stamp
        with open(path, 'w') as f:
            json.dump(data, f, indent=1)
    print(f"\nCancelled {n - len(left)} of {n} jobs (PBS's job lists may take a minute to "
          "show it).")
    if left:
        print("Could not cancel:")
        for j in left:
            print(f"  {j[0]} {j[1]}: {failed[j[0]]}")
    print("The case folders and any output are left in place. To start the ensemble over "
          "(e.g. after fixing the default case): delete the member case folders"
          + (f" ({exp.ensemble_root}/{exp.name}_*)" if exp.params else "")
          + " and their archive folders, then submit again.")
    return n - len(left)


def _in_notebook():
    return 'ipykernel' in sys.modules


def do_status(exp):
    if exp.note:
        print(f"NOTE: {exp.note}\n")
    print(f"Experiment {exp.name}: {len(exp.params)} parameters, "
          + (f"years {exp.start_year}-{exp.start_year + exp.nyears - 1}\n"
             if exp.averaging == 'seasonal' else "mean of all output of each run\n"))
    print(f"  {'run':34s} {'status':28s} {'history files':>13s}  regional file")
    print(f"  {'':34s} {'':28s} {'(monthly)' if exp.averaging == 'seasonal' else '':>13s}")
    counts = {'done': 0}
    path = os.path.join(exp.dir, 'jobs.json')
    jobs = json.load(open(path)) if os.path.exists(path) else {}
    ids = [i for rec in jobs.values() for k, i in rec.items() if k in ('case.run', 'case.st_archive')]
    try:
        ids += [ev[1][0] for ev in exp.default.events() if ev[1]][-2:]
    except SetupError:
        pass
    states = job_states(ids)
    for label, root, p, v in exp.members():
        shown = label if label != 'dflt' else \
            'dflt (rerun as a new case)' if exp.clone_default else 'dflt (your default case)'
        if not os.path.exists(root):
            print(f"  {shown:34s} {'not created':28s}")
            continue
        try:
            case = Case(root)
        except SetupError:
            print(f"  {shown:34s} {'(not a valid case)':28s}")
            continue
        archived, in_run, need, _ = history_progress(exp, case)
        files = (f"{archived + in_run}/{need}" if need else f"{archived + in_run}") + \
            (" (run dir)" if in_run else "")
        reg = os.path.exists(exp.regional_file(label))
        counts['done'] += reg
        complete = archived + in_run == need if need else run_finished(case)[0]
        state = run_state(exp, label, case, jobs.get(label, {}), states, complete)
        if jobs.get(label, {}).get('cancelled') and state not in ('done', 'output complete'):
            state = 'cancelled'
        print(f"  {shown:34s} {state[:28]:28s} {files:>13s}  {'yes' if reg else '-'}")
    total = len(exp.members())
    print(f"\n{counts['done']} of {total} regional files built ({exp.regional_dir}).")
    if not exp.clone_default and not os.path.exists(exp.regional_file('dflt')):
        print("The default case's regional file is built from its existing output by "
              "`regional` (notebook: B2).")
    if counts['done'] == total:
        print("All regional files are ready for QuadTune.")


def do_regional(exp, member=None, force=False):
    os.makedirs(exp.regional_dir, exist_ok=True)
    params = list(exp.params)
    built = waiting = 0
    for label, root, p, v in exp.members():
        if member and label != member:
            continue
        out = exp.regional_file(label)
        if os.path.exists(out) and not force:
            print(f"{label}: regional file already exists")
            continue
        if not os.path.exists(root):
            print(f"{label}: case not created yet")
            waiting += 1
            continue
        case = Case(root)
        archived, in_run, need, stream = history_progress(exp, case)
        files = None
        if need is None:  # averaging 'all_output': wait until the run has finished
            finished, archived_ok = run_finished(case)
            if not finished or not (archived or in_run):
                print(f"{label}: waiting for the run to finish")
                waiting += 1
                continue
            hist_dir = exp.hist_dir(case) if archived_ok and archived else case.get('RUNDIR')
            files = build_regional.output_files(hist_dir, case.name, 'cam', stream)
        elif archived == need:
            hist_dir = exp.hist_dir(case)
        elif in_run == need:
            hist_dir = case.get('RUNDIR')  # run finished but not archived (yet)
        else:
            print(f"{label}: waiting for output ({archived + in_run}/{need} monthly files)")
            waiting += 1
            continue
        atm_in = case.atm_in(prefer='run')
        if p is not None:
            dv = read_nml(atm_in).get(p.lower())
            if dv != float(v):
                sys.exit(f"{label}: {atm_in} has {p} = {dv}, expected {v}. Stopping.")
        build_regional.build_regional_file(
            case.name, out, atm_in, params, exp.box_size, hist_dir=hist_dir,
            start_year=exp.start_year, nyears=exp.nyears, stream=stream, metrics=exp.metrics,
            files=files)
        built += 1
    print(f"\nBuilt {built} regional file(s); {waiting} member(s) not ready yet.")
    if member in (None, 'obs'):
        build_obs_file(exp, force)


def build_obs_file(exp, force=False):
    """The observations file QuadTune compares against, from the metrics' obs entries."""
    out = exp.obs_file()
    if os.path.exists(out) and not force:
        return
    print(f"\nObservations file {out}:")
    build_obs.build_obs_file(out, exp.metrics, exp.box_size)
    dflt = exp.regional_file('dflt')
    if os.path.exists(dflt):
        warns = build_obs.compare_with_model(out, dflt, exp.metrics)
        for w in warns:
            print(f"WARNING: {w}")
        if not warns:
            print("Observations and the default run agree in size and pattern for every metric.")


# ==========================================================================
# init
# ==========================================================================
TEMPLATE = """\
# QuadTune ensemble settings. Run "qt_ensemble.py check -c {path}" after editing.

# Short name for this tuning experiment. Ensemble cases are named
# <name>_<parameter>m (low value) and <name>_<parameter>p (high value).
name: {name}

# An existing CESM case with the default parameter values. It must be built,
# and must be run (or be running) itself: its output is the reference point.
# Ensemble members are clones of it that reuse its executable.
default_case: {default_case}

# Where the ensemble case directories go (default: next to the default case)
# ensemble_root: /glade/derecho/scratch/$USER

# Parameters to tune, with the [low, high] values for the two runs of each.
# The default value normally lies between them (see one_sided_params).
params:
{params}
# Normally the default value lies between low and high. If both perturbed
# values are on the same side of the default (both larger or both smaller),
# confirm that it's intended by listing the parameter here:
# one_sided_params: [clubb_c8]

# Parameters that must always equal a tuned parameter, e.g.
# tied_params:
#   clubb_c6rt: [clubb_c6rtb, clubb_c6thl, clubb_c6thlb]

# Averaging period for the regional files. DJF uses Jan/Feb of the following
# year, so the runs must continue to February of year start_year + nyears.
# start_year: {start_year}      # default: the year the run starts
nyears: {nyears}

# Run length of each ensemble member. By default members copy the default
# case's settings, which is wrong if the default case was extended with
# CONTINUE_RUN (its STOP_N then describes only its last segment).
# stop_option: nmonths
# stop_n: 14
# resubmit: 0

# Wall-clock limit of each member's run job (default: same as the default case)
# wallclock: '06:00:00'

# Metrics written to the regional files (default: all in ensemble_workflow/metrics.yaml).
# To add your own, copy metrics.yaml next to this file, edit it, and set metrics_file.
# metrics: [SWCF, LWCF, PRECT, TMQ, RESTOM]
# metrics_file: my_metrics.yaml

# Size of the lat x lon boxes the regional files average over, in degrees (e.g. 20 or 30;
# it must divide 180 evenly). It is part of the file names, e.g. OBS_20x20.nc
box_size: 20

# If the output was moved after the runs (e.g. to campaign storage), where to find it:
# history files are then read from <history_root>/<case name>/atm/hist
# history_root: /glade/campaign/...

# Queue and project for the small regional-file jobs (project defaults to the case's)
# regional_queue: develop
# project: P12345678

# Less common settings (test mode, qt_testmode.py, uses all of them):
# Extra user_nl_cam settings for every new case
# user_nl_cam: {nhtfrq: '0, -24'}
# Rerun the default settings as a new case (<name>_dflt) with the members' run length and
# user_nl_cam settings, instead of using the default case's own output
# clone_default: true
# How a run's output becomes its regional file: seasonal (default; annual mean of seasonal
# means over nyears) or all_output (mean of all output times, e.g. for short runs)
# averaging: all_output
# A note shown by check and status
# note: 'trying a new metric'
"""


def do_init(default_case, folder, name=None):
    d = Case(default_case)
    folder = os.path.abspath(os.path.expandvars(os.path.expanduser(folder)))
    name = check_name(name or os.path.basename(folder.rstrip('/')))
    path = os.path.join(folder, 'experiment.yaml')
    if os.path.exists(path):
        sys.exit(f"{path} already exists")
    # Offer the parameters already set in user_nl_cam as commented examples
    examples = []
    nl = os.path.join(d.root, 'user_nl_cam')
    if os.path.exists(nl):
        for k, v in build_regional.read_namelist_values(nl).items():
            if not re.fullmatch(r'\s*[-+]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eEdD][-+]?\d+)\s*', v):
                continue  # only real-valued settings are tunable here
            x = build_regional.to_float(v)
            examples.append(f"  # {k}: [{x:g}, {x:g}]     # default {x:g}; set low/high")
    params = '\n'.join(examples) if examples else "  # clubb_c8: [3.6, 4.8]"
    y0 = int(d.get('RUN_STARTDATE', '0001-01-01').split('-')[0])
    os.makedirs(folder, exist_ok=True)
    with open(path, 'w') as f:
        f.write(TEMPLATE.format(path=path, name=name, default_case=d.root, params=params,
                                start_year=y0, nyears=1))
    print(f"Wrote {path}\nEdit it (choose parameters and their low/high values), then run:\n"
          f"  python {os.path.join(HERE, 'qt_ensemble.py')} check -c {folder}")


# ==========================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('init', help='make an experiment folder with a starter experiment.yaml')
    i.add_argument('folder', help="the experiment's folder; its name is the experiment name")
    i.add_argument('--default-case', required=True)
    i.add_argument('--name', help='experiment name, if not the folder name')
    for name, hlp in (('check', 'check settings'), ('submit', 'create and submit the ensemble'),
                      ('status', 'show progress'), ('regional', 'build ready regional files'),
                      ('tune', 'run QuadTune on the regional files'),
                      ('cancel', "cancel all of the experiment's queued and running jobs")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument('-c', '--config', required=True,
                       help="the experiment's folder (or its experiment.yaml)")
        if name == 'submit':
            s.add_argument('--dry-run', action='store_true', help='show what would be done')
            s.add_argument('--only', nargs='+', help='only these parameters or members')
            s.add_argument('-y', '--yes', action='store_true', help="don't ask for confirmation")
            s.add_argument('--no-regional', action='store_true',
                           help="don't queue the follow-up regional-file jobs")
        if name == 'cancel':
            s.add_argument('-y', '--yes', action='store_true', help="don't ask for confirmation")
        if name == 'regional':
            s.add_argument('--member', help="only this member (e.g. dflt, clubb_c8p), or 'obs'")
            s.add_argument('--force', action='store_true', help='rebuild existing files')
        if name == 'tune':
            s.add_argument('--no-plots', action='store_true', help='text output only')
            s.add_argument('--port', type=int, help='web port for the plots (default 8010)')
            s.add_argument('--config-only', action='store_true',
                           help='only write the QuadTune config file')
            s.add_argument('--rewrite-config', action='store_true',
                           help='regenerate the QuadTune config even if edited by hand')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'init':
            return do_init(a.default_case, a.folder, a.name)
        exp = Experiment(a.config)
        if a.cmd == 'check':
            errors, _ = do_check(exp)
            sys.exit(1 if errors else 0)
        elif a.cmd == 'submit':
            do_submit(exp, a.dry_run, a.only, a.yes, a.no_regional)
        elif a.cmd == 'status':
            do_status(exp)
        elif a.cmd == 'cancel':
            do_cancel(exp, assume_yes=a.yes)
        elif a.cmd == 'regional':
            do_regional(exp, a.member, a.force)
        elif a.cmd == 'tune':
            if a.config_only:
                qt_tune.write_config(exp, rewrite=a.rewrite_config)
            else:
                qt_tune.run(exp, show='none' if a.no_plots else 'browser',
                            rewrite_config=a.rewrite_config, port=a.port)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (SetupError, FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e.args[0] if e.args else e}")


if __name__ == '__main__':
    main()
