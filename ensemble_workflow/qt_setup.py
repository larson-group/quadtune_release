"""
Setting up and submitting a QuadTune ensemble from a notebook (or any Python
session): the notebook counterpart of `qt_ensemble.py init / check / submit`.

    describe_case(path)          summary of the default case
    param_defaults(path, names)  default values of namelist parameters (atm_in)
    write_experiment(...)        write experiment.yaml from settings given in Python
    preview(exp)                 the runs submit would create, their namelist changes and cost
    submit(exp, confirm)         submit them, through a small job on Derecho
    submit_log(exp)              that job's progress

The settings live in experiment.yaml either way, so an experiment set up here can
be continued on the command line and vice versa.
"""

import datetime
import glob
import json
import os
import re
import shlex
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qt_ensemble as qe  # noqa: E402
from qt_ensemble import Case, SetupError  # noqa: E402

# Settings write_experiment manages; other keys in an existing experiment.yaml
# (e.g. tune:, history_root, metrics_file) are kept as they are.
MANAGED = ['name', 'default_case', 'ensemble_root', 'params', 'one_sided_params', 'tied_params',
           'nyears', 'start_year', 'stop_option', 'stop_n', 'resubmit', 'wallclock',
           'metrics', 'box_size', 'project', 'averaging', 'clone_default', 'user_nl_cam',
           'note']


def _case(case):
    return case if isinstance(case, Case) else Case(os.path.expandvars(os.path.expanduser(case)))


def describe_case(case):
    """Print what matters about a default case for an ensemble."""
    d = _case(case)
    status = d.last_status() or 'never submitted'
    print(f"Case {d.name}  ({d.root})")
    print(f"  compset   {d.get('COMPSET')}")
    print(f"  grid      {d.get('ATM_GRID')}   machine {d.get('MACH')}   project {d.get('PROJECT')}")
    print(f"  cores     {d.get('TOTALPES')}")
    print(f"  built     {'yes' if d.get('BUILD_COMPLETE', '').upper() == 'TRUE' else 'NO'}")
    print(f"  run       starts {d.get('RUN_STARTDATE')}; STOP_OPTION={d.get('STOP_OPTION')} "
          f"STOP_N={d.get('STOP_N')} RESUBMIT={d.get('RESUBMIT')} "
          f"CONTINUE_RUN={d.get('CONTINUE_RUN')}; wall-clock limit {d.job_wallclock('case.run')}")
    print(f"  status    {status}")
    hist = d.hist_dir()
    files = []
    for dd in (hist, d.get('RUNDIR') or ''):
        files += glob.glob(os.path.join(dd, f"{d.name}.cam.h0a.*-*.nc")) or \
            glob.glob(os.path.join(dd, f"{d.name}.cam.h0.*-*.nc"))
    months = sorted({re.search(r'\.(\d{4}-\d\d)\.nc$', f).group(1) for f in files
                     if re.search(r'\.\d{4}-\d\d\.nc$', f)})
    print(f"  output    {len(months)} monthly history files"
          + (f" ({months[0]} to {months[-1]})" if months else ''))
    ypd, source = d.speed()
    if ypd:
        pes = int(d.get('TOTALPES') or 0)
        print(f"  speed     {ypd:.2f} simulated years/day -> about "
              f"{pes * 24 / ypd:,.0f} core-hours per simulated year  ({source})")
    else:
        print("  speed     unknown yet (no timing information)")
    nl = os.path.join(d.root, 'user_nl_cam')
    if os.path.exists(nl):
        vals = {k: v for k, v in qe.build_regional.read_namelist_values(nl).items()
                if re.fullmatch(r'\s*[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?\s*', v)}
        if vals:
            print("  numeric settings in user_nl_cam:")
            for k, v in vals.items():
                print(f"    {k} = {v.strip()}")


def param_defaults(case, names):
    """Default values of namelist parameters in the case's atm_in.
    names: a list, or a string with names separated by spaces or commas, or a single
    pattern ending in '*' (e.g. 'clubb_c*') to list all matching numeric parameters."""
    d = _case(case)
    atm_in = d.atm_in(prefer='docs')
    if not atm_in:
        raise SetupError(f"{d.name} has no atm_in yet (run ./preview_namelists in the case)")
    nml = qe.read_nml(atm_in)
    if isinstance(names, str):
        names = [n for n in re.split(r'[\s,]+', names) if n]
    out = {}
    for n in names:
        if n.endswith('*'):
            pre = n[:-1].lower()
            out.update({k: v for k, v in sorted(nml.items())
                        if k.startswith(pre) and isinstance(v, float)})
        else:
            out[n] = nml.get(n.lower())
    width = max([len(k) for k in out] + [10])
    for k, v in out.items():
        print(f"  {k:{width}s}  {'NOT FOUND in atm_in' if v is None else format(v, 'g') if isinstance(v, float) else v}")
    return out


def write_experiment(folder, default_case, params, nyears, name=None, **settings):
    """Write (or update) <folder>/experiment.yaml and return the Experiment.

    folder: the experiment's folder; its last part is the experiment name (used in the
    case names <name>_<param>m/p) unless name is given.

    params: {name: [low, high]}. Other settings as in experiment.yaml, e.g.
    one_sided_params, start_year, stop_option, stop_n, resubmit, wallclock, metrics,
    ensemble_root, tied_params, box_size, project; None leaves a setting out.
    Settings this function doesn't manage (e.g. tune:) are kept."""
    if not isinstance(params, dict) or not isinstance(name, (str, type(None))):
        raise SetupError("write_experiment(folder, default_case, params, nyears, ...) got its "
                         "arguments in an older order: this notebook is older than the "
                         "QuadTune code. Copy the current notebook from ensemble_workflow/ "
                         "(your experiment's settings are unchanged)")
    unknown = set(settings) - set(MANAGED)
    if unknown:
        raise SetupError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    path = qe.experiment_file(folder)
    name = qe.check_name(name or os.path.basename(os.path.dirname(path)))
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = yaml.safe_load(f) or {}
        if old.get('name') not in (None, name) and _members_exist(old):
            raise SetupError(f"{path} belongs to experiment {old.get('name')}, whose runs "
                             f"exist; use a new file for a new experiment")
    new = {k: v for k, v in old.items() if k not in MANAGED}
    vals = dict(name=name, default_case=default_case,
                params={str(k): [_num(x) for x in v] for k, v in params.items()},
                nyears=int(nyears), **settings)
    out = {k: vals[k] for k in MANAGED if vals.get(k) not in (None, [], {})}
    out.update(new)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = yaml.safe_dump(out, sort_keys=False, default_flow_style=None)
    with open(path + '.tmp', 'w') as f:
        f.write(f"# QuadTune ensemble settings, written by qt_setup.write_experiment "
                f"{datetime.datetime.now():%Y-%m-%d %H:%M}.\n"
                f"# All settings are described in the template from `qt_ensemble.py init`.\n")
        f.write(text)
    os.replace(path + '.tmp', path)
    print(f"Wrote {path}")
    return qe.Experiment(path)


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise SetupError(f"parameter values must be numbers, got {x!r}")
    return x


def _members_exist(cfg):
    try:
        exp_root = os.path.expandvars(os.path.expanduser(
            cfg.get('ensemble_root') or os.path.dirname(cfg['default_case'])))
        labels = [f"{p}{s}" for p in cfg.get('params', {}) for s in 'mp'] + \
            (['dflt'] if cfg.get('clone_default') else [])
        return any(os.path.exists(os.path.join(exp_root, f"{cfg['name']}_{label}"))
                   for label in labels)
    except (KeyError, TypeError):
        return False


def preview(exp):
    """Show what submit would do and what it costs; returns the confirmation number."""
    errors, warnings = qe.do_check(exp, quiet=True)
    todo = [m for m in exp.new_cases() if not os.path.exists(m[1])]
    if exp.note:
        print(f"NOTE: {exp.note}\n")
    print(f"Ensemble {exp.name}: {len(todo)} new runs (cases in {exp.ensemble_root})")
    for label, root, p, v in todo:
        ch = ', '.join(f"{k} = {qe.fmt_value(x)}" for k, x in exp.changes_for(p, v).items())
        print(f"  {os.path.basename(root):45s} {ch or '(default parameter values)'}")
    if exp.user_nl_cam:
        print("  and in every one: " + '; '.join(f"{k} = {x}" for k, x in exp.user_nl_cam.items()))
    est = qe.estimate_cost(exp, todo)
    print("\n" + qe.cost_summary(est))
    qe.report(errors, warnings)
    if errors:
        print("\nFix the errors above before submitting.")
        return None
    if not todo:
        return None
    code = qe.confirmation_number(est)
    what = "the estimated core-hours" if est['total'] is not None else "the number of runs"
    print(f"\nTo submit, set CONFIRM = {code}  ({what}) and run the submit cell.")
    return code


# --------------------------------------------------------------------------
# Submitting through a job on Derecho
# --------------------------------------------------------------------------
def _submit_record(exp):
    return os.path.join(exp.dir, 'submit_job.json')


def _job_state(job_id):
    """PBS state letter of a job (Q, R, ...), or None if finished/unknown."""
    try:
        out = subprocess.run(['qstat', '-x', '-f', job_id], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r'job_state = (\w)', out)
    return m.group(1) if m and m.group(1) not in ('F', 'E') else None


def submit(exp, confirm, walltime=None):
    """Submit the ensemble: a small job on Derecho's develop queue runs
    `qt_ensemble.py submit` there (cloning, namelist checks, case.submit).
    confirm must equal the number preview() asked for."""
    rec_path = _submit_record(exp)
    if os.path.exists(rec_path):
        with open(rec_path) as f:
            prev = json.load(f)
        state = _job_state(prev['job'])
        if state:
            print(f"Not submitted: the submit job {prev['job']} from {prev['time']} is still "
                  f"{'running' if state == 'R' else 'waiting in the queue'}. "
                  f"Follow it with submit_log(exp).")
            return None
    errors, warnings = qe.do_check(exp, quiet=True)
    if errors:
        qe.report(errors, warnings)
        print("\nNot submitted: fix the errors above first.")
        return None
    todo = [m for m in exp.new_cases() if not os.path.exists(m[1])]
    if not todo:
        print(f"Nothing to submit: all {len(exp.new_cases())} ensemble cases already exist "
              f"(their progress: do_status(exp)). Nothing was changed.")
        return None
    est = qe.estimate_cost(exp, todo)
    code = qe.confirmation_number(est)
    if confirm is None or str(confirm).replace(',', '') != str(code):
        print(qe.cost_summary(est))
        print(f"\nNot submitted: to confirm, set CONFIRM = {code} (it is {confirm!r}). "
              f"If you changed settings, run the preview again first.")
        return None
    if exp.default.get('MACH') != 'derecho':
        raise SetupError(f"submitting from a notebook is set up for Derecho cases; "
                         f"{exp.default.get('MACH')} cases: use `qt_ensemble.py submit` there")
    os.makedirs(exp.log_dir, exist_ok=True)
    log = os.path.join(exp.log_dir, 'submit_job.log')
    script = os.path.join(exp.log_dir, 'submit_job.pbs')
    minutes = walltime or min(360, 15 + 4 * len(todo))
    py = '/glade/u/apps/opt/conda/envs/npl/bin/python'  # NCAR's standard Python on Derecho
    with open(script, 'w') as f:
        f.write(f"""#!/bin/bash -l
#PBS -N qtsubmit_{exp.name[:20]}
#PBS -A {exp.project}
#PBS -q develop
#PBS -l select=1:ncpus=1:mem=8GB
#PBS -l walltime={minutes // 60:02d}:{minutes % 60:02d}:00
#PBS -j oe
#PBS -o {log}
# Creates and submits the ensemble's runs (written by qt_setup.submit; confirmed
# estimate {code}).
echo "Started $(date) on $(hostname)"
{py} {shlex.quote(os.path.join(HERE, 'qt_ensemble.py'))} submit -c {shlex.quote(exp.config_path)} -y
echo "Finished $(date)"
""")
    on_derecho = os.environ.get('NCAR_HOST') == 'derecho'
    queue = 'develop' if on_derecho else 'develop@desched1'
    if os.path.exists(log):
        os.replace(log, log + '.previous')
    p = subprocess.run(['qsub', '-q', queue, script], capture_output=True, text=True)
    if p.returncode != 0:
        raise SetupError(f"qsub failed: {p.stderr.strip() or p.stdout.strip()}")
    job = p.stdout.strip()
    with open(rec_path, 'w') as f:
        json.dump({'job': job, 'time': datetime.datetime.now().isoformat(timespec='seconds'),
                   'confirmed_core_hours': code, 'runs': [m[0] for m in todo]}, f, indent=1)
    print(f"Submitted job {job} on Derecho's develop queue: it creates and submits "
          f"{len(todo)} runs.\nIts log: {log}\nFollow it with submit_log(exp); then the "
          f"progress table (do_status) shows the runs.")
    return job


def submit_log(exp, lines=40):
    """State and output of the latest submit job."""
    rec_path = _submit_record(exp)
    if not os.path.exists(rec_path):
        print("No submit job recorded for this experiment.")
        return
    with open(rec_path) as f:
        rec = json.load(f)
    state = _job_state(rec['job'])
    print(f"Submit job {rec['job']} (submitted {rec['time']}): "
          + {None: 'finished', 'Q': 'waiting in the queue', 'R': 'running'}.get(state, state))
    log = os.path.join(exp.log_dir, 'submit_job.log')
    if os.path.exists(log):
        with open(log, errors='replace') as f:
            text = f.read().splitlines()
        print('\n'.join(text[-lines:]))
    elif state is None:
        print("(no log yet; the job may not have started)")
