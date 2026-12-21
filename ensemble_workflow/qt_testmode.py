#!/usr/bin/env python3
"""
Test mode: try the whole QuadTune ensemble pipeline with a few short runs before
spending the core-hours of the real ensemble.

From a real experiment's settings, make_test_experiment() writes a separate test
experiment (folder <experiment folder>_test, cases <name>_test_*) that
  - uses only a few of the parameters (default: the first 2),
  - reruns the default settings as a new short case too (<name>_test_dflt), so your
    default case is never touched,
  - runs every case for a few days (default 5) with daily output of the first
    history file,
  - and builds each regional file from the mean of all of a run's output.

Everything after that is the real pipeline, unchanged: check, preview and cost,
submit (cloning, namelist checks, case.submit, the follow-up regional-file jobs),
status, the observations file, cancel, and QuadTune with its plots. The answers are
meaningless; the point is that every step works.

The test uses these general experiment.yaml settings, which a real experiment can
use too: clone_default, averaging: all_output, user_nl_cam, note.

In Python (notebook part T):
    texp = qt_testmode.make_test_experiment('/glade/work/$USER/qt_experiments/mytune')
    ... the usual qt_ensemble / qt_setup / qt_tune calls with texp ...
    qt_testmode.clean_up(texp, confirm)     # delete the test's cases, output and folder

Command line:
    python qt_testmode.py make -c /glade/work/$USER/qt_experiments/mytune [--params a b] [--days 5]
    python qt_ensemble.py check  -c /glade/work/$USER/qt_experiments/mytune_test   (etc.)
    python qt_testmode.py clean -c /glade/work/$USER/qt_experiments/mytune_test
"""

import argparse
import os
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qt_ensemble as qe  # noqa: E402
import qt_setup  # noqa: E402
from qt_ensemble import Case, SetupError  # noqa: E402

DAYS = 5
NPARAMS = 2
WALLCLOCK = '00:30:00'


def _first_element(raw, value):
    """A namelist array setting (e.g. nhtfrq = 0,-24,-6) with its first element replaced."""
    parts = [x.strip() for x in raw.split(',')] if raw else []
    return ', '.join([value] + parts[1:])


def history_settings(default_case):
    """user_nl_cam settings for daily output in the first history file (one day per
    file), keeping the other history files as the default case has them."""
    atm_in = default_case.atm_in(prefer='docs')
    raw = qe.build_regional.read_namelist_values(atm_in) if atm_in else {}
    return {'nhtfrq': _first_element(raw.get('nhtfrq'), '-24'),
            'mfilt': _first_element(raw.get('mfilt'), '1')}


def make_test_experiment(source, params=None, days=DAYS, folder=None, wallclock=WALLCLOCK):
    """Write the test experiment for a real experiment and return it (an Experiment).

    source: the real experiment's folder (or its experiment.yaml, or an Experiment).
    params: the parameters to test (default: the first 2 of the real experiment).
    days: run length of each test case.
    folder: the test experiment's folder (default: <real folder>_test).
    wallclock: wall-clock limit of each test run."""
    real = source if isinstance(source, qe.Experiment) else qe.Experiment(source)
    if real.c.get('test_mode'):
        raise SetupError(f"{real.dir} is already a test experiment")
    if params is None:
        params = list(real.params)[:NPARAMS]
    elif isinstance(params, str):
        params = params.split()
    unknown = [p for p in params if p not in real.params]
    if unknown:
        raise SetupError(f"not parameters of experiment {real.name}: {', '.join(unknown)}")
    if not params:
        raise SetupError("test at least one parameter")
    folder = os.path.abspath(os.path.expandvars(os.path.expanduser(folder or real.dir + '_test')))
    path = qe.experiment_file(folder)

    # Settings that write_experiment doesn't manage are seeded into the file first; it
    # keeps them.
    extra = {'test_mode': True, 'test_of': real.dir}
    if real.metrics_file:
        extra['metrics_file'] = os.path.abspath(real.metrics_file)
    for k in ('regional_queue', 'tune'):
        if real.c.get(k) is not None:
            extra[k] = real.c[k]
    if os.path.exists(path):
        with open(path) as f:
            old = yaml.safe_load(f) or {}
        if not old.get('test_mode'):
            raise SetupError(f"{path} exists and is not a test experiment; choose another folder")
    else:
        old = {}
    old.update(extra)
    os.makedirs(folder, exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(old, f, sort_keys=False, default_flow_style=None)

    texp = qt_setup.write_experiment(
        folder, real.default.root, {p: real.params[p] for p in params}, 1,
        ensemble_root=real.c.get('ensemble_root'),
        one_sided_params=[p for p in real.one_sided if p in params],
        tied_params={p: t for p, t in real.tied.items() if p in params},
        metrics=real.c.get('metrics'), box_size=real.box_size, project=real.project,
        stop_option='ndays', stop_n=int(days), resubmit=0, wallclock=wallclock,
        averaging='all_output', clone_default=True,
        user_nl_cam=history_settings(real.default),
        note=(f"TEST experiment: {days}-day runs of {len(params)} parameter"
              f"{'s' if len(params) > 1 else ''} ({', '.join(params)}), to check that the "
              f"pipeline works. Its regional files and QuadTune results mean nothing."))
    print(f"Test experiment {texp.name}: {len(texp.new_cases())} runs of {days} days "
          f"({', '.join(os.path.basename(m[1]) for m in texp.new_cases())})")
    return texp


def _test_experiment(texp):
    texp = texp if isinstance(texp, qe.Experiment) else qe.Experiment(texp)
    if not texp.c.get('test_mode'):
        raise SetupError(f"{texp.dir} is not a test experiment (made by qt_testmode)")
    return texp


def test_paths(texp):
    """Folders of the test: each test case, its run directory and archive, and the
    test experiment folder. Only folders named after the test's cases are listed."""
    texp = _test_experiment(texp)
    keep = {os.path.realpath(texp.default.root)}
    paths = []
    for label, root, p, v in texp.new_cases():
        if not os.path.exists(root):
            continue
        name = os.path.basename(root)
        cands = [root]
        try:
            case = Case(root)
            cands += [case.get('DOUT_S_ROOT') or '', os.path.dirname(case.get('RUNDIR') or '')]
        except SetupError:
            pass
        for c in cands:
            if c and os.path.isdir(c) and os.path.basename(c.rstrip('/')) == name \
                    and os.path.realpath(c) not in keep and c not in paths:
                paths.append(c)
    if os.path.isdir(texp.dir) and os.path.basename(texp.dir) == texp.name:
        paths.append(texp.dir)
    return paths


def clean_up(texp, confirm=None):
    """Delete a finished test: its cases, their run and archive folders, and the test
    experiment folder. confirm must equal the number of folders listed."""
    texp = _test_experiment(texp)
    jobs = qe.ensemble_jobs(texp)
    if jobs:
        print(f"The test still has {len(jobs)} jobs in the queue; cancel them first "
              f"(qt_ensemble.do_cancel) or wait for them to finish:")
        qe.list_jobs(jobs)
        return 0
    paths = test_paths(texp)
    if not paths:
        print("Nothing to delete.")
        return 0
    print(f"Folders of test experiment {texp.name}:")
    for p in paths:
        print(f"  {p}")
    if str(confirm).strip() != str(len(paths)):
        print(f"\nNothing deleted. To delete these {len(paths)} folders, "
              + (f"set CLEAN_UP = {len(paths)}." if qe._in_notebook()
                 else f"type {len(paths)} when asked, or add -y."))
        return 0
    for p in paths:
        shutil.rmtree(p)
    print(f"\nDeleted {len(paths)} folders.")
    return len(paths)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make', help="write a test experiment from a real experiment's settings")
    m.add_argument('-c', '--config', required=True, help="the real experiment's folder")
    m.add_argument('--params', nargs='+', help=f'parameters to test (default: the first {NPARAMS})')
    m.add_argument('--days', type=int, default=DAYS, help=f'run length in days (default {DAYS})')
    m.add_argument('--folder', help='test experiment folder (default: <folder>_test)')
    m.add_argument('--wallclock', default=WALLCLOCK, help=f'wall-clock limit (default {WALLCLOCK})')
    c = sub.add_parser('clean', help="delete a test's cases, output and folder")
    c.add_argument('-c', '--config', required=True, help="the test experiment's folder")
    c.add_argument('-y', '--yes', action='store_true', help="don't ask for confirmation")
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'make':
            texp = make_test_experiment(a.config, a.params, a.days, a.folder, a.wallclock)
            print(f"\nNext: python qt_ensemble.py check -c {texp.dir}\n"
                  f"      python qt_ensemble.py submit -c {texp.dir}")
        elif a.cmd == 'clean':
            texp = _test_experiment(a.config)
            n = len(test_paths(texp))
            confirm = n if a.yes else None
            if not a.yes and n and sys.stdin.isatty():
                for p in test_paths(texp):
                    print(f"  {p}")
                confirm = input(f"To delete these {n} folders, type {n}: ").strip()
            clean_up(texp, confirm)
    except (SetupError, FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"error: {e.args[0] if e.args else e}")


if __name__ == '__main__':
    main()
