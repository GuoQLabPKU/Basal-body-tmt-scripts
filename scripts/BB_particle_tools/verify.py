"""Verify all entry points and synthetic regressions without experimental data."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENTRY_POINTS = {
    'sta': (
        '01_cluster_tubes.py', '02_label_tubes_gui.py', '03_sort_gapstop_tubes.py',
        '04_resample_tubes.py', '05_combine_tube_stars.py', '06_polish_sta_tubes.py',
    ),
    'merge': ('01_preprocess_sta.py', '02_preprocess_spa.py', '03_combine_sta_spa.py'),
    'spa': ('01_curate_spa_gui.py', '02_split_spa_star.py', '03_sort_spa_tubes.py', '04_polish_spa_tubes.py'),
}

IMPORT_CHECK = '''
import importlib.util
from pathlib import Path
import sys
source = Path(sys.argv[1])
sys.path.insert(0, str(source.parent))
name = '_candidate_' + source.stem
spec = importlib.util.spec_from_file_location(name, source)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
'''

UNITTEST = '''
import sys
import unittest
suite = unittest.defaultTestLoader.discover('.', 'test_*.py')
if suite.countTestCases() == 0:
    raise SystemExit('No synthetic tests discovered for this batch')
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
'''

DESKTOP = '''
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pyvista as pv
window = tk.Tk()
try:
    window.withdraw()
    canvas = FigureCanvasTkAgg(Figure(figsize=(1, 1)), master=window)
    canvas.draw()
    window.update_idletasks()
finally:
    window.destroy()
plotter = pv.Plotter(off_screen=True, window_size=(96, 96))
try:
    plotter.add_mesh(pv.Sphere())
    frame = plotter.screenshot(return_img=True)
    assert frame.shape[:2] == (96, 96)
finally:
    plotter.close()
print('Desktop runtime smoke test passed (Tcl/Tk, Matplotlib, PyVista/VTK).')
'''


def run(cwd, env, *args, quiet=False, timeout=180):
    cmd = [sys.executable, '-E', '-s', '-B', *args]
    proc = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout,
                          capture_output=quiet, text=quiet)
    if proc.returncode:
        if quiet:
            sys.stderr.write((proc.stdout or '') + (proc.stderr or ''))
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc.stdout


def check(group, filenames, work, env):
    print(f'\n[{group}] CLI and import checks', flush=True)
    for number, name in enumerate(filenames, 1):
        source = ROOT / group / name
        scratch = work / f'{group}-entry-{number}'
        scratch.mkdir()
        output = run(scratch, env, str(source), '--help', quiet=True, timeout=30)
        if 'usage:' not in output.lower():
            raise AssertionError(f'No CLI usage from {group}/{name}')
        run(scratch, env, '-c', IMPORT_CHECK, str(source), quiet=True, timeout=30)
        if list(scratch.iterdir()):
            raise AssertionError(f'{group}/{name} wrote files during help or import')
        print(f'PASS {group}/{name}: --help and write-free import', flush=True)
    print(f'\n[{group}] synthetic regressions', flush=True)
    run(ROOT / group, env, '-c', UNITTEST, timeout=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=tuple(ENTRY_POINTS), help='Only run one batch.')
    parser.add_argument('--desktop-runtime', action='store_true', help='Also test the desktop runtimes.')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='bb-em-synthetic-') as name:
        work = Path(name)
        env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(work / 'mpl'),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for group, filenames in ENTRY_POINTS.items():
            if args.group is None or group == args.group:
                check(group, filenames, work, env)
        if args.group is None:
            print('\n[merge to spa] cross-batch contract regression', flush=True)
            run(ROOT, env, '-c', UNITTEST, timeout=220)
        if args.desktop_runtime:
            run(work, env, '-c', DESKTOP, timeout=60)
    print('\nAll requested synthetic checks passed.')


if __name__ == '__main__':
    main()
