"""Run the analysis module's synthetic checks without the registration module."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(folder, *args, env):
    subprocess.run([sys.executable, '-E', '-s', '-B', *args], cwd=ROOT / folder,
                   env=env, check=True, timeout=300)


def main():
    with tempfile.TemporaryDirectory(prefix='bb-analysis-tests-') as name:
        env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=name)
        run('segment-distribution', 'estimate_segment_proportions.py', '--self-test', env=env)
        run('segment-distribution', '-m', 'unittest', '-v', 'test_segment_distribution', env=env)
        run('c9-geometry', '-m', 'unittest', 'discover', '-s', 'tests', '-v', env=env)
    print('All analysis checks passed.')


if __name__ == '__main__':
    main()
