# Basal-body EM particle processing

These scripts label, sort, resample and merge particle STAR files.

## Environment

Use Python 3.12. From this folder, create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. On Windows x86-64, install the pinned dependencies:

```sh
python -m pip install -r requirements-lock.txt
```

On other platforms, use `requirements.txt` for the core dependencies. For the STA labeling GUI, install `requirements-gui-lock.txt` instead on Windows (includes PyVista and VTK). The SPA curation GUI requires Tk (`tkinter`) and a desktop display.

## Usage

- [STA](sta/README.md): find, label, sort and resample particles from tomograms.
- [STA–SPA merge](merge/README.md): prepare the two particle sets and merge them by micrograph.
- [SPA](spa/README.md): curate, split, sort and resample particles from micrographs.

Run the examples from this folder. Replace the `data/` paths with your inputs and use fresh output paths. Add `--help` to any script for more options.
