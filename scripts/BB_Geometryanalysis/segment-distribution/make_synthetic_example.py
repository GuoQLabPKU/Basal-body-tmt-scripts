"""Create five split-STAR inputs from straight synthetic tubes (no real data)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import starfile

DIRECTORIES = ("Split_star_all", "Split_star_comC", "Split_star_incomC",
               "Split_star_comC-pin", "Split_star_comC-wdr90")
LENGTHS = (2700, 2900, 3030, 3100, 3200, 3300)
BOUNDARIES = ((18, 47), (19, 48), (20, 49), (20, 51), (21, 52), (22, 53))


def make_example(out):
    out.mkdir(parents=True, exist_ok=False)
    for directory in DIRECTORIES:
        (out / directory).mkdir()
    for number, (length, (first, second)) in enumerate(zip(LENGTHS, BOUNDARIES), 1):
        name = f"synthetic_{number:02d}"
        native = pd.DataFrame({
            "rlnMicrographName": f"{name}.mrc",
            "rlnCoordinateX": np.linspace(0, length, 101),
            "rlnCoordinateY": 50.0,
            "rlnHelicalTubeID": 1,
        })
        short = native.assign(rlnCoordinateX=lambda t: t.rlnCoordinateX / 2,
                              rlnCoordinateY=100.0, rlnHelicalTubeID=2)
        tubes = (native, short) if number == 1 else (native,)
        for directory, selection, dx in zip(DIRECTORIES,
                (slice(None), slice(0, second), slice(second, None),
                 slice(0, first), slice(first, second)), (0, 1, 1, 2, 2)):
            table = pd.concat([tube.iloc[selection] for tube in tubes], ignore_index=True)
            table["rlnCoordinateX"] = table["rlnCoordinateX"] + dx
            starfile.write({"particles": table}, out / directory / f"{name}.star", overwrite=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    make_example(parser.parse_args().output_dir)
