#!/usr/bin/env python3
# -*- python -*-
# -*- coding: utf-8 -*-
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#

"""
Make kinematicG.gf.h5, the kinematic green's functions of the 9patch example, from
kinematicG.waveforms.h5

The waveforms are those of the first time interval, (2 x 9 patches, 108 traces, 131 samples of
1 s): the strike slip, then the dip slip, of each patch, the patches down dip first, and the 36
stations, three components each. The green's functions of time interval k are the same waveforms
delayed by k samples, zero before, for dt = 1 s; their rows are the time intervals, then the
slips and the patches, (90 x 18, 14148).

    python make_green.py
"""

import argparse
import pathlib

import h5py
import numpy


def main():
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--Nt", type=int, default=90, help="the number of time intervals")
    parser.add_argument("--output", type=pathlib.Path, default=here / "kinematicG.gf.h5",
                        help="the green's functions file")
    options = parser.parse_args()

    with h5py.File(here / "kinematicG.waveforms.h5", "r") as h5:
        waveforms = h5["waveforms"][()]
    sources, traces, samples = waveforms.shape

    # each time interval delays the waveforms by one more sample
    green = numpy.zeros((options.Nt, sources, traces, samples), dtype=waveforms.dtype)
    for k in range(min(options.Nt, samples)):
        green[k, ..., k:] = waveforms[..., :samples - k]

    with h5py.File(options.output, "w") as h5:
        h5["kinematicG.gf"] = green.reshape(options.Nt * sources, traces * samples)
    print(f"{options.output}: {options.Nt * sources} x {traces * samples}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
