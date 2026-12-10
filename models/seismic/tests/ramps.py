#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#

# static models with {patches} set and ramps after the slips, the last columns of their green's
# functions: alone, and in an ensemble, an insar model with ramps cascaded with a gps model
# without; their likelihoods against numpy; and a static model with fewer parameters than the
# slips of its patches, refused
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import numpy

PATCHES, RAMPS, CHAINS, SIGMA = 4, 3, 8, 10.0
SIZE = {"gps": 12, "insar": 15}
SLIPS = """
            strikeslip:
                count = {patches}
                prior = gaussian
                prior.mean = 0
                prior.sigma = {sigma}
            dipslip:
                count = {patches}
                prior = gaussian
                prior.mean = 0
                prior.sigma = {sigma}
            ramp:
                count = {ramps}
                prior = gaussian
                prior.mean = 0
                prior.sigma = {sigma}"""
ALONE = """
slipmodel:
    model = altar.models.seismic.static
    model:
        case = .
        patches = {patches}
        psets_list = [{psets}]
        green = insar.gf.h5
        dataobs:
            observations = {insar}
            data_file = insar.data.h5
            cd_std = 0.2
        psets:
            strikeslip = contiguous
            dipslip = contiguous
            ramp = contiguous""" + SLIPS + """
    job:
        tasks = 1
        gpus = 0
        chains = {chains}
"""
ENSEMBLE = """
slipmodel:
    model = altar.models.ensemble
    model:
        case = .
        psets_list = [strikeslip, dipslip, ramp]
        psets:
            strikeslip = contiguous
            dipslip = contiguous
            ramp = contiguous""" + SLIPS + """
        models:
            gps = altar.models.seismic.static
            gps:
                cascaded = True
                case = .
                patches = {patches}
                psets_list = [strikeslip, dipslip]
                green = gps.gf.h5
                dataobs:
                    observations = {gps}
                    data_file = gps.data.h5
                    cd_std = 0.1
            insar = altar.models.seismic.static
            insar:
                case = .
                patches = {patches}
                psets_list = [strikeslip, dipslip, ramp]
                green = insar.gf.h5
                dataobs:
                    observations = {insar}
                    data_file = insar.data.h5
                    cd_std = 0.2
    job:
        tasks = 1
        gpus = 0
        chains = {chains}
"""


def loglike(G, d, std, x):
    """
    The gaussian log likelihood of the data {d} of {G} at the rows of {x}, a constant {std}
    """
    r = x @ G.T - d
    return -0.5 * (d.size * math.log(2 * math.pi * std ** 2) + (r ** 2).sum(axis=1) / std ** 2)


def likelihoods(config):
    """
    The prior and data likelihoods of a step of the model of {config}, at random samples
    """
    (pathlib.Path.cwd() / "slipmodel.pfg").write_text(config)
    sys.argv = [sys.argv[0], "--config=slipmodel.pfg"]
    import altar
    import altar.models.seismic
    model = altar.shells.altar(name="slipmodel").initialize().model

    class Dispatcher:
        def __getattr__(self, name):
            return name

        def notify(self, **kwds):
            return

    class Annealer:
        dispatcher = Dispatcher()

    class Step:
        pass

    θ = numpy.random.default_rng(2).normal(0, 2, (CHAINS, 2 * PATCHES + RAMPS))
    step = Step()
    step.beta = 1.0
    step.theta = θ.copy()
    step.prior, step.data, step.posterior = (numpy.zeros(CHAINS) for _ in range(3))
    model.likelihoods(annealer=Annealer(), step=step)
    return θ, step.prior, step.data


def main():
    import h5py
    rng = numpy.random.default_rng(5)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="altar-ramps-"))
    G = {"gps": rng.standard_normal((SIZE["gps"], 2 * PATCHES)),
         "insar": rng.standard_normal((SIZE["insar"], 2 * PATCHES + RAMPS))}
    d = {name: rng.standard_normal(n) for name, n in SIZE.items()}
    for name in SIZE:
        with h5py.File(scratch / f"{name}.gf.h5", "w") as h5:
            h5[f"{name}.gf"] = G[name]
        with h5py.File(scratch / f"{name}.data.h5", "w") as h5:
            h5[f"{name}.data"] = d[name]
    failures = 0
    for case in ("alone", "ensemble", "refused"):
        done = subprocess.run([sys.executable, __file__, "--worker", str(scratch), case],
                              capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith("  ")]
        print("\n".join(lines))
        failures += done.returncode != 0 or any("FAILED" in line for line in lines) or not lines
        if done.returncode and not lines:
            print(done.stdout[-2000:], done.stderr[-2000:])
    print("ramps:", "passed" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


def worker(scratch, case):
    import h5py
    os.chdir(scratch)
    G, d = {}, {}
    for name in SIZE:
        with h5py.File(f"{name}.gf.h5", "r") as h5:
            G[name] = h5[f"{name}.gf"][()]
        with h5py.File(f"{name}.data.h5", "r") as h5:
            d[name] = h5[f"{name}.data"][()]
    keys = dict(patches=PATCHES, ramps=RAMPS, sigma=SIGMA, chains=CHAINS, gps=SIZE["gps"], insar=SIZE["insar"])

    def report(label, error, tolerance):
        ok = error <= tolerance
        print(f"  {label}: {error:.2e} (tolerance {tolerance:.0e}) {'ok' if ok else 'FAILED'}")

    if case == "refused":
        # the ramps' columns, with only the strike slips as parameters
        label = "fewer parameters than the slips of the patches: refused"
        try:
            likelihoods(ALONE.format(psets="strikeslip, ramp", **keys))
        except (SystemExit, Exception) as stop:
            # the journal's error channel raises, or the model exits
            report(label, 0 if isinstance(stop, SystemExit) or "ApplicationError" in type(stop).__name__ else 1, 0)
            return 0
        report(label, 1, 0)
        return 0
    if case == "alone":
        θ, prior, data = likelihoods(ALONE.format(psets="strikeslip, dipslip, ramp", **keys))
        report("alone: data likelihood with ramps", numpy.abs(data - loglike(G["insar"], d["insar"], 0.2, θ)).max(), 1e-9)
        return 0
    θ, prior, data = likelihoods(ENSEMBLE.format(**keys))
    # the cascaded gps model's likelihood is in the prior, beside the gaussian priors of all parameters
    gaussian = -0.5 * ((θ / SIGMA) ** 2).sum(axis=1) - 0.5 * θ.shape[1] * math.log(2 * math.pi * SIGMA ** 2)
    report("ensemble: cascaded gps likelihood, without ramps",
           numpy.abs(prior - gaussian - loglike(G["gps"], d["gps"], 0.1, θ[:, :2 * PATCHES])).max(), 1e-9)
    report("ensemble: insar data likelihood, with ramps", numpy.abs(data - loglike(G["insar"], d["insar"], 0.2, θ)).max(), 1e-9)
    return 0


if __name__ == "__main__":
    if "--worker" in sys.argv:
        i = sys.argv.index("--worker")
        sys.exit(worker(pathlib.Path(sys.argv[i + 1]), sys.argv[i + 2]))
    sys.exit(main())


# end of file
