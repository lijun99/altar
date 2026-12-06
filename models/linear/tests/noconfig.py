#!/usr/bin/env python3
# -*- python -*-
# -*- coding: utf-8 -*-
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#

"""
Check that an app that reads no configuration file meant for it says so, shows its help screen
and fails, instead of running on its defaults; that a file named by --config, or one named
after the app, in the startup directory or the user configuration directory, is enough; and that
an app, or the altar plexus, whose configuration has errors, e.g. a missing or malformed file,
stops instead of running without the settings pyre left out.

    python noconfig.py
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile


# the examples, relative to me
EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"
# the linear app run by the altar plexus
PLEXUS = [sys.executable, "-c", "import altar, altar.models.linear; "
          "raise SystemExit(altar.shells.altar(name='linear').run())"]
# what an app whose configuration has errors says
STOPPED = "stopping, since the configuration has errors"


def run(files, *args, user=None, command=("altar-linear",)):
    """
    Run {command} with {args} in a scratch directory that holds {files}, and return its exit
    status and everything it said; with a user configuration directory that holds the files
    {user}, if any, so that the files of whoever runs the test don't count
    """
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="altar-noconfig-"))
    try:
        for name, text in files.items():
            (scratch / name).write_text(text)
        # pyre reads {$XDG_CONFIG_HOME/pyre}, if it is there, instead of ~/.config/pyre or ~/.pyre
        (scratch / "config" / "pyre").mkdir(parents=True)
        for name, text in (user or {}).items():
            (scratch / "config" / "pyre" / name).write_text(text)
        env = {**os.environ, "XDG_CONFIG_HOME": str(scratch / "config")}
        status = subprocess.run([*command, *args], cwd=scratch, capture_output=True,
                                text=True, timeout=600, env=env)
        return status.returncode, status.stdout + status.stderr
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    failures = 0

    # no configuration file at all
    code, said = run({})
    missing = [text for text in ("no configuration file was read", "usage:", "--config=<uri>")
               if text not in said]
    ok = code == 1 and not missing
    if not ok:
        print(f"  exit status {code}, missing {missing}")
        print("\n".join(f"    {line}" for line in said.splitlines()[-12:]))
    print(f"no configuration file: {'ok' if ok else 'FAIL'}")
    failures += not ok

    # the example, found either way; the runs need not succeed, only get past the check
    example = (EXAMPLES / "linear.pfg").read_text()
    for label, files, args, user in [
            ("a file named by --config", {"other.pfg": example}, ["--config=other.pfg"], None),
            ("a file named after the app", {"linear.pfg": example}, [], None),
            ("one in the user configuration directory", {}, [], {"linear.pfg": example}),
    ]:
        code, said = run(files, *args, "--job.gpus=0", "--job.tasks=1", user=user)
        ok = all(text not in said for text in ("no configuration file was read", "usage:", STOPPED))
        if not ok:
            print("\n".join(f"    {line}" for line in said.splitlines()[-12:]))
        print(f"{label}: {'ok' if ok else 'FAIL'}")
        failures += not ok

    # a missing or malformed file: pyre leaves its settings out, and the run stops
    broken = example + "\nlinear:\n  [ broken\n"
    for label, files, args, command in [
            ("a missing file named by --config", {}, ["--config=missing.pfg"], None),
            ("a malformed file named by --config", {"other.pfg": broken}, ["--config=other.pfg"],
             None),
            ("a malformed file named after the app", {"linear.pfg": broken}, [], None),
            ("a malformed file, under the plexus", {"linear.pfg": broken}, [], PLEXUS),
    ]:
        code, said = run(files, *args, "--job.gpus=0", "--job.tasks=1",
                         command=command or ("altar-linear",))
        ok = code != 0 and STOPPED in said and "usage:" not in said
        if not ok:
            print(f"  exit status {code}")
            print("\n".join(f"    {line}" for line in said.splitlines()[-12:]))
        print(f"{label}: {'ok' if ok else 'FAIL'}")
        failures += not ok

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())


# end of file
