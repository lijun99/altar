# -*- python -*-
# -*- coding: utf-8 -*-
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#


def reporting(application):
    """
    Check whether {application} is the one to report, which under mpi is the task with rank 0
    """
    # get its shell
    shell = application.shell
    # under mpi, only rank 0 reports
    return not (shell.model == "mpi" and shell.world is not None and shell.world.rank != 0)


def misconfigured(application):
    """
    Report the errors pyre found reading the configuration of {application}, e.g. a file named by
    {--config} that is missing or malformed, whose settings it leaves out, and fail the run
    """
    # the errors, which pyre logs only as warnings, and then carries on
    errors = application.pyre_executive.errors
    # under mpi, one report is enough
    if reporting(application):
        # pick a channel
        channel = application.error
        channel.line("stopping, since the configuration has errors:")
        channel.indent()
        for error in errors:
            channel.report(report=str(error).splitlines())
        channel.outdent()
        # the error channel is fatal, so this ends the run
        channel.log()
    # a run with errors in its configuration is a failed run
    return 1


# end of file
