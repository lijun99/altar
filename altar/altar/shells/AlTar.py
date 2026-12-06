# -*- python -*-
# -*- coding: utf-8 -*-
#
# michael a.g. aïvázis <michael.aivazis@para-sim.com>
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#

# support
import altar
import textwrap
from . import configuration


# the plexus
class AlTar(altar.plexus, family="altar.shells.altar", namespace="altar"):
    """
    The main action dispatcher for the simple AlTar application
    """

    # types
    from .Action import Action as pyre_action

    # user configurable state
    job = altar.simulations.run()
    job.doc = "the job input parameters"

    model = altar.models.model()
    model.doc = "the AlTar model to sample"

    rng = altar.simulations.rng()
    rng.doc = "the random number generator"

    controller = altar.bayesian.controller()
    controller.doc = "my simulation controller"

    monitors = altar.properties.dict(schema=altar.simulations.monitor())
    monitors.doc = "a collection of event handlers"

    # protocol obligations
    @altar.export
    def main(self, *args, **kwds):
        """
        The main entry point
        """
        # with errors in my configuration, some of its settings were left out
        if self.pyre_executive.errors:
            # so stop rather than run without them
            return configuration.misconfigured(application=self)
        # initialize the job parameters
        self.job.initialize(application=self)
        # activate the appropriate backend (cpu/cuda)
        altar.backends.select_backend(application=self)
        # the random number generator
        self.rng.initialize()
        # the controller
        self.controller.initialize(application=self)
        # and the model; attach whatever the model initialization returns, just in case the
        # model selects an implementation strategy based on my context
        self.model = self.model.initialize(application=self)
        # chain up
        return super().main(*args, **kwds)

    def initialize(self):
        """
        Initialize without running, for debug purpose only
        """
        # with errors in my configuration, some of its settings were left out
        if self.pyre_executive.errors:
            # so stop rather than run without them
            raise SystemExit(configuration.misconfigured(application=self))
        # initialize the job parameters
        self.job.initialize(application=self)
        # activate the appropriate backend (cpu/cuda)
        altar.backends.select_backend(application=self)
        # the random number generator
        self.rng.initialize()
        # the controller
        self.controller.initialize(application=self)
        # and the model; attach whatever the model initialization returns, just in case the
        # model selects an implementation strategy based on my context
        self.model = self.model.initialize(application=self)
        return self

    # pyre framework hooks
    # machine layout adjustments for MPI runs
    def pyre_mpi(self):
        """
        Transfer my {job} settings to the MPI shell
        """
        # get my shell
        shell = self.shell
        # if the programming model is not {MPI}
        if shell.model != "mpi":
            # something really bad has happened
            self.firewall.log(f"the pyre_mpi hook with model={shell.model}")
        # transfer the job settings
        shell.hosts = self.job.hosts
        shell.tasks = self.job.tasks
        # all done
        return self

    # support for the help system
    def pyre_banner(self):
        """
        Place the application banner in the {info} channel
        """
        # show the package header
        yield from textwrap.dedent(altar.meta.header).splitlines()
        # all done
        return

    # interactive session management
    def pyre_interactiveSessionContext(self, context):
        """
        Go interactive
        """
        # protect against bad context
        if context is None:
            # by initializing an empty one
            context = {}

        # add some symbols
        context["altar"] = altar  # my package

        # and chain up
        return super().pyre_interactiveSessionContext(context=context)


# end of file
