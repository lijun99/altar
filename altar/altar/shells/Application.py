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
from . import configuration


# the simple application shell
class Application(altar.application, family="altar.shells.application"):
    """
    The base class for simple AlTar applications
    """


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
        # N.B.: the initialization phase must be respectful of the interdependencies of these
        # components; e.g., both {controller} and {model} expect an initialized {rng}

        # with errors in my configuration, some of its settings were left out
        if self.pyre_executive.errors:
            # so stop rather than run without them
            return configuration.misconfigured(application=self)
        # the configuration files that were read
        files = self.configuration_files()
        # without one meant for me, there is nothing to run
        if not self.configured(files=files):
            # so explain, and show my help screen instead
            return self.unconfigured()
        # say which configuration files were read, so that stray ones don't go unnoticed
        self.report_configuration(files=files)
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
        # sample the posterior distribution
        return self.model.posterior(application=self)


    def configuration_files(self):
        """
        The configuration files that were read, highest precedence first, as pairs of the name
        the user knows each one by and how it was found; the defaults pyre ships with its
        packages are left out
        """
        # the places pyre searches, as the user knows them
        places = {"vfs:/__pyre/startup/": "./", "vfs:/__pyre/user/": "~/.config/pyre/"}
        # by the kind of source, then the later reads of the same kind first
        sources = list(enumerate(self.pyre_executive.configurator.sources))
        sources.sort(key=lambda entry: (entry[1][1].category, entry[0]), reverse=True)
        # collect the files
        files = []
        for _, (uri, priority) in sources:
            name = str(uri)
            # skip the defaults pyre ships with its packages
            if name.startswith("vfs:/__pyre/packages/"):
                continue
            for place, alias in places.items():
                name = name.replace(place, alias)
            how = "--config" if priority.__name__ == "Command" else "found automatically"
            files.append((name, how))
        # all done
        return files


    def configured(self, files):
        """
        Check whether any of the configuration {files} is meant for me: one named by {--config},
        or one named after me, e.g. a {<app>.pfg} in the startup directory
        """
        # the stem of a file name, without its folder and its encoding
        stem = lambda name: name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        # look for one
        return any(how == "--config" or stem(name) == self.pyre_name for name, how in files)


    def unconfigured(self):
        """
        Explain that no configuration file meant for me was read, show my help screen, and
        report the failure
        """
        # under mpi, one explanation is enough
        if self.reporting():
            # my name, as my configuration files carry it
            name = self.pyre_name
            # pick a channel
            channel = self.warning
            channel.line("no configuration file was read")
            channel.line(f"looked for {name}.pfg or {name}.yaml in ./ and ~/.config/pyre/")
            channel.line(f"run where {name}.pfg is, or name a file with --config=<file>")
            channel.log()
            # and show what i can be told
            self.help()
        # a run without a configuration is a failed run
        return 1


    def report_configuration(self, files):
        """
        Log the configuration {files} that were read, highest precedence first, so that the first
        one to set a value is the one that counts: the ones named by {--config}, then the ones
        found by name, e.g. a {<app>.pfg} in the startup directory
        """
        # under mpi, one report is enough
        if not self.reporting():
            return self
        # pick a channel
        channel = self.info
        channel.line("configuration files, highest precedence first:")
        for name, how in files:
            channel.line(f"    {name} ({how})")
        channel.log()
        # all done
        return self


    def reporting(self):
        """
        Check whether i am the one to report, which under mpi is the task with rank 0
        """
        # easy enough
        return configuration.reporting(application=self)


    # pyre framework hooks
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
        context["altar"] = altar # my package
        # and chain up
        return super().pyre_interactiveSessionContext(context=context)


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

        # get my job parameters
        job = self.job
        # transfer the job settings
        shell.hosts = job.hosts
        shell.tasks = job.tasks

        # all done
        return self


# end of file
