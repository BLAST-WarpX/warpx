# Copyright 2017-2022 The WarpX Community
#
# This file is part of WarpX. It defines the wrapper functions that directly
# call the underlying compiled routines through nanobind.
#
# NOTE: We will reduce the libwarpx.py level of abstraction eventually!
# Please add new functionality directly to nanobind-bound modules
# and call them via sim.extension.libwarpx_so. ... and sim.extension.Config and
# sim.extension.warpx. ... from user code.
#
# Authors: Axel Huebl, Andrew Myers, David Grote, Remi Lehe, Weiqun Zhang
#
# License: BSD-3-Clause-LBNL

import atexit
import os
import sys

from .Geometry import geometry


class LibWarpX:
    """This class manages the WarpX classes, part of the Python module from the compiled C++ code.
    It will only load the library when it is referenced, and this can only be done after
    the geometry is defined so that the version of the library that is needed can be determined.
    Once loaded, all the settings of function call interfaces are set up.
    """

    def __init__(self):
        # Track whether amrex and warpx have been initialized
        self.initialized = False
        atexit.register(self.finalize)

        # set once libwarpx_so is loaded
        self.__version__ = None

    def __getattr__(self, attribute):
        if attribute == "libwarpx_so":
            # If the 'libwarpx_so' is referenced, load it.
            # Once loaded, it gets added to the dictionary so this code won't be called again.
            self.load_library()
            return self.__dict__[attribute]
        elif attribute == "warpx":
            # A `warpx` attribute has not yet been assigned, so `initialize_warpx` has not been called.
            raise AttributeError(
                "Trying to access libwarpx.warpx before initialize_warpx has been called!"
            )
        else:
            # For any other attribute, call the built-in routine - this should always
            # return an AttributeError.
            return self.__getattribute__(attribute)

    @property
    def libwarpx_so_loaded(self):
        """Check if the compiled ``warpx_pybind_*`` module is loaded.

        Contrary to accessing ``libwarpx_so``, this does not load it.
        """
        return "libwarpx_so" in self.__dict__

    def _get_package_root(self):
        """
        Get the path to the installation location (where libwarpx.so would be installed).
        """
        cur = os.path.abspath(__file__)
        while True:
            name = os.path.basename(cur)
            if name == "pywarpx":
                return cur
            elif not name:
                return ""
            cur = os.path.dirname(cur)

    def load_library(self):
        if "libwarpx_so" in self.__dict__:
            raise RuntimeError(
                "Invalid attempt to load the nanobind bindings library multiple times. "
                "Note that multiple AMReX/WarpX geometries cannot be loaded yet into the same Python process. "
                "Please write separate scripts for each geometry."
            )

        # --- Use geometry to determine whether to import the 1D, 2D, 3D or RZ version.
        # --- The geometry must be setup before the lib warpx shared object can be loaded.
        try:
            _dims = str(geometry.dims)
        except AttributeError:
            raise Exception(
                "The shared object could not be loaded. The geometry must be setup before the WarpX nanobind module can be accessed. The geometry determines which version of the shared object to load."
            )

        if _dims == "RZ":
            self.geometry_dim = "rz"
        elif _dims == "1" or _dims == "2" or _dims == "3":
            self.geometry_dim = "%dd" % int(_dims)
        else:
            raise Exception("Undefined geometry %d" % _dims)

        try:
            if self.geometry_dim == "1d":
                import amrex.space1d as amr

                self.amr = amr
                from . import warpx_pybind_1d as cxx_1d

                self.libwarpx_so = cxx_1d
                self.dim = 1
            elif self.geometry_dim == "2d":
                import amrex.space2d as amr

                self.amr = amr
                from . import warpx_pybind_2d as cxx_2d

                self.libwarpx_so = cxx_2d
                self.dim = 2
            elif self.geometry_dim == "rz":
                import amrex.space2d as amr

                self.amr = amr
                from . import warpx_pybind_rz as cxx_rz

                self.libwarpx_so = cxx_rz
                self.dim = 2
            elif self.geometry_dim == "3d":
                import amrex.space3d as amr

                self.amr = amr
                from . import warpx_pybind_3d as cxx_3d

                self.libwarpx_so = cxx_3d
                self.dim = 3

            self.Config = self.libwarpx_so.Config
        except ImportError as e:
            raise Exception(
                f"Could not load the WarpX module for dimensionality '{self.geometry_dim}': {e}\n"
                f"If it was not compiled in this Python install, please recompile with -DWarpX_DIMS={_dims}"
            ) from e

        self.__version__ = self.libwarpx_so.__version__

        # Extend nanobind types in libwarpx_so (and pyAMReX) with pure Python
        from .extensions.MultiFab import register_warpx_MultiFab_extension
        from .extensions.MultiFabRegister import (
            register_warpx_MultiFabRegister_extension,
        )
        from .extensions.MultiParticleContainer import (
            register_warpx_MultiParticleContainer_extension,
        )
        from .extensions.WarpXParticleContainer import (
            register_warpx_WarpXParticleContainer_extension,
        )

        register_warpx_MultiFab_extension(self.amr)
        register_warpx_MultiFabRegister_extension(self.libwarpx_so)
        register_warpx_MultiParticleContainer_extension(self.libwarpx_so)
        register_warpx_WarpXParticleContainer_extension(self.libwarpx_so)

    def amrex_init(self, argv, mpi_comm=None):
        if mpi_comm is None:  # or MPI is None:
            self.libwarpx_so.amrex_init(argv)
        else:
            raise Exception("mpi_comm argument not yet supported")

    def initialize(self, argv=None, mpi_comm=None):
        """
        Initialize WarpX and AMReX. Must be called before doing anything else.
        """
        if argv is None:
            argv = sys.argv
        self.amrex_init(argv, mpi_comm)
        self.warpx = self.libwarpx_so.get_instance()
        self.warpx.initialize_data()
        self.libwarpx_so.execute_python_callback("afterinit")
        self.libwarpx_so.execute_python_callback("particleloader")

        self.initialized = True

    def finalize(self, finalize_mpi=1):
        """
        Call finalize for WarpX and AMReX. Registered to run at program exit.
        """
        # TODO: simplify, part of pyAMReX already
        if self.initialized:
            self.initialized = False
            del self.warpx
            # Destroy the C++ WarpX singleton (and everything it owns) before
            # tearing down AMReX, so that its MultiFabs are freed while the
            # Arena that allocated them still exists.
            self.libwarpx_so.finalize()
            self.libwarpx_so.amrex_finalize()

        # Callbacks can be installed without initializing WarpX, e.g. already
        # when constructing PICMI objects. Unregister them independently of
        # self.initialized, otherwise they leak into the next simulation in
        # this process. If the module was never imported, no callback can be
        # installed and there is nothing to clear - this also avoids an import
        # while the interpreter shuts down (atexit).
        callbacks = sys.modules.get("pywarpx.callbacks")
        if callbacks is not None:
            callbacks.clear_all()


libwarpx = LibWarpX()
