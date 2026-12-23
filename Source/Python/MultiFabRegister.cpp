/* Copyright 2024 The WarpX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "Python/pyWarpX.H"

#include <ablastr/fields/MultiFabRegister.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <optional>
#include <string>
#include <variant>

void init_MultiFabRegister (py::module & m)
{
    using namespace ablastr::fields;

    py::class_<ablastr::fields::Direction> pyDirection(m, "Direction");
    pyDirection
        .def(py::init<int>())
        .def(py::init<std::string>())
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        .def_property_readonly_static("r", [](py::object /* self */) {
            return ablastr::fields::Direction::r;
        })
#endif
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        .def_property_readonly_static("theta", [](py::object /* self */) {
            return ablastr::fields::Direction::theta;
        })
#endif

#if defined(WARPX_DIM_RSPHERE)
        .def_property_readonly_static("phi", [](py::object /* self */) {
            return ablastr::fields::Direction::phi;
        })
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
        .def_property_readonly_static("x", [](py::object /* self */) {
            return ablastr::fields::Direction::x;
        })
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
        .def_property_readonly_static("y", [](py::object /* self */) {
            return ablastr::fields::Direction::y;
        })
#endif
#if !defined(WARPX_DIM_RSPHERE)
        .def_property_readonly_static("z", [](py::object /* self */) {
            return ablastr::fields::Direction::z;
        })
#endif
    ;
    py::implicitly_convertible<std::string, ablastr::fields::Direction>();

    // A vector field on all MR levels: one entry per level, each holding the
    // three MultiFabs of the field.
    py::class_<ablastr::fields::MultiLevelVectorField>(m, "MultiLevelVectorField");

    // A registered field: a MultiFab or an iMultiFab, depending on how it was registered
    using AnyField = std::variant<amrex::MultiFab *, amrex::iMultiFab *>;

    py::class_<ablastr::fields::MultiFabRegister>(m, "MultiFabRegister")

        .def("alloc_init",
             py::overload_cast<
                 std::string,
                 int,
                 amrex::BoxArray const &,
                 amrex::DistributionMapping const &,
                 int,
                 amrex::IntVect const &,
                 std::optional<const amrex::Real>,
                 bool,
                 bool,
                 bool
             >(&MultiFabRegister::alloc_init<std::string>),
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("level"),
             py::arg("ba"),
             py::arg("dm"),
             py::arg("ncomp"),
             py::arg("ngrow"),
             py::arg("initial_value"),
             py::arg("redistribute"),
             py::arg("redistribute_on_remake"),
             py::arg("checkpoint_restart") = false
        )

        .def("alloc_init",
             py::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int,
                 amrex::BoxArray const &,
                 amrex::DistributionMapping const &,
                 int,
                 amrex::IntVect const &,
                 std::optional<const amrex::Real>,
                 bool,
                 bool,
                 bool
             >(&MultiFabRegister::alloc_init<std::string>),
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("dir"),
             py::arg("level"),
             py::arg("ba"),
             py::arg("dm"),
             py::arg("ncomp"),
             py::arg("ngrow"),
             py::arg("initial_value"),
             py::arg("redistribute"),
             py::arg("redistribute_on_remake"),
             py::arg("checkpoint_restart") = false
        )

        .def("ialloc_init",
             py::overload_cast<
                 std::string,
                 int,
                 amrex::BoxArray const &,
                 amrex::DistributionMapping const &,
                 int,
                 amrex::IntVect const &,
                 std::optional<const int>,
                 bool,
                 bool,
                 bool
             >(&MultiFabRegister::ialloc_init<std::string>),
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("level"),
             py::arg("ba"),
             py::arg("dm"),
             py::arg("ncomp"),
             py::arg("ngrow"),
             py::arg("initial_value"),
             py::arg("redistribute"),
             py::arg("redistribute_on_remake"),
             py::arg("checkpoint_restart") = false
        )

        .def("ialloc_init",
             py::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int,
                 amrex::BoxArray const &,
                 amrex::DistributionMapping const &,
                 int,
                 amrex::IntVect const &,
                 std::optional<const int>,
                 bool,
                 bool,
                 bool
             >(&MultiFabRegister::ialloc_init<std::string>),
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("dir"),
             py::arg("level"),
             py::arg("ba"),
             py::arg("dm"),
             py::arg("ncomp"),
             py::arg("ngrow"),
             py::arg("initial_value"),
             py::arg("redistribute"),
             py::arg("redistribute_on_remake"),
             py::arg("checkpoint_restart") = false
        )

        .def("alias_init",
             py::overload_cast<
                 std::string,
                 std::string,
                 int,
                 std::optional<const amrex::Real>
             >(&MultiFabRegister::alias_init<std::string, std::string>),
             py::return_value_policy::reference_internal,
             py::arg("new_name"),
             py::arg("alias_name"),
             py::arg("level"),
             py::arg("initial_value")
        )

        .def("alias_init",
             py::overload_cast<
                 std::string,
                 std::string,
                 ablastr::fields::Direction,
                 int,
                 std::optional<const amrex::Real>
             >(&MultiFabRegister::alias_init<std::string, std::string>),
             py::return_value_policy::reference_internal,
             py::arg("new_name"),
             py::arg("alias_name"),
             py::arg("dir"),
             py::arg("level"),
             py::arg("initial_value")
        )

        .def("ialias_init",
             py::overload_cast<
                 std::string,
                 std::string,
                 int,
                 std::optional<const int>
             >(&MultiFabRegister::ialias_init<std::string, std::string>),
             py::return_value_policy::reference_internal,
             py::arg("new_name"),
             py::arg("alias_name"),
             py::arg("level"),
             py::arg("initial_value")
        )

        .def("ialias_init",
             py::overload_cast<
                 std::string,
                 std::string,
                 ablastr::fields::Direction,
                 int,
                 std::optional<const int>
             >(&MultiFabRegister::ialias_init<std::string, std::string>),
             py::return_value_policy::reference_internal,
             py::arg("new_name"),
             py::arg("alias_name"),
             py::arg("dir"),
             py::arg("level"),
             py::arg("initial_value")
        )

        .def("is_imultifab",
             py::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::is_imultifab<std::string>, py::const_),
             py::arg("name"),
             py::arg("level"),
             "Whether a registered field is an iMultiFab (otherwise it is a MultiFab)"
        )

        .def("is_imultifab",
             py::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::is_imultifab<std::string>, py::const_),
             py::arg("name"),
             py::arg("dir"),
             py::arg("level"),
             "Whether a registered field is an iMultiFab (otherwise it is a MultiFab)"
        )

        .def("has",
             py::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::has<std::string>, py::const_),
             py::arg("name"),
             py::arg("level")
        )

        .def("has",
             py::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::has<std::string>, py::const_),
             py::arg("name"),
             py::arg("dir"),
             py::arg("level")
        )

        // return the field as MultiFab or iMultiFab, the type it was registered with
        .def("_get",
             [](MultiFabRegister & self, std::string const & name, int level) -> AnyField {
                 if (self.has(name, level) && self.is_imultifab(name, level)) {
                     return self.iget(name, level);
                 }
                 // throws a runtime error if the field does not exist
                 return self.get(name, level);
             },
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("level")
        )

        .def("_get",
             [](MultiFabRegister & self, std::string const & name, ablastr::fields::Direction dir, int level) -> AnyField {
                 if (self.has(name, dir, level) && self.is_imultifab(name, dir, level)) {
                     return self.iget(name, dir, level);
                 }
                 // throws a runtime error if the field does not exist
                 return self.get(name, dir, level);
             },
             py::return_value_policy::reference_internal,
             py::arg("name"),
             py::arg("dir"),
             py::arg("level")
        )

        .def("mr_levels_alldirs",
             py::overload_cast<
                 std::string,
                 int,
                 bool
             >(&MultiFabRegister::get_mr_levels_alldirs<std::string>),
             py::arg("name"),
             py::arg("finest_level"),
             py::arg("skip_level_0") = false
        )

        .def("list",
             &MultiFabRegister::list,
             "List the internal names of all registered fields"
        )

        .def("erase",
             py::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::erase<std::string>),
             py::arg("name"),
             py::arg("level")
        )

        .def("erase",
             py::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::erase<std::string>),
             py::arg("name"),
             py::arg("dir"),
             py::arg("level")
        )
    ;
}
