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

void init_MultiFabRegister (nb::module_ & m)
{
    using namespace ablastr::fields;

    nb::class_<ablastr::fields::Direction> pyDirection(m, "Direction");
    pyDirection
        .def(nb::init<int>())
        .def(nb::init_implicit<std::string>())
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        .def_prop_ro_static("r", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::r;
        })
#endif
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        .def_prop_ro_static("theta", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::theta;
        })
#endif

#if defined(WARPX_DIM_RSPHERE)
        .def_prop_ro_static("phi", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::phi;
        })
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
        .def_prop_ro_static("x", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::x;
        })
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
        .def_prop_ro_static("y", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::y;
        })
#endif
#if !defined(WARPX_DIM_RSPHERE)
        .def_prop_ro_static("z", [](nb::handle /* cls */) {
            return ablastr::fields::Direction::z;
        })
#endif
    ;

    // A vector field on all MR levels: one entry per level, each holding the
    // three MultiFabs of the field.
    nb::class_<ablastr::fields::MultiLevelVectorField>(m, "MultiLevelVectorField");

    nb::class_<ablastr::fields::MultiFabRegister>(m, "MultiFabRegister")

        .def("alloc_init",
             nb::overload_cast<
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
             nb::rv_policy::reference_internal,
             nb::arg("name"),
             nb::arg("level"),
             nb::arg("ba"),
             nb::arg("dm"),
             nb::arg("ncomp"),
             nb::arg("ngrow"),
             nb::arg("initial_value"),
             nb::arg("redistribute"),
             nb::arg("redistribute_on_remake"),
             nb::arg("checkpoint_restart") = false
        )

        .def("alloc_init",
             nb::overload_cast<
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
             nb::rv_policy::reference_internal,
             nb::arg("name"),
             nb::arg("dir"),
             nb::arg("level"),
             nb::arg("ba"),
             nb::arg("dm"),
             nb::arg("ncomp"),
             nb::arg("ngrow"),
             nb::arg("initial_value"),
             nb::arg("redistribute"),
             nb::arg("redistribute_on_remake"),
             nb::arg("checkpoint_restart") = false
        )

        .def("alias_init",
             nb::overload_cast<
                 std::string,
                 std::string,
                 int,
                 std::optional<const amrex::Real>
             >(&MultiFabRegister::alias_init<std::string, std::string>),
             nb::rv_policy::reference_internal,
             nb::arg("new_name"),
             nb::arg("alias_name"),
             nb::arg("level"),
             nb::arg("initial_value")
        )

        .def("alias_init",
             nb::overload_cast<
                 std::string,
                 std::string,
                 ablastr::fields::Direction,
                 int,
                 std::optional<const amrex::Real>
             >(&MultiFabRegister::alias_init<std::string, std::string>),
             nb::rv_policy::reference_internal,
             nb::arg("new_name"),
             nb::arg("alias_name"),
             nb::arg("dir"),
             nb::arg("level"),
             nb::arg("initial_value")
        )

        .def("has",
             nb::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::has<std::string>, nb::const_),
             nb::arg("name"),
             nb::arg("level")
        )

        .def("has",
             nb::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::has<std::string>, nb::const_),
             nb::arg("name"),
             nb::arg("dir"),
             nb::arg("level")
        )

        .def("_get",
             nb::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::get<std::string>),
             nb::rv_policy::reference_internal,
             nb::arg("name"),
             nb::arg("level")
        )

        .def("_get",
             nb::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::get<std::string>),
             nb::rv_policy::reference_internal,
             nb::arg("name"),
             nb::arg("dir"),
             nb::arg("level")
        )

        .def("mr_levels_alldirs",
             nb::overload_cast<
                 std::string,
                 int,
                 bool
             >(&MultiFabRegister::get_mr_levels_alldirs<std::string>),
             nb::arg("name"),
             nb::arg("finest_level"),
             nb::arg("skip_level_0") = false
        )

        .def("list",
             &MultiFabRegister::list,
             "List the internal names of all registered fields"
        )

        .def("erase",
             nb::overload_cast<
                 std::string,
                 int
             >(&MultiFabRegister::erase<std::string>),
             nb::arg("name"),
             nb::arg("level")
        )

        .def("erase",
             nb::overload_cast<
                 std::string,
                 ablastr::fields::Direction,
                 int
             >(&MultiFabRegister::erase<std::string>),
             nb::arg("name"),
             nb::arg("dir"),
             nb::arg("level")
        )
    ;
}
