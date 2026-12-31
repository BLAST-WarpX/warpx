/* Copyright 2026 The WarpX Community
 *
 * Authors: Remi Lehe
 * License: BSD-3-Clause-LBNL
 */
#include "Python/pyWarpX.H"

#include <FieldSolver/ImplicitSolvers/ImplicitSolver.H>

#include <ablastr/fields/MultiFabRegister.H>

#include <memory>


void init_ImplicitSolver (nb::module_& m)
{
    // The implicit solver is owned by WarpX (WarpX::m_implicit_solver) and is
    // destroyed with it in WarpX::Finalize, so the Python object must never
    // delete it: only return it with a reference policy.
    nb::class_<ImplicitSolver>(m, "ImplicitSolver")
        .def("finish_mass_matrices_deposit", &ImplicitSolver::FinishMassMatricesDeposition,
            R"pbdoc(Fill the second half of the symmetric diagonal mass matrices)pbdoc"
        )
        .def("apply_mass_matrices", &ImplicitSolver::ApplyMassMatrices,
            nb::arg("out"), nb::arg("in"),
            nb::arg("in_ref") = nb::none(),
            nb::arg("baseline") = nb::none(),
            nb::arg("scale") = 1.0,
            nb::arg("zero_out_first") = false,
            R"pbdoc(Apply the mass matrices to a vector field)pbdoc"
        )
    ;
}
