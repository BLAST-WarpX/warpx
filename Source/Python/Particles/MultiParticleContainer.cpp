/* Copyright 2021-2022 The WarpX Community
 *
 * Authors: Axel Huebl, Remi Lehe
 * License: BSD-3-Clause-LBNL
 */

#include "Python/pyWarpX.H"

#include <Fields.H>
#include <Particles/MultiParticleContainer.H>
#include <Utils/WarpXAlgorithmSelection.H>
#include <WarpX.H>

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>


void init_MultiParticleContainer (py::module& m)
{
    py::class_<MultiParticleContainer>(m, "MultiParticleContainer")
        .def("get",
            &MultiParticleContainer::GetParticleContainerFromName,
            py::arg("name"),
            py::return_value_policy::reference_internal
        )

        .def("set_plasma_lens_strength",
             [](MultiParticleContainer& mpc, int i_lens, amrex::Real strength_E, amrex::Real strength_B) {
                 mpc.h_repeated_plasma_lens_strengths_E.at(i_lens) = strength_E;
                 mpc.h_repeated_plasma_lens_strengths_B.at(i_lens) = strength_B;
                 amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                                       mpc.h_repeated_plasma_lens_strengths_E.begin(), mpc.h_repeated_plasma_lens_strengths_E.end(),
                                       mpc.d_repeated_plasma_lens_strengths_E.begin());
                 amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                                       mpc.h_repeated_plasma_lens_strengths_B.begin(), mpc.h_repeated_plasma_lens_strengths_B.end(),
                                       mpc.d_repeated_plasma_lens_strengths_B.begin());
                 amrex::Gpu::synchronize();
             },
             py::arg("i_lens"), py::arg("strength_E"), py::arg("strength_B"),
             R"pbdoc(Set the strength of the `i_lens`-th lens
Parameters
----------
i_lens: int
  Index of the lens to be modified
strength_E, strength_B: floats
  The electric and magnetic focusing strength of the lens)pbdoc"
        )

        .def("get_charge_density",
            [](MultiParticleContainer& mpc, int lev, bool local, bool finalize) {
                return mpc.GetChargeDensityOnLevel(lev, local, finalize);
            },
            py::arg("lev"), py::arg("local"), py::arg("finalize") = true
        )

        .def("deposit_current",
            [](MultiParticleContainer& mpc, amrex::Real dt, amrex::Real relative_time)
            {
                using ablastr::fields::Direction;
                using warpx::fields::FieldType;

                auto& warpx = WarpX::GetInstance();
                const int finest_level = warpx.finestLevel();
                auto const current_fp = warpx.m_fields.get_mr_levels_alldirs(
                    FieldType::current_fp, finest_level);

                // All particles deposit to current_fp here, so the deposition buffers
                // must be empty when SyncCurrent adds them to the coarser level.
                for (int lev = 1; lev <= finest_level; ++lev) {
                    for (int idim = 0; idim < 3; ++idim) {
                        if (warpx.m_fields.has(FieldType::current_buf, Direction{idim}, lev)) {
                            warpx.m_fields.get(FieldType::current_buf, Direction{idim}, lev)->setVal(0.0);
                        }
                    }
                }

                // Zeroes current_fp, then adds the deposits of all species
                mpc.DepositCurrent(current_fp, dt, relative_time);
                // Sum guard cells and transfer between levels once, after all species
                // have deposited: summing after each species would double-count the
                // guard-cell values.
                warpx.SyncCurrent("current_fp");
                warpx.FinalizeJ();
            },
            py::arg("dt"), py::arg("relative_time"),
            R"pbdoc(Deposit the current density of all species into ``current_fp`` on all levels.

The previous values of ``current_fp`` are overwritten. As in a regular time step,
guard cells are summed, the filter is applied (if enabled), contributions are
transferred between mesh refinement levels, and boundary conditions are applied.
In cylindrical and spherical geometries, the current deposited at negative radius
is folded and the inverse radial volume scaling is applied, so that the result is
a physical current density.

This is useful when the current density is not otherwise deposited, e.g., with
the electrostatic solver.

Parameters
----------
dt: float
  Time step, used by the deposition algorithm
relative_time: float
  Time at which to deposit J, relative to the time of the current positions of the particles,
  e.g., ``-0.5*dt`` after a step, when positions are at step n+1 and momenta at n+1/2.
  Note that with ``warpx.synchronize_velocity_for_diagnostics = 1`` (the default), the momenta
  are also at n+1 in the ``afterstep`` callback of diagnostic steps and of the last step
  of each ``step()`` call.)pbdoc"
        )

        .def("push_p",
            [](MultiParticleContainer& mpc, int lev, amrex::Real dt,
               amrex::MultiFab const& Ex, amrex::MultiFab const& Ey, amrex::MultiFab const& Ez,
               amrex::MultiFab const& Bx, amrex::MultiFab const& By, amrex::MultiFab const& Bz)
            {
                mpc.PushP(lev, dt, Ex, Ey, Ez, Bx, By, Bz, MomentumPushType::Full);
            },
            py::arg("lev"), py::arg("dt"),
            py::arg("Ex"), py::arg("Ey"), py::arg("Ez"),
            py::arg("Bx"), py::arg("By"), py::arg("Bz"),
            R"pbdoc(Push the momentum of the particles of all species by a full step)pbdoc"
        )
    ;
}
