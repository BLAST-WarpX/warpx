/* Copyright 2021-2022 The WarpX Community
 *
 * Authors: Axel Huebl, Remi Lehe
 * License: BSD-3-Clause-LBNL
 */

#include "Python/pyWarpX.H"

#include <Particles/WarpXParticleContainer.H>
#include <WarpX.H>


void init_WarpXParIter (nb::module_& m)
{
    nb::class_<
        WarpXParIter, amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>
    >(m, "WarpXParIter")
        .def(nb::init<amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>::ContainerType&, int>(),
            nb::arg("particle_container"), nb::arg("level"))
        .def(nb::init<amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>::ContainerType&, int, amrex::MFItInfo&>(),
            nb::arg("particle_container"), nb::arg("level"),
            nb::arg("info"))
    ;
}

void init_WarpXParticleContainer (nb::module_& m)
{
    nb::class_<
        WarpXParticleContainer,
        amrex::ParticleContainerPureSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>
    > wpc (m, "WarpXParticleContainer");
    wpc
        .def("add_n_particles",
            [](WarpXParticleContainer& pc, int lev,
                int n, ArrayLike<double> const & x,
                ArrayLike<double> const & y,
                ArrayLike<double> const & z,
                ArrayLike<double> const & ux,
                ArrayLike<double> const & uy,
                ArrayLike<double> const & uz,
                const int nattr_real, ArrayLike<double> const & attr_real,
                const int nattr_int, ArrayLike<int> const & attr_int,
                int uniqueparticles, int id
            ) {
                amrex::Vector<amrex::ParticleReal> xp(x.data(), x.data() + n);
                amrex::Vector<amrex::ParticleReal> yp(y.data(), y.data() + n);
                amrex::Vector<amrex::ParticleReal> zp(z.data(), z.data() + n);
                amrex::Vector<amrex::ParticleReal> uxp(ux.data(), ux.data() + n);
                amrex::Vector<amrex::ParticleReal> uyp(uy.data(), uy.data() + n);
                amrex::Vector<amrex::ParticleReal> uzp(uz.data(), uz.data() + n);

                // create 2d arrays of real and in attributes
                amrex::Vector<amrex::Vector<amrex::ParticleReal>> attr;
                const double *attr_data = attr_real.data();
                for (int ii=0; ii<nattr_real; ii++) {
                    amrex::Vector<amrex::ParticleReal> attr_ii(n);
                    for (int jj=0; jj<n; jj++) {
                        attr_ii[jj] = attr_data[ii + jj*nattr_real];
                    }
                    attr.push_back(attr_ii);
                }

                amrex::Vector<amrex::Vector<int>> iattr;
                const int *iattr_data = attr_int.data();
                for (int ii=0; ii<nattr_int; ii++) {
                    amrex::Vector<int> attr_ii(n);
                    for (int jj=0; jj<n; jj++) {
                        attr_ii[jj] = iattr_data[ii + jj*nattr_int];
                    }
                    iattr.push_back(attr_ii);
                }

                pc.AddNParticles(
                    lev, n, xp, yp, zp, uxp, uyp, uzp, nattr_real, attr,
                    nattr_int, iattr, uniqueparticles, id
                );
            },
            nb::arg("lev"), nb::arg("n"),
            nb::arg("x"), nb::arg("y"), nb::arg("z"),
            nb::arg("ux"), nb::arg("uy"), nb::arg("uz"),
            nb::arg("nattr_real"), nb::arg("attr_real"),
            nb::arg("nattr_int"), nb::arg("attr_int"),
            nb::arg("uniqueparticles"), nb::arg("id")=-1
        )
        .def("get_comp_index",  // deprecated: use pyAMReX get_real_comp_index
            [](WarpXParticleContainer& pc, std::string comp_name)
            {
                nb::print("get_comp_index is deprecated. Use get_real_comp_index instead.");
                return pc.GetRealCompIndex(comp_name);
            },
            nb::arg("comp_name")
        )
        .def("get_icomp_index",  // deprecated: use pyAMReX get_int_comp_index
            [](WarpXParticleContainer& pc, std::string comp_name)
            {
                nb::print("get_icomp_index is deprecated. Use get_int_comp_index instead.");
                return pc.GetIntCompIndex(comp_name);
            },
            nb::arg("comp_name")
        )
        .def("sum_particle_weight",
            &WarpXParticleContainer::sumParticleWeight,
            nb::arg("local")
        )
        .def("sum_particle_charge",
            &WarpXParticleContainer::sumParticleCharge,
            nb::arg("local")
        )
        .def("sum_particle_energy",
            &WarpXParticleContainer::sumParticleEnergy,
            nb::arg("local")
        )
        .def("deposit_charge",
            [](WarpXParticleContainer& pc,
            amrex::MultiFab* rho, const int lev)
            {
                for (WarpXParIter pti(pc, lev); pti.isValid(); ++pti)
                {
                    const long np = pti.numParticles();
                    auto& wp = pti.GetAttribs(PIdx::w);
                    int* ion_lev = nullptr;
                    if (pc.DoFieldIonization()) {
                        ion_lev = pti.GetiAttribs("ionizationLevel").dataPtr();
                    }
                    pc.DepositCharge(pti, wp, ion_lev, rho, 0, 0, np, 0, lev, lev);
                }
            },
            nb::arg("rho"), nb::arg("lev"),
            R"pbdoc(Deposit the raw particle charge into ``rho`` (adding to its current values).

This does not sum guard cells or apply boundary conditions (see ``sync_rho``).
In cylindrical and spherical geometries, it also does not apply the inverse
radial volume scaling: the result is the charge density multiplied by the
radial volume factor, not a physical charge density.

Parameters
----------
rho: MultiFab
  Field in which to deposit the charge
lev: int
  Mesh refinement level for deposition)pbdoc"
        )
        .def("get_charge_density",
            [](WarpXParticleContainer& pc, int lev, bool local, bool finalize)
            {
                return pc.GetChargeDensityOnLevel(lev, local, finalize);
            },
            nb::arg("lev"), nb::arg("local"), nb::arg("finalize") = true,
            R"pbdoc(Deposit the charge density of this species into a new MultiFab on level ``lev``.

No filter is applied, and contributions from other mesh refinement levels are not included.

Parameters
----------
lev: int
  Mesh refinement level for deposition
local: bool
  If False, sum the guard cells into the valid cells.
  If True, keep the local deposits (requires ``finalize=False``).
finalize: bool
  If True, apply boundary conditions and, in cylindrical and spherical geometries,
  fold the charge deposited at negative radius and apply the inverse radial volume
  scaling, so that the result is a physical charge density.

Returns
-------
MultiFab
  The deposited charge density)pbdoc"
        )
        .def("deposit_current",
            [](WarpXParticleContainer& pc, std::string mf_name, int lev, double dt, double relative_time)
            {
                pc.DepositCurrentOnLevel(mf_name, lev, dt, relative_time);
                auto& warpx = WarpX::GetInstance();
                auto const current = warpx.m_fields.get_alldirs(mf_name, lev);
                // Apply boundary conditions to current, then apply volume scaling
                warpx.FinalizeJOnLevel(lev, current[0], current[1], current[2], PatchType::fine);
            },
            nb::arg("mf_name"), nb::arg("lev"), nb::arg("dt"), nb::arg("relative_time"),
            R"pbdoc(Deposit current density, sum guard values, and apply boundary conditions.
In cylindrical and spherical geometries, also fold the current deposited at negative
radius and apply the inverse radial volume scaling, so that the result on level ``lev``
is a physical current density.

The guard cells keep their values after being summed, so calling this again on the
same field (e.g., for another species) double-counts current near box boundaries.
To deposit the current of all species, use ``MultiParticleContainer.deposit_current``.

Parameters
----------
mf_name: string
  Name of the vector field in which to deposit current density
lev: int
  Mesh refinement level for deposition
dt: float
  Time step for particle level
relative_time: float
  Time at which to deposit J, relative to the time of the current positions of the particles)pbdoc"
        )
        .def("get_number_density",
            [](WarpXParticleContainer& pc, int lev)
            {
                return pc.GetNumberDensity(lev);
            },
            nb::arg("lev")
        )
        .def("set_do_not_push",
            [](WarpXParticleContainer& pc, bool flag) { pc.setDoNotPush(flag); },
            nb::arg("flag")
        )
        .def("set_do_not_gather",
            [](WarpXParticleContainer& pc, int flag) { pc.setDoNotGather(flag); },
            nb::arg("flag")
        )
        .def("set_do_not_deposit",
            [](WarpXParticleContainer& pc, int flag) { pc.setDoNotDeposit(flag); },
            nb::arg("flag")
        )
    ;
}
