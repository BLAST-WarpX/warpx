/* Copyright 2021-2023 The WarpX Community
 *
 * Authors: Axel Huebl, Remi Lehe, Roelof Groenewald
 * License: BSD-3-Clause-LBNL
 */

#include "Python/pyWarpX.H"

#include <Particles/ParticleBoundaryBuffer.H>

namespace warpx {
    class BoundaryBufferParIter
        : public amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>
    {
    public:
        using amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>::ParIterSoA;

        BoundaryBufferParIter(ContainerType& pc, int level) :
            amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>(pc, level) {}
    };
}

void init_BoundaryBufferParIter (nb::module_& m)
{
    nb::class_<
        warpx::BoundaryBufferParIter,
        amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>
    >(m, "BoundaryBufferParIter")
        .def(nb::init<amrex::ParIterSoA<PIdx::nattribs, 0, amrex::PolymorphicArenaAllocator>::ContainerType&, int>(),
            nb::arg("particle_container"), nb::arg("level")
        )
    ;
}

void init_ParticleBoundaryBuffer (nb::module_& m)
{
    nb::class_<ParticleBoundaryBuffer>(m, "ParticleBoundaryBuffer")
        .def(nb::init<>())
        .def("clear_particles",
            [](ParticleBoundaryBuffer& pbb) { pbb.clearParticles(); }
        )
        .def("get_particle_container",
            [](ParticleBoundaryBuffer& pbb,
            const std::string species_name, int boundary) {
                return &pbb.getParticleBuffer(species_name, boundary);
            },
            nb::arg("species_name"), nb::arg("boundary"),
            nb::rv_policy::reference_internal
        )
        .def("get_num_particles_in_container",
            [](ParticleBoundaryBuffer& pbb,
            const std::string species_name, int boundary, bool local)
            {
                return pbb.getNumParticlesInContainer(species_name, boundary, local);
            },
            nb::arg("species_name"), nb::arg("boundary"), nb::arg("local")=true
        )
    ;
}
