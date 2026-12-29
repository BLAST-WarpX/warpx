/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "LatticeElementFinder.H"

#include "AcceleratorLattice.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/WarpXConst.H"
#include "WarpX.H"

#include <AMReX_REAL.H>

#include <cmath>

using namespace amrex::literals;

LatticeElementFinder::LatticeElementFinder (WarpXParIter const& a_pti, int const a_offset,
                                            AcceleratorLattice const& accelerator_lattice,
                                            amrex::Real const time,
                                            amrex::Real const push_t_start, amrex::Real const push_t_end)
    : m_initialized(true),
      m_push_t_start(push_t_start),
      m_push_t_end(push_t_end),
      m_gamma_boost(WarpX::gamma_boost),
      m_uz_boost(std::sqrt(WarpX::gamma_boost*WarpX::gamma_boost - 1._prt)*PhysConst::c),
      m_time(time),
      m_get_position(a_pti, a_offset),
      d_quad(accelerator_lattice.m_quad.device_view()),
      d_plasmalens(accelerator_lattice.m_plasmalens.device_view()),
      d_sol(accelerator_lattice.m_sol.device_view())
{
    const auto& attribs = a_pti.GetAttribs();
    m_ux = attribs[PIdx::ux].dataPtr() + a_offset;
    m_uy = attribs[PIdx::uy].dataPtr() + a_offset;
    m_uz = attribs[PIdx::uz].dataPtr() + a_offset;
}
