/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#ifndef WARPX_PARSERIF_H_
#define WARPX_PARSERIF_H_

#include <AMReX_Config.H>

#ifdef AMREX_USE_EB

#include <AMReX_Array.H>
#include <AMReX_EB2_IF_Base.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Parser.H>
#include <AMReX_REAL.H>

/** Implicit function for amrex::EB2::makeShop, defined by a parser expression of (x,y,z).
 *
 * In 2D, the expression is evaluated at y = 0.
 */
class ParserIF
    : public amrex::GPUable
{
public:
    explicit
    ParserIF (const amrex::ParserExecutor<3>& a_parser)
        : m_parser(a_parser)
        {}

    ParserIF (const ParserIF& rhs) noexcept = default;
    ParserIF (ParserIF&& rhs) noexcept = default;
    ParserIF& operator= (const ParserIF& rhs) = delete;
    ParserIF& operator= (ParserIF&& rhs) = delete;

    ~ParserIF() = default;

    AMREX_GPU_HOST_DEVICE inline
    amrex::Real operator() (AMREX_D_DECL(amrex::Real x, amrex::Real y,
                                         amrex::Real z)) const noexcept {
#if defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
        return m_parser(x,amrex::Real(0.0),y);
#elif defined(WARPX_DIM_1D_Z)
        return m_parser(amrex::Real(0.0),amrex::Real(0.0),x);
#else
        return m_parser(x,y,z);
#endif
    }

    inline amrex::Real operator() (const amrex::RealArray& p) const noexcept {
        return this->operator()(AMREX_D_DECL(p[0],p[1],p[2]));
    }

private:
    amrex::ParserExecutor<3> m_parser; //! function parser with three arguments (x,y,z)
};

#endif // AMREX_USE_EB

#endif // WARPX_PARSERIF_H_
