/* Copyright 2023-2024 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (TAE Technologies)
 *          S. Eric Clark (Helion Energy)
 *          Prabhat Kumar (Helion Energy)
 *
 * License: BSD-3-Clause-LBNL
 */

#include "FiniteDifferenceSolver.H"

#include "EmbeddedBoundary/Enabled.H"
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
#   include "FiniteDifferenceAlgorithms/CylindricalYeeAlgorithm.H"
#elif defined(WARPX_DIM_RSPHERE)
#   include "FiniteDifferenceAlgorithms/SphericalYeeAlgorithm.H"
#else
#   include "FiniteDifferenceAlgorithms/CartesianYeeAlgorithm.H"
#   include "FiniteDifferenceAlgorithms/CartesianNodalAlgorithm.H"
#endif
#include "HybridPICModel/HybridPICModel.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <ablastr/coarsen/sample.H>
#include <ablastr/utils/Communication.H>

#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_Extension.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_IndexType.H>
#include <AMReX_IntVect.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>

using namespace amrex;
using warpx::fields::FieldType;

#if !defined(WARPX_DIM_RZ) && !defined(WARPX_DIM_RCYLINDER) && !defined(WARPX_DIM_RSPHERE)
namespace
{
    /** Endpoint-min nodal decision density for vacuum_seam_switch_mode =
     *  "node": the minimum nodal rho over the staggered component's edge
     *  endpoints (the same nodes the legacy edge average reads).
     *  Vacuum-favoring: the unguarded Hall branch runs only where every
     *  endpoint is above the floor. */
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real NodalSwitchRho (
        amrex::Array4<amrex::Real const> const& rho,
        amrex::GpuArray<int,3> const& stag,
        int i, int j, int k)
    {
        const int ni = (stag[0] == 0) ? 2 : 1;
        const int nj = (stag[1] == 0) ? 2 : 1;
        const int nk = (stag[2] == 0) ? 2 : 1;
        amrex::Real r = rho(i, j, k);
        for (int kk = 0; kk < nk; ++kk) {
        for (int jj = 0; jj < nj; ++jj) {
        for (int ii = 0; ii < ni; ++ii) {
            r = amrex::min(r, rho(i+ii, j+jj, k+kk));
        }}}
        return r;
    }

    /** Adjacent-cell decision density for vacuum_seam_switch_mode = "cell":
     *  the minimum over the component's adjacent cells of the node-averaged
     *  rho -- one piecewise-constant-per-cell decision for all three E
     *  components, reflection- and C4-equivariant, vacuum-favoring like
     *  "node". */
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real CellSwitchRho (
        amrex::Array4<amrex::Real const> const& rho,
        amrex::GpuArray<int,3> const& stag,
        int i, int j, int k)
    {
        using namespace amrex::literals;
        int off_lo[3] = {0, 0, 0};
        int span[3] = {1, 1, 1};
        int const ic[3] = {i, j, k};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            off_lo[d] = (stag[d] == 1) ? -1 : 0;
            span[d] = 2;
        }
        // Running minimum over the adjacent cells: max() is the identity
        // element for min (no cell average can exceed it), not an overflow
        // guard. The outer loops visit every cell that touches this E
        // component (two per direction where the component is nodal, one
        // where it is cell-centered); the inner loops form each cell's
        // node-averaged rho (sum/cnt, cnt = 2^AMREX_SPACEDIM); the result is
        // the minimum of those cell averages -- vacuum-favoring.
        amrex::Real rho_cell_min = std::numeric_limits<amrex::Real>::max();
        for (int ok = off_lo[2]; ok <= 0; ++ok) {
        for (int oj = off_lo[1]; oj <= 0; ++oj) {
        for (int oi = off_lo[0]; oi <= 0; ++oi) {
            amrex::Real sum = 0.0_rt;
            int cnt = 0;
            for (int kk = 0; kk < span[2]; ++kk) {
            for (int jj = 0; jj < span[1]; ++jj) {
            for (int ii = 0; ii < span[0]; ++ii) {
                sum += rho(ic[0]+oi+ii, ic[1]+oj+jj, ic[2]+ok+kk);
                cnt += 1;
            }}}
            rho_cell_min = amrex::min(rho_cell_min, sum/static_cast<amrex::Real>(cnt));
        }}}
        return rho_cell_min;
    }

    /** Component of a nodal vector MultiFab that is normal to the domain
     *  boundaries in direction idim. */
    int NormalComponent (int idim)
    {
#if defined(WARPX_DIM_3D)
        return idim;
#elif defined(WARPX_DIM_XZ)
        return (idim == 0) ? 0 : 2;
#else
        amrex::ignore_unused(idim);
        return 2;
#endif
    }

    /** Whether the boundary on the given side (0 low, 1 high) of direction
     *  idim is a PEC boundary. */
    bool IsPEC (int idim, int side)
    {
        return (side == 0)
            ? WarpX::field_boundary_lo[idim] == FieldBoundaryType::PEC
            : WarpX::field_boundary_hi[idim] == FieldBoundaryType::PEC;
    }

    /** Number of distinct products c_d c_e of the components of a vector c in
     *  the simulated directions: the squares c_d^2 first, then c_d c_e for
     *  d < e. */
    constexpr int hall_filter_ncoef = AMREX_SPACEDIM * (AMREX_SPACEDIM + 1) / 2;

    /** Index of the product c_d c_e, d != e, in the list above. */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    constexpr int CrossProductIndex (int d, int e) noexcept
    {
        // (0, 1), (0, 2), (1, 2) follow the AMREX_SPACEDIM squares
        return AMREX_SPACEDIM + ((d < e) ? d : e) + ((d < e) ? e : d) - 1;
    }

    /** Nodes of the domain, as seen by the field-aligned Hall-term filter. */
    struct HallFilterDomain
    {
        // First and last node in each direction; the extreme int values in
        // periodic directions
        amrex::GpuArray<int, AMREX_SPACEDIM> lo, hi;
        // Whether the low (high) boundary of each direction is PEC
        amrex::GpuArray<int, AMREX_SPACEDIM> pec_lo, pec_hi;
        // Vector component normal to the boundaries of each direction
        amrex::GpuArray<int, AMREX_SPACEDIM> normal;

        /** Whether node p lies inside the domain or in the guard nodes of
         *  periodic directions. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool Contains (int const (&p)[3]) const noexcept
        {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (p[d] < lo[d] || p[d] > hi[d]) { return false; }
            }
            return true;
        }

        /** Whether node p and its neighbours, one node away in every
         *  direction, lie inside the domain. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool ContainsNeighbours (int const (&p)[3]) const noexcept
        {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (p[d] <= lo[d] || p[d] >= hi[d]) { return false; }
            }
            return true;
        }

        /** Whether the edge from node p, inside the domain, to p + e_d lies
         *  inside the domain. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool EdgeInside (int d, int const (&p)[3]) const noexcept
        {
            return lo[d] <= p[d] && p[d] < hi[d];
        }

        /** Whether the cell with lowest node a lies inside the domain. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool CellInside (int const (&a)[3]) const noexcept
        {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (a[d] < lo[d] || a[d] >= hi[d]) { return false; }
            }
            return true;
        }

        /** Zero the components of v tangential to a PEC boundary when node p
         *  lies on that boundary. */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void ZeroTangentialOnPEC (int const (&p)[3], amrex::Real (&v)[3]) const noexcept
        {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if ((pec_lo[d] && p[d] == lo[d]) || (pec_hi[d] && p[d] == hi[d])) {
                    for (int n = 0; n < 3; ++n) {
                        if (n != normal[d]) { v[n] = 0._rt; }
                    }
                }
            }
        }
    };

    HallFilterDomain MakeHallFilterDomain (amrex::Geometry const& geom)
    {
        HallFilterDomain dom{};
        amrex::Box const domain = amrex::convert(geom.Domain(), amrex::IntVect::TheNodeVector());
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            dom.normal[d] = NormalComponent(d);
            if (geom.isPeriodic(d)) {
                dom.lo[d] = std::numeric_limits<int>::lowest();
                dom.hi[d] = std::numeric_limits<int>::max();
                dom.pec_lo[d] = 0;
                dom.pec_hi[d] = 0;
            } else {
                dom.lo[d] = domain.smallEnd(d);
                dom.hi[d] = domain.bigEnd(d);
                dom.pec_lo[d] = IsPEC(d, 0) ? 1 : 0;
                dom.pec_hi[d] = IsPEC(d, 1) ? 1 : 0;
            }
        }
        return dom;
    }

    /** One pass of the field-aligned filter at node (i, j, k): out = (I + L/4) f
     *  for the NC components of f from fcomp on. L is a symmetric
     *  discretization of (c . grad)^2 in index units, with c the filter
     *  direction, |c| <= 1. The c_d^2 terms use two-point differences on the
     *  edges, the c_d c_e terms (d != e) the gradient at the cell centers.
     *  Since the cell gradient averages over every direction of the cell, the
     *  symbol of I + L/4 lies in [0, 1] for uniform c. wt holds the weights
     *  of the edges and cells, which include the factor 1/4 and are zero
     *  outside the domain (MakeFieldAlignedFilterWeights): component d is the
     *  edge from the node up in direction d, and component
     *  CrossProductIndex(d, e) the c_d c_e weight of the cell above the node.
     *  With interior, the node's neighbours must all lie inside the domain;
     *  otherwise, neighbours outside the domain, which only meet zero weights,
     *  are read as 0. */
    template <int NC, bool interior>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void FieldAlignedFilterAt (
        amrex::Array4<amrex::Real const> const& f, int fcomp,
        amrex::Array4<amrex::Real const> const& wt,
        HallFilterDomain const& dom, int i, int j, int k, amrex::Real (&out)[NC]) noexcept
    {
        // value of component n at the neighbour (i + a, j + b, k + c)
        auto value = [&] (int a, int b, int c, int n) -> amrex::Real {
            if constexpr (interior) {
                return f(i + a, j + b, k + c, fcomp + n);
            } else {
                int const q[3] = {i + a, j + b, k + c};
                return dom.Contains(q) ? f(i + a, j + b, k + c, fcomp + n) : 0._rt;
            }
        };
#if defined(WARPX_DIM_3D)
        // L is linear in f, with weights that do not depend on the component,
        // so the weights are first gathered into one coefficient per
        // neighbour: K[a][b][c] for the neighbour (i + a - 1, j + b - 1,
        // k + c - 1). Then out = f0 + sum_nb K_nb (f_nb - f0) for each
        // component, which leaves a uniform f exactly unchanged. This is
        // about 50 instead of 230 floating-point operations per component
        // and keeps fewer values in registers.
        amrex::Real K[3][3][3] = {};
        K[2][1][1] = wt(i, j, k, 0);
        K[0][1][1] = wt(i-1, j, k, 0);
        K[1][2][1] = wt(i, j, k, 1);
        K[1][0][1] = wt(i, j-1, k, 1);
        K[1][1][2] = wt(i, j, k, 2);
        K[1][1][0] = wt(i, j, k-1, 2);
        // The cell [a, a+1] x [b, b+1] x [c, c+1] (in neighbour offsets + 1)
        // contributes -(G_d^T w_de G_e + G_e^T w_de G_d) for each pair of
        // directions d != e, with G the cell gradients. With s_d = +1 (-1)
        // when the cell lies above (below) the node in direction d, that is
        // 2 s_d s_e w_de for the cell's nodes that differ from the node in
        // both d and e, -2 s_d s_e w_de for those that differ in neither,
        // and 0 for the others.
        AMREX_UNROLL_LOOP(8)
        for (int cell = 0; cell < 8; ++cell) {
            int const a = cell & 1, b = (cell >> 1) & 1, c = cell >> 2;
            amrex::Real const wxy = ((a == b) ? 2._rt : -2._rt) * wt(i-1+a, j-1+b, k-1+c, 3);
            amrex::Real const wxz = ((a == c) ? 2._rt : -2._rt) * wt(i-1+a, j-1+b, k-1+c, 4);
            amrex::Real const wyz = ((b == c) ? 2._rt : -2._rt) * wt(i-1+a, j-1+b, k-1+c, 5);
            // the neighbour offsets + 1 of the cell's nodes off the node
            int const x = 2 * a, y = 2 * b, z = 2 * c;
            K[x][1][1] -= wyz;
            K[1][y][1] -= wxz;
            K[1][1][z] -= wxy;
            K[x][y][1] += wxy;
            K[x][1][z] += wxz;
            K[1][y][z] += wyz;
            K[x][y][z] += wxy + wxz + wyz;
        }
        for (int n = 0; n < NC; ++n) {
            amrex::Real const v0 = value(0, 0, 0, n);
            amrex::Real L = 0._rt;
            AMREX_UNROLL_LOOP(27)
            for (int m = 0; m < 27; ++m) {
                int const a = m % 3, b = (m / 3) % 3, c = m / 9;
                if (m == 13) { continue; } // the node itself
                L += K[a][b][c] * (value(a-1, b-1, c-1, n) - v0);
            }
            out[n] = v0 + L;
        }
#elif defined(WARPX_DIM_XZ)
        amrex::ignore_unused(k);
        amrex::Real const wu0 = wt(i, j, 0, 0), wd0 = wt(i-1, j, 0, 0);
        amrex::Real const wu1 = wt(i, j, 0, 1), wd1 = wt(i, j-1, 0, 1);
        amrex::Real wxz[2][2];
        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) { wxz[a][b] = wt(i-1+a, j-1+b, 0, 2); }
        }
        for (int n = 0; n < NC; ++n) {
            amrex::Real v[3][3];
            for (int b = 0; b < 3; ++b) {
                for (int a = 0; a < 3; ++a) { v[a][b] = value(a-1, b-1, 0, n); }
            }
            amrex::Real dx[2][3], dz[3][2];
            for (int b = 0; b < 3; ++b) {
                for (int a = 0; a < 3; ++a) {
                    if (a < 2) { dx[a][b] = v[a+1][b] - v[a][b]; }
                    if (b < 2) { dz[a][b] = v[a][b+1] - v[a][b]; }
                }
            }
            amrex::Real L = wu0 * dx[1][1] - wd0 * dx[0][1] + wu1 * dz[1][1] - wd1 * dz[1][0];
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    amrex::Real const gx = dx[a][b] + dx[a][b+1];
                    amrex::Real const gz = dz[a][b] + dz[a+1][b];
                    amrex::Real const Fx = wxz[a][b] * gz;
                    amrex::Real const Fz = wxz[a][b] * gx;
                    L += (a ? Fx : -Fx) + (b ? Fz : -Fz);
                }
            }
            out[n] = v[1][1] + L;
        }
#else
        amrex::ignore_unused(j, k);
        amrex::Real const wu0 = wt(i, 0, 0, 0), wd0 = wt(i-1, 0, 0, 0);
        for (int n = 0; n < NC; ++n) {
            amrex::Real const vm = value(-1, 0, 0, n);
            amrex::Real const v0 = value(0, 0, 0, n);
            amrex::Real const vp = value(1, 0, 0, n);
            out[n] = v0 + wu0 * (vp - v0) - wd0 * (v0 - vm);
        }
#endif
    }

    /** FieldAlignedFilterAt, without the domain checks for nodes away from
     *  the non-periodic boundaries. */
    template <int NC>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void FieldAlignedFilter (
        amrex::Array4<amrex::Real const> const& f, int fcomp,
        amrex::Array4<amrex::Real const> const& wt,
        HallFilterDomain const& dom, int i, int j, int k, amrex::Real (&out)[NC]) noexcept
    {
        int const p[3] = {i, j, k};
        if (dom.ContainsNeighbours(p)) {
            FieldAlignedFilterAt<NC, true>(f, fcomp, wt, dom, i, j, k, out);
        } else {
            FieldAlignedFilterAt<NC, false>(f, fcomp, wt, dom, i, j, k, out);
        }
    }

    /** Weights of FieldAlignedFilterAt on the valid and guard nodes of wt_mf,
     *  from the products of the filter direction cc (from component ccomp on)
     *  on the nodes of in_mf, which covers at least the same nodes. Edges and
     *  cells outside the domain, or not covered by in_mf, get zero weight. */
    void MakeFieldAlignedFilterWeights (
        amrex::MultiFab& wt_mf, amrex::MultiFab const& in_mf, int ccomp,
        HallFilterDomain const& dom)
    {
        auto const& wt = wt_mf.arrays();
        auto const& cc = in_mf.const_arrays();
        amrex::ParallelFor(wt_mf, wt_mf.nGrowVect(),
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                int const p[3] = {i, j, k};
                bool const node_inside = dom.Contains(p);
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    int q[3] = {i, j, k};
                    q[d] += 1;
                    amrex::Real w = 0._rt;
                    if (node_inside && dom.EdgeInside(d, p) && cc[b].contains(q[0], q[1], q[2])) {
                        // 1/4 (edge average of c_d^2)
                        w = 0.125_rt * (cc[b](i, j, k, ccomp + d) + cc[b](q[0], q[1], q[2], ccomp + d));
                    }
                    wt[b](i, j, k, d) = w;
                }
#if AMREX_SPACEDIM > 1
                constexpr int ncorner = 1 << AMREX_SPACEDIM;
                // 1/4 (cell average of c_d c_e), times 1/2^(D-1) for each of the
                // two cell gradients, which average the differences over 2^(D-1) edges
                constexpr amrex::Real factor = 0.25_rt / ncorner * (2._rt / ncorner) * (2._rt / ncorner);
                bool const cell_inside = dom.CellInside(p)
                    && cc[b].contains(i + 1, (AMREX_SPACEDIM > 1) ? j + 1 : j, (AMREX_SPACEDIM > 2) ? k + 1 : k);
                for (int x = AMREX_SPACEDIM; x < hall_filter_ncoef; ++x) {
                    amrex::Real w = 0._rt;
                    if (cell_inside) {
                        for (int corner = 0; corner < ncorner; ++corner) {
                            int q[3] = {i, j, k};
                            for (int d = 0; d < AMREX_SPACEDIM; ++d) { q[d] += (corner >> d) & 1; }
                            w += cc[b](q[0], q[1], q[2], ccomp + x);
                        }
                        w *= factor;
                    }
                    wt[b](i, j, k, x) = w;
                }
#endif
            });
    }

    /** Calculate the filtered Hall term E_Hall = S[(S J_e) x B / (S rho)] on
     *  the nodes, with J_e = J - J_i, S rho floored at rho_floor and S
     *  hybrid_pic_model.hall_filter_npass passes of a filter that smooths
     *  along the magnetic field only (FieldAlignedFilterAt). The filter
     *  direction is c = b_r min(|B| / B_ref, 1), with b_r the part of the unit
     *  vector b = B / |B| in the simulated directions, written in index units
     *  (|c| is the step along the field line in cells). Where the field
     *  direction is uniform over the stencil, S keeps E_Hall perpendicular to
     *  B, as the unfiltered Hall term is; the parallel electric field that
     *  remains, which would let field lines slip through the plasma, comes only
     *  from the change of field direction across the stencil. The filter does
     *  not act near magnetic nulls, where B_ref sets how close. The whistler frequency is reduced by S(k)^2 for wave vectors along
     *  the field, which relaxes the explicit limit on the B substeps.
     *  S is symmetric, so the sum over the grid of E_Hall . J_e is
     *  sum((S J_e x B) . S J_e / S rho) = 0 for any density profile.
     *  Since J_e = rho v_e, (S J_e) / (S rho) is a density-weighted average of
     *  the electron velocity along the field. At PEC boundaries the components
     *  of J_e and of the Hall term tangential to the boundary are zero on the
     *  boundary nodes before and after each pass, which keeps S symmetric.
     *  With holmstrom_vacuum_region, the Hall term is zero on vacuum nodes
     *  before the outer filter, as it is on vacuum edges without the filter.
     *  The inputs are exchanged once, to 2 npass guard layers; the passes then
     *  run on one layer fewer each, each kernel launched once for all boxes. */
    void CalculateFilteredHallTerm (
        amrex::MultiFab& E_hall_nodal_mf,
        ablastr::fields::VectorField const& Jfield,
        ablastr::fields::VectorField const& Jifield,
        ablastr::fields::VectorField const& Bfield,
        ablastr::fields::VectorField const& Bfield_external,
        bool include_external_fields,
        amrex::MultiFab const& rhofield, amrex::Real rho_floor,
        HybridPICModel const* hybrid_model,
        amrex::Geometry const& geom)
    {
        using ablastr::coarsen::sample::Interp;

        amrex::GpuArray<int, 3> const& Jx_stag = hybrid_model->Jx_IndexType;
        amrex::GpuArray<int, 3> const& Jy_stag = hybrid_model->Jy_IndexType;
        amrex::GpuArray<int, 3> const& Jz_stag = hybrid_model->Jz_IndexType;
        amrex::GpuArray<int, 3> const& Bx_stag = hybrid_model->Bx_IndexType;
        amrex::GpuArray<int, 3> const& By_stag = hybrid_model->By_IndexType;
        amrex::GpuArray<int, 3> const& Bz_stag = hybrid_model->Bz_IndexType;
        amrex::GpuArray<int, 3> const& nodal = {1, 1, 1};
        amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

        int const npass = hybrid_model->m_hall_filter_npass;
        amrex::Real const bref = hybrid_model->m_hall_filter_bref;
        bool const holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;
        HallFilterDomain const dom = MakeHallFilterDomain(geom);
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> inv_dx;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { inv_dx[d] = geom.InvCellSize(d); }

        amrex::BoxArray const& ba = E_hall_nodal_mf.boxArray();
        amrex::DistributionMapping const& dm = E_hall_nodal_mf.DistributionMap();

        // Nodal inputs: J_e (0-2), rho (3), B (4-6) and the products of the
        // filter direction (from 7); the 2 npass passes need them on 2 npass
        // guard layers
        constexpr int iJ = 0, irho = 3, iB = 4, icc = 7;
        int const nlayers = 2 * npass;
        amrex::MultiFab in_mf(ba, dm, icc + hall_filter_ncoef, nlayers);
        {
            auto const& in = in_mf.arrays();
            auto const& Jx = Jfield[0]->const_arrays();
            auto const& Jy = Jfield[1]->const_arrays();
            auto const& Jz = Jfield[2]->const_arrays();
            auto const& Jix = Jifield[0]->const_arrays();
            auto const& Jiy = Jifield[1]->const_arrays();
            auto const& Jiz = Jifield[2]->const_arrays();
            auto const& Bx = Bfield[0]->const_arrays();
            auto const& By = Bfield[1]->const_arrays();
            auto const& Bz = Bfield[2]->const_arrays();
            auto const& rho = rhofield.const_arrays();
            amrex::MultiArray4<amrex::Real const> Bx_ext, By_ext, Bz_ext;
            if (include_external_fields) {
                Bx_ext = Bfield_external[0]->const_arrays();
                By_ext = Bfield_external[1]->const_arrays();
                Bz_ext = Bfield_external[2]->const_arrays();
            }
            amrex::ParallelFor(in_mf, amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                    int const p[3] = {i, j, k};
                    amrex::Real Je[3] = {
                        Interp(Jx[b], Jx_stag, nodal, coarsen, i, j, k, 0)
                            - Interp(Jix[b], Jx_stag, nodal, coarsen, i, j, k, 0),
                        Interp(Jy[b], Jy_stag, nodal, coarsen, i, j, k, 0)
                            - Interp(Jiy[b], Jy_stag, nodal, coarsen, i, j, k, 0),
                        Interp(Jz[b], Jz_stag, nodal, coarsen, i, j, k, 0)
                            - Interp(Jiz[b], Jz_stag, nodal, coarsen, i, j, k, 0)};
                    dom.ZeroTangentialOnPEC(p, Je);
                    amrex::Real B[3] = {
                        Interp(Bx[b], Bx_stag, nodal, coarsen, i, j, k, 0),
                        Interp(By[b], By_stag, nodal, coarsen, i, j, k, 0),
                        Interp(Bz[b], Bz_stag, nodal, coarsen, i, j, k, 0)};
                    if (include_external_fields) {
                        B[0] += Interp(Bx_ext[b], Bx_stag, nodal, coarsen, i, j, k, 0);
                        B[1] += Interp(By_ext[b], By_stag, nodal, coarsen, i, j, k, 0);
                        B[2] += Interp(Bz_ext[b], Bz_stag, nodal, coarsen, i, j, k, 0);
                    }
                    for (int n = 0; n < 3; ++n) {
                        in[b](i, j, k, iJ + n) = Je[n];
                        in[b](i, j, k, iB + n) = B[n];
                    }
                    in[b](i, j, k, irho) = rho[b](i, j, k);

                    // Filter direction c in index units: along the part of B in
                    // the simulated directions, with length
                    // |B_r| / max(|B|, B_ref), B_r that part of B
                    amrex::Real u[AMREX_SPACEDIM];
                    amrex::Real u2 = 0._rt, Br2 = 0._rt;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        amrex::Real const Bd = B[dom.normal[d]];
                        u[d] = Bd * inv_dx[d];
                        u2 += u[d] * u[d];
                        Br2 += Bd * Bd;
                    }
                    amrex::Real const B2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
                    amrex::Real const scale = (u2 > 0._rt)
                        ? std::sqrt(Br2 / u2) / std::max(std::sqrt(B2), bref) : 0._rt;
                    amrex::Real c[AMREX_SPACEDIM];
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { c[d] = u[d] * scale; }
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        in[b](i, j, k, icc + d) = c[d] * c[d];
                        for (int e = d + 1; e < AMREX_SPACEDIM; ++e) {
                            in[b](i, j, k, icc + CrossProductIndex(d, e)) = c[d] * c[e];
                        }
                    }
                });
        }
        ablastr::utils::communication::FillBoundary(
            in_mf, in_mf.nGrowVect(), WarpX::do_single_precision_comms, geom.periodicity());
        // weights of the edges and cells, on the nodes of the passes and one
        // layer beyond
        amrex::MultiFab wt_mf(ba, dm, hall_filter_ncoef, nlayers);
        MakeFieldAlignedFilterWeights(wt_mf, in_mf, icc, dom);
        auto const& wt = wt_mf.const_arrays();

        // Passes 1 to npass filter J_e and rho together, the last one also
        // forms h = (S J_e) x B / (S rho); passes npass + 1 to 2 npass filter
        // h, the last one into E_hall. Pass r runs on 2 npass - r guard
        // layers, which only reads nodes that the previous pass filled.
        std::array<std::unique_ptr<amrex::MultiFab>, 2> tmp_q, tmp_h;
        amrex::MultiFab const* src = &in_mf;
        for (int r = 1; r < npass; ++r) {
            auto& dst = tmp_q[r % 2];
            if (!dst) { dst = std::make_unique<amrex::MultiFab>(ba, dm, 4, nlayers - 1); }
            auto const& q = dst->arrays();
            auto const& s = src->const_arrays();
            amrex::ParallelFor(*dst, amrex::IntVect(nlayers - r),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                    int const p[3] = {i, j, k};
                    amrex::Real Sq[4] = {};
                    if (dom.Contains(p)) {
                        FieldAlignedFilter<4>(s[b], 0, wt[b], dom, i, j, k, Sq);
                        amrex::Real SJe[3] = {Sq[0], Sq[1], Sq[2]};
                        dom.ZeroTangentialOnPEC(p, SJe);
                        for (int n = 0; n < 3; ++n) { Sq[n] = SJe[n]; }
                    }
                    for (int n = 0; n < 4; ++n) { q[b](i, j, k, n) = Sq[n]; }
                });
            src = dst.get();
        }

        amrex::MultiFab h_mf(ba, dm, 3, npass);
        {
            auto const& h = h_mf.arrays();
            auto const& s = src->const_arrays();
            auto const& in = in_mf.const_arrays();
            amrex::ParallelFor(h_mf, amrex::IntVect(npass),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                    int const p[3] = {i, j, k};
                    amrex::Real hv[3] = {0._rt, 0._rt, 0._rt};
                    bool const vacuum = holmstrom_vacuum_region && in[b](i, j, k, irho) < rho_floor;
                    if (dom.Contains(p) && !vacuum) {
                        amrex::Real Sq[4];
                        FieldAlignedFilter<4>(s[b], 0, wt[b], dom, i, j, k, Sq);
                        amrex::Real SJe[3] = {Sq[0], Sq[1], Sq[2]};
                        dom.ZeroTangentialOnPEC(p, SJe);
                        amrex::Real const Bx = in[b](i, j, k, iB);
                        amrex::Real const By = in[b](i, j, k, iB + 1);
                        amrex::Real const Bz = in[b](i, j, k, iB + 2);
                        amrex::Real const inv_rho = 1._rt / std::max(Sq[3], rho_floor);
                        hv[0] = (SJe[1] * Bz - SJe[2] * By) * inv_rho;
                        hv[1] = (SJe[2] * Bx - SJe[0] * Bz) * inv_rho;
                        hv[2] = (SJe[0] * By - SJe[1] * Bx) * inv_rho;
                        dom.ZeroTangentialOnPEC(p, hv);
                    }
                    for (int n = 0; n < 3; ++n) { h[b](i, j, k, n) = hv[n]; }
                });
        }

        src = &h_mf;
        for (int r = npass + 1; r <= nlayers; ++r) {
            amrex::MultiFab* dst = &E_hall_nodal_mf;
            if (r < nlayers) {
                auto& t = tmp_h[r % 2];
                if (!t) { t = std::make_unique<amrex::MultiFab>(ba, dm, 3, npass - 1); }
                dst = t.get();
            }
            auto const& out = dst->arrays();
            auto const& s = src->const_arrays();
            amrex::ParallelFor(*dst, amrex::IntVect(nlayers - r),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                    int const p[3] = {i, j, k};
                    amrex::Real Sh[3] = {0._rt, 0._rt, 0._rt};
                    if (dom.Contains(p)) {
                        FieldAlignedFilter<3>(s[b], 0, wt[b], dom, i, j, k, Sh);
                        dom.ZeroTangentialOnPEC(p, Sh);
                    }
                    for (int n = 0; n < 3; ++n) { out[b](i, j, k, n) = Sh[n]; }
                });
            src = dst;
        }
    }
}
#endif

void FiniteDifferenceSolver::CalculateCurrentAmpere (
    ablastr::fields::VectorField & Jfield,
    ablastr::fields::VectorField const& Bfield,
    [[maybe_unused]]std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev )
{
    // Select algorithm (The choice of algorithm is a runtime option,
    // but we compile code for each algorithm, using templates)
    if (m_fdtd_algo == ElectromagneticSolverAlgo::HybridPIC) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
        CalculateCurrentAmpereCylindrical <CylindricalYeeAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );

#elif defined(WARPX_DIM_RSPHERE)
        amrex::ignore_unused(Bfield, lev);
        CalculateCurrentAmpereSpherical <SphericalYeeAlgorithm> (
            Jfield
        );

#else
    if (WarpX::grid_type == GridType::Staggered)
    {
        CalculateCurrentAmpereCartesian <CartesianYeeAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );
    } else {
        CalculateCurrentAmpereCartesian <CartesianNodalAlgorithm> (
            Jfield, Bfield, eb_update_E, lev
        );
    }

#endif
    } else {
        amrex::Abort(Utils::TextMsg::Err(
            "CalculateCurrentAmpere: Unknown algorithm choice."));
    }
}

// /**
//   * \brief Calculate total current from Ampere's law without displacement
//   * current i.e. J = 1/mu_0 curl x B.
//   *
//   * \param[out] Jfield  vector of total current MultiFabs at a given level
//   * \param[in] Bfield   vector of magnetic field MultiFabs at a given level
//   * \param[in] eb_update_E specifies where the plasma current should be calculated.
//   * \param[in] lev refinement level
//   */
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereCylindrical (
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Bfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev
)
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Jfield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Jr = Jfield[0]->array(mfi);
        Array4<Real> const& Jtheta = Jfield[1]->array(mfi);
        Array4<Real> const& Jz = Jfield[2]->array(mfi);
        Array4<Real> const& Br = Bfield[0]->array(mfi);
        Array4<Real> const& Btheta = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries.
        // The plasma current is stored at the same locations as the E-field,
        // therefore the `eb_update_E` multifab also appropriately specifies
        // where the plasma current should be calculated.
        amrex::Array4<int> update_Jr_arr, update_Jtheta_arr, update_Jz_arr;
        if (EB::enabled()) {
            update_Jr_arr = eb_update_E[0]->array(mfi);
            update_Jtheta_arr = eb_update_E[1]->array(mfi);
            update_Jz_arr = eb_update_E[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        int const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        int const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        int const nmodes = m_nmodes;
        Real const rmin = m_rmin;

        // Extract tileboxes for which to loop with 1 guard cell included
        Box const& tjr  = mfi.tilebox(Jfield[0]->ixType().toIntVect(), IntVect(1));
        Box const& tjtheta  = mfi.tilebox(Jfield[1]->ixType().toIntVect(), IntVect(1));
        Box const& tjz  = mfi.tilebox(Jfield[2]->ixType().toIntVect(), IntVect(1));

        Real const one_over_mu0 = 1._rt / PhysConst::mu0;

        // Calculate the total current, using Ampere's law, on the same grid
        // as the E-field
        amrex::ParallelFor(tjr, tjtheta, tjz,

            // Jr calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jr_arr && update_Jr_arr(i, j, 0) == 0) { return; }

                // Mode m=0
                Jr(i, j, 0, 0) = one_over_mu0 * (
                    - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 0)
                );

                // Higher-order modes
                // r on cell-centered point (Jr is cell-centered in r)
                Real const r = rmin + (i + 0.5_rt)*dr;
                for (int m=1; m<nmodes; m++) {
                    Jr(i, j, 0, 2*m-1) = one_over_mu0 * (
                        - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m-1)
                        + m * Bz(i, j, 0, 2*m  ) / r
                    );  // Real part
                    Jr(i, j, 0, 2*m  ) = one_over_mu0 * (
                        - T_Algo::DownwardDz(Btheta, coefs_z, n_coefs_z, i, j, 0, 2*m  )
                        - m * Bz(i, j, 0, 2*m-1) / r
                    ); // Imaginary part
                }
            },

            // Jtheta calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jtheta_arr && update_Jtheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal point (Jtheta is nodal in r)
                Real const r = rmin + i*dr;
                // Off-axis, regular curl
                if (r > 0.5_rt*dr) {
                    // Mode m=0
                    Jtheta(i, j, 0, 0) = one_over_mu0 * (
                        - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 0)
                        + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 0)
                    );

                    // Higher-order modes
                    for (int m=1 ; m<nmodes ; m++) { // Higher-order modes
                        Jtheta(i, j, 0, 2*m-1) = one_over_mu0 * (
                            - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 2*m-1)
                            + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 2*m-1)
                        ); // Real part
                        Jtheta(i, j, 0, 2*m  ) = one_over_mu0 * (
                            - T_Algo::DownwardDr(Bz, coefs_r, n_coefs_r, i, j, 0, 2*m  )
                            + T_Algo::DownwardDz(Br, coefs_z, n_coefs_z, i, j, 0, 2*m  )
                        ); // Imaginary part
                    }
                // r==0: on-axis corrections
                } else {
                    // Ensure that Jtheta remains 0 on axis (except for m=1)
                    // Mode m=0
                    Jtheta(i, j, 0, 0) = 0.;
                    // Higher-order modes
                    for (int m=1; m<nmodes; m++) {
                        if (m == 1){
                            // The same logic as is used in the E-field update for the fully
                            // electromagnetic FDTD case is used here.
                            Jtheta(i,j,0,2*m-1) =  Jr(i,j,0,2*m  );
                            Jtheta(i,j,0,2*m  ) = -Jr(i,j,0,2*m-1);
                        } else {
                            Jtheta(i, j, 0, 2*m-1) = 0.;
                            Jtheta(i, j, 0, 2*m  ) = 0.;
                        }
                    }
                }
            },

            // Jz calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Jz_arr && update_Jz_arr(i, j, 0) == 0) { return; }

                // r on a nodal point (Jz is nodal in r)
                Real const r = rmin + i*dr;
                // Off-axis, regular curl
                if (r > 0.5_rt*dr) {
                    // Mode m=0
                    Jz(i, j, 0, 0) = one_over_mu0 * (
                       T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                    );
                    // Higher-order modes
                    for (int m=1 ; m<nmodes ; m++) {
                        Jz(i, j, 0, 2*m-1) = one_over_mu0 * (
                            - m * Br(i, j, 0, 2*m  ) / r
                            + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m-1)
                        ); // Real part
                        Jz(i, j, 0, 2*m  ) = one_over_mu0 * (
                            m * Br(i, j, 0, 2*m-1) / r
                            + T_Algo::DownwardDrr_over_r(Btheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 2*m  )
                        ); // Imaginary part
                    }
                // r==0: on-axis corrections
                } else {
                    // For m==0, Btheta is linear in r, for small r
                    // Therefore, the formula below regularizes the singularity
                    Jz(i, j, 0, 0) = one_over_mu0 * 4 * Btheta(i, j, 0, 0) / dr;
                    // Ensure that Jz remains 0 for higher-order modes
                    for (int m=1; m<nmodes; m++) {
                        Jz(i, j, 0, 2*m-1) = 0.;
                        Jz(i, j, 0, 2*m  ) = 0.;
                    }
                }
            }
        );

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}

#elif defined(WARPX_DIM_RSPHERE)
template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereSpherical (
    ablastr::fields::VectorField& Jfield)
{
    Jfield[0]->setVal(0._rt);
    Jfield[1]->setVal(0._rt);
    Jfield[2]->setVal(0._rt);
}

#else

template<typename T_Algo>
void FiniteDifferenceSolver::CalculateCurrentAmpereCartesian (
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Bfield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev
)
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    // Loop through the grids, and over the tiles within each grid
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Jfield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers) {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const &Jx = Jfield[0]->array(mfi);
        Array4<Real> const &Jy = Jfield[1]->array(mfi);
        Array4<Real> const &Jz = Jfield[2]->array(mfi);
        Array4<Real const> const &Bx = Bfield[0]->const_array(mfi);
        Array4<Real const> const &By = Bfield[1]->const_array(mfi);
        Array4<Real const> const &Bz = Bfield[2]->const_array(mfi);

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries.
        // The plasma current is stored at the same locations as the E-field,
        // therefore the `eb_update_E` multifab also appropriately specifies
        // where the plasma current should be calculated.
        amrex::Array4<int> update_Jx_arr, update_Jy_arr, update_Jz_arr;
        if (EB::enabled()) {
            update_Jx_arr = eb_update_E[0]->array(mfi);
            update_Jy_arr = eb_update_E[1]->array(mfi);
            update_Jz_arr = eb_update_E[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
        auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
        Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
        auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract tileboxes for which to loop with 1 guard cell included
        Box const& tjx = mfi.tilebox(Jfield[0]->ixType().toIntVect(), IntVect(1));
        Box const& tjy = mfi.tilebox(Jfield[1]->ixType().toIntVect(), IntVect(1));
        Box const& tjz = mfi.tilebox(Jfield[2]->ixType().toIntVect(), IntVect(1));

        Real const one_over_mu0 = 1._rt / PhysConst::mu0;

        // Calculate the total current, using Ampere's law, on the same grid
        // as the E-field
        amrex::ParallelFor(tjx, tjy, tjz,

            // Jx calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jx_arr && update_Jx_arr(i, j, k) == 0) { return; }

                Jx(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDz(By, coefs_z, n_coefs_z, i, j, k)
                    + T_Algo::DownwardDy(Bz, coefs_y, n_coefs_y, i, j, k)
                );
            },

            // Jy calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jy_arr && update_Jy_arr(i, j, k) == 0) { return; }

                Jy(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDx(Bz, coefs_x, n_coefs_x, i, j, k)
                    + T_Algo::DownwardDz(Bx, coefs_z, n_coefs_z, i, j, k)
                );
            },

            // Jz calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // Skip field update in the embedded boundaries
                if (update_Jz_arr && update_Jz_arr(i, j, k) == 0) { return; }

                Jz(i, j, k) = one_over_mu0 * (
                    - T_Algo::DownwardDy(Bx, coefs_y, n_coefs_y, i, j, k)
                    + T_Algo::DownwardDx(By, coefs_x, n_coefs_x, i, j, k)
                );
            }
        );

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}
#endif


void FiniteDifferenceSolver::HybridPICSolveE (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    [[maybe_unused]]std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday)
{
    // Select algorithm (The choice of algorithm is a runtime option,
    // but we compile code for each algorithm, using templates)
    if (m_fdtd_algo == ElectromagneticSolverAlgo::HybridPIC) {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)

        HybridPICSolveECylindrical <CylindricalYeeAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            eb_update_E, lev, hybrid_model, solve_for_Faraday
        );

#elif defined(WARPX_DIM_RSPHERE)

        HybridPICSolveESpherical <SphericalYeeAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            lev, hybrid_model, solve_for_Faraday
        );

#else
    if (WarpX::grid_type == GridType::Staggered)
    {
        HybridPICSolveECartesian <CartesianYeeAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            eb_update_E, lev, hybrid_model, solve_for_Faraday
        );
    } else {
        HybridPICSolveECartesian <CartesianNodalAlgorithm> (
            Efield, Jfield, Jifield, Bfield, rhofield, Pefield,
            eb_update_E, lev, hybrid_model, solve_for_Faraday
        );
    }
#endif
    } else {
        amrex::Abort(Utils::TextMsg::Err(
            "HybridSolveE: The hybrid-PIC electromagnetic solver algorithm must be used"));
    }
}

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveECylindrical (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday )
{
    // Both steps below do not currently support m > 0 and should be
    // modified if such support wants to be added
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_nmodes == 1),
        "Ohm's law solver only support m = 0 azimuthal mode at present.");

    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    using namespace ablastr::coarsen::sample;

    // get hybrid model parameters
    const auto eta = hybrid_model->m_eta;
    const auto eta_h = hybrid_model->m_eta_h;
    const auto rho_floor = hybrid_model->m_n_floor * PhysConst::q_e;
    const auto resistivity_has_J_dependence = hybrid_model->m_resistivity_has_J_dependence;
    const auto hyper_resistivity_has_B_dependence = hybrid_model->m_hyper_resistivity_has_B_dependence;
    const bool include_hyper_resistivity_term = hybrid_model->m_include_hyper_resistivity_term;

    // With the resistive-drag collision active, the resistive terms belong
    // in every E-solve, including the one that builds the particle-push
    // field: the drag (-R_s on each species) and the resistive E
    // (+(rho_s/rho) Sum_t R_t via the Lorentz force) are the two halves of
    // the electron-ion friction, and only their sum conserves momentum.
    // Without the drag they are excluded from the push field, which is
    // exactly equivalent for a global eta (the two halves cancel per
    // species, pointwise). The hyper-resistive term is numerical dissipation
    // with no drag back-reaction and stays in the Faraday solves only.
    const bool include_resistivity =
        solve_for_Faraday || hybrid_model->m_has_resistive_drag;

    // The electron pressure term is curl-free, and is therefore left out of
    // the Faraday solves, only when P_e is a function of n_e alone (the
    // algebraic closure). With the electron energy equation its curl is a
    // grad(n_e) x grad(T_e) source of B.
    const bool include_grad_pe =
        !solve_for_Faraday || hybrid_model->m_solve_electron_energy_equation;

    const bool include_external_fields = hybrid_model->m_add_external_fields;

    const bool holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;

    auto & warpx = WarpX::GetInstance();
    const amrex::Real t_new = warpx.gett_new(lev);
    ablastr::fields::VectorField Bfield_external, Efield_external;
    if (include_external_fields) {
        Bfield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_B_fp_external, 0); // lev=0
        Efield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_E_fp_external, 0); // lev=0
    }

    // Index type required for interpolating fields from their respective
    // staggering to the Ex, Ey, Ez locations
    amrex::GpuArray<int, 3> const& Er_stag = hybrid_model->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Etheta_stag = hybrid_model->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = hybrid_model->Ez_IndexType;
    amrex::GpuArray<int, 3> const& Jr_stag = hybrid_model->Jx_IndexType;
    amrex::GpuArray<int, 3> const& Jtheta_stag = hybrid_model->Jy_IndexType;
    amrex::GpuArray<int, 3> const& Jz_stag = hybrid_model->Jz_IndexType;
    amrex::GpuArray<int, 3> const& Br_stag = hybrid_model->Bx_IndexType;
    amrex::GpuArray<int, 3> const& Btheta_stag = hybrid_model->By_IndexType;
    amrex::GpuArray<int, 3> const& Bz_stag = hybrid_model->Bz_IndexType;

    // Parameters for `interp` that maps from Yee to nodal mesh and back
    amrex::GpuArray<int, 3> const& nodal = {1, 1, 1};
    // The "coarsening is just 1 i.e. no coarsening"
    amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

    // The E-field calculation is done in 2 steps:
    // 1) The J x B term is calculated on a nodal mesh in order to ensure
    //    energy conservation.
    // 2) The nodal E-field values are averaged onto the Yee grid and the
    //    electron pressure & resistivity terms are added (these terms are
    //    naturally located on the Yee grid).

    // Create a temporary multifab to hold the nodal E-field values
    // Note the multifab has 3 values for Ex, Ey and Ez which we can do here
    // since all three components will be calculated on the same grid.
    // Also note that enE_nodal_mf does not need to have any guard cells since
    // these values will be interpolated to the Yee mesh which is contained
    // by the nodal mesh.
    auto const& ba = convert(rhofield.boxArray(), IntVect::TheNodeVector());
    MultiFab enE_nodal_mf(ba, rhofield.DistributionMap(), 3, IntVect::TheZeroVector());

    // Per-species resistive friction added to Ohm's-law E alongside
    // +eta_global J, as the frozen ion-drift remainder plus the lagged
    // coefficient times the live plasma current (see
    // HybridPICModel::ComputeResistiveOverlay, which fills the registered
    // hybrid_eta_overlay_fp / hybrid_eta_overlay_coef_fp fields read here).
    // The fields are not allocated when no per-species parser is registered.
    const bool has_eta_overlay = hybrid_model->m_has_per_species_eta;
    ablastr::fields::VectorField eta_overlay_mf = {nullptr, nullptr, nullptr};
    ablastr::fields::VectorField eta_coef_mf = {nullptr, nullptr, nullptr};
    if (has_eta_overlay) {
        eta_overlay_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_fp", lev);
        eta_coef_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_coef_fp", lev);
    }

    // Loop through the grids, and over the tiles within each grid for the
    // initial, nodal calculation of E
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(enE_nodal_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        Array4<Real> const& enE_nodal = enE_nodal_mf.array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& Jir = Jifield[0]->const_array(mfi);
        Array4<Real const> const& Jit = Jifield[1]->const_array(mfi);
        Array4<Real const> const& Jiz = Jifield[2]->const_array(mfi);
        Array4<Real const> const& Br = Bfield[0]->const_array(mfi);
        Array4<Real const> const& Btheta = Bfield[1]->const_array(mfi);
        Array4<Real const> const& Bz = Bfield[2]->const_array(mfi);

        Array4<Real> Br_ext, Btheta_ext, Bz_ext;
        if (include_external_fields) {
            Br_ext = Bfield_external[0]->array(mfi);
            Btheta_ext = Bfield_external[1]->array(mfi);
            Bz_ext = Bfield_external[2]->array(mfi);
        }

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        Real const rmin = m_rmin;

        // Loop over the cells and update the nodal E field
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

            // interpolate the total current and the ion current to a nodal grid

            // J_r is cell-centered in r. Its two neighbors of this node are
            // averaged with their radius as weight. Below, the r component of
            // (J - J_i) x B is averaged back from the nodes to the cell
            // centers with weights 1/2. Under the volume weight r, these two
            // averages are transposes of each other, so with uniform
            // density the J x B part of the nodal E does no work on J.
            // On the axis J_r (m = 0) vanishes by symmetry.
            Real const r_node = rmin + i*dr;
            Real jr_interp = 0._rt;
            Real jir_interp = 0._rt;
            if (r_node > 0.5_rt*dr) {
                jr_interp = T_Algo::DownwardRadiusWeightedAverage(Jr, r_node, dr, i, j, 0, 0);
                jir_interp = T_Algo::DownwardRadiusWeightedAverage(Jir, r_node, dr, i, j, 0, 0);
            }
            auto const jtheta_interp = Interp(Jtheta, Jtheta_stag, nodal, coarsen, i, j, 0, 0);
            auto const jz_interp = Interp(Jz, Jz_stag, nodal, coarsen, i, j, 0, 0);
            auto const jit_interp = Interp(Jit, Jtheta_stag, nodal, coarsen, i, j, 0, 0);
            auto const jiz_interp = Interp(Jiz, Jz_stag, nodal, coarsen, i, j, 0, 0);

            // interpolate the B field to a nodal grid
            auto Br_interp = Interp(Br, Br_stag, nodal, coarsen, i, j, 0, 0);
            auto Btheta_interp = Interp(Btheta, Btheta_stag, nodal, coarsen, i, j, 0, 0);
            auto Bz_interp = Interp(Bz, Bz_stag, nodal, coarsen, i, j, 0, 0);

            if (include_external_fields) {
                Br_interp += Interp(Br_ext, Br_stag, nodal, coarsen, i, j, 0, 0);
                Btheta_interp += Interp(Btheta_ext, Btheta_stag, nodal, coarsen, i, j, 0, 0);
                Bz_interp += Interp(Bz_ext, Bz_stag, nodal, coarsen, i, j, 0, 0);
            }

            // calculate enE = (J - Ji) x B
            enE_nodal(i, j, 0, 0) = (
                (jtheta_interp - jit_interp) * Bz_interp
                - (jz_interp - jiz_interp) * Btheta_interp
            );
            enE_nodal(i, j, 0, 1) = (
                (jz_interp - jiz_interp) * Br_interp
                - (jr_interp - jir_interp) * Bz_interp
            );
            enE_nodal(i, j, 0, 2) = (
                (jr_interp - jir_interp) * Btheta_interp
                - (jtheta_interp - jit_interp) * Br_interp
            );
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }

    // Loop through the grids, and over the tiles within each grid again
    // for the Yee grid calculation of the E field
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        Real wt = static_cast<Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Er = Efield[0]->array(mfi);
        Array4<Real> const& Etheta = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real const> const& Jr = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jtheta = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& enE = enE_nodal_mf.const_array(mfi);
        Array4<Real const> const& rho = rhofield.const_array(mfi);
        Array4<Real const> const& Pe = Pefield.const_array(mfi);
        Array4<Real> const& Br = Bfield[0]->array(mfi);
        Array4<Real> const& Btheta = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        // Default-constructed (never indexed) unless has_eta_overlay.
        Array4<Real const> eta_overlay_r, eta_overlay_t, eta_overlay_z;
        Array4<Real const> eta_coef_r, eta_coef_t, eta_coef_z;
        if (has_eta_overlay) {
            eta_overlay_r = eta_overlay_mf[0]->const_array(mfi);
            eta_overlay_t = eta_overlay_mf[1]->const_array(mfi);
            eta_overlay_z = eta_overlay_mf[2]->const_array(mfi);
            eta_coef_r = eta_coef_mf[0]->const_array(mfi);
            eta_coef_t = eta_coef_mf[1]->const_array(mfi);
            eta_coef_z = eta_coef_mf[2]->const_array(mfi);
        }

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries
        amrex::Array4<int> update_Er_arr, update_Etheta_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Er_arr = eb_update_E[0]->array(mfi);
            update_Etheta_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        Array4<Real> Er_ext, Etheta_ext, Ez_ext;
        if (include_external_fields) {
            Er_ext = Efield_external[0]->array(mfi);
            Etheta_ext = Efield_external[1]->array(mfi);
            Ez_ext = Efield_external[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_r = m_stencil_coefs_r.dataPtr();
        int const n_coefs_r = static_cast<int>(m_stencil_coefs_r.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        int const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        // Extract cylindrical specific parameters
        Real const dr = m_dr;
        Real const rmin = m_rmin;

        Box const& ter  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tet  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // Loop over the cells and update the E field
        amrex::ParallelFor(ter, tet, tez,

            // Er calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Er_arr && update_Er_arr(i, j, 0) == 0) { return; }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Er_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Er(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure; see include_grad_pe above
                    const Real grad_Pe = include_grad_pe ?
                        T_Algo::UpwardDr(Pe, coefs_r, n_coefs_r, i, j, 0, 0)
                        : 0._rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_r = Interp(enE, nodal, Er_stag, coarsen, i, j, 0, 0);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Er(i, j, 0) = (enE_r - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if (resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Jr(i, j, 0);
                        const Real jtheta_val = Interp(Jtheta, Jtheta_stag, Er_stag, coarsen, i, j, 0, 0);
                        const Real jz_val = Interp(Jz, Jz_stag, Er_stag, coarsen, i, j, 0, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Er(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jr(i, j, 0);
                    // Per-species resistive friction (Phys. Plasmas 31, 012902 (2024)):
                    // frozen ion-drift remainder plus the lagged coefficient
                    // times the live plasma current.
                    if (has_eta_overlay) {
                        Er(i, j, 0) += eta_overlay_r(i, j, 0)
                                       + eta_coef_r(i, j, 0) * Jr(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Er_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Er_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Er_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // r on cell-centered point (Jr is cell-centered in r)
                        const Real r = rmin + (i + 0.5_rt)*dr;
                        auto nabla2Jr = T_Algo::Dr_rDr_over_r(Jr, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                            + T_Algo::Dzz(Jr, coefs_z, n_coefs_z, i, j, 0, 0) - Jr(i, j, 0)/(r*r);

                        Er(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jr;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Er(i, j, 0) -= Er_ext(i, j, 0);
                }
            },

            // Etheta calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Etheta_arr && update_Etheta_arr(i, j, 0) == 0) { return; }

                // r on a nodal grid (Etheta is nodal in r)
                Real const r = rmin + i*dr;
                // Mode m=0: // Ensure that Etheta remains 0 on axis
                if (r < 0.5_rt*dr) {
                    Etheta(i, j, 0, 0) = 0.;
                    return;
                }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Etheta_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Etheta(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure
                    // -> d/dt = 0 for m = 0
                    const auto grad_Pe = 0.0_rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_t = Interp(enE, nodal, Etheta_stag, coarsen, i, j, 0, 1);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Etheta(i, j, 0) = (enE_t - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if(resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Interp(Jr, Jr_stag, Etheta_stag, coarsen, i, j, 0, 0);
                        const Real jtheta_val = Jtheta(i, j, 0);
                        const Real jz_val = Interp(Jz, Jz_stag, Etheta_stag, coarsen, i, j, 0, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Etheta(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jtheta(i, j, 0);
                    if (has_eta_overlay) {
                        Etheta(i, j, 0) += eta_overlay_t(i, j, 0)
                                           + eta_coef_t(i, j, 0) * Jtheta(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Etheta_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // Special handling of the hyper-resistivity term on axis to avoid division by zero
                        // and ensure that Etheta remains 0 on axis for m=0 mode
                        auto nabla2Jtheta = 0.0_rt;
                        if (r > 0.0_rt) {
                            nabla2Jtheta = T_Algo::Dr_rDr_over_r(Jtheta, r, dr, coefs_r, n_coefs_r, i, j, 0, 0)
                                + T_Algo::Dzz(Jtheta, coefs_z, n_coefs_z, i, j, 0, 0) - Jtheta(i, j, 0)/(r*r);
                        }

                        Etheta(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jtheta;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Etheta(i, j, 0) -= Etheta_ext(i, j, 0);
                }
            },

            // Ez calculation
            [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

                // Skip field update in the embedded boundaries
                if (update_Ez_arr && update_Ez_arr(i, j, 0) == 0) { return; }

                // Interpolate to get the appropriate charge density in space
                const Real rho_val = Interp(rho, nodal, Ez_stag, coarsen, i, j, 0, 0);

                if (rho_val < rho_floor && holmstrom_vacuum_region) {
                    Ez(i, j, 0) = 0._rt;
                } else {
                    // Get the gradient of the electron pressure; see include_grad_pe above
                    const Real grad_Pe = include_grad_pe ?
                        T_Algo::UpwardDz(Pe, coefs_z, n_coefs_z, i, j, 0, 0)
                        : 0._rt;

                    // interpolate the nodal neE values to the Yee grid
                    const auto enE_z = Interp(enE, nodal, Ez_stag, coarsen, i, j, 0, 2);

                    // safety condition since we divide by rho
                    const auto rho_val_limited = std::max(rho_val, rho_floor);

                    Ez(i, j, 0) = (enE_z - grad_Pe) / rho_val_limited;
                }

                // Resistive terms; see include_resistivity above.
                if (include_resistivity) {
                    Real jtot_val = 0._rt;
                    if (resistivity_has_J_dependence) {
                        // Interpolate current to appropriate staggering to match E field
                        const Real jr_val = Interp(Jr, Jr_stag, Ez_stag, coarsen, i, j, 0, 0);
                        const Real jtheta_val = Interp(Jtheta, Jtheta_stag, Ez_stag, coarsen, i, j, 0, 0);
                        const Real jz_val = Jz(i, j, 0);
                        jtot_val = std::sqrt(jr_val*jr_val + jtheta_val*jtheta_val + jz_val*jz_val);
                    }

                    Ez(i, j, 0) += eta(rho_val, jtot_val, t_new) * Jz(i, j, 0);
                    if (has_eta_overlay) {
                        Ez(i, j, 0) += eta_overlay_z(i, j, 0)
                                       + eta_coef_z(i, j, 0) * Jz(i, j, 0);
                    }

                    if (include_hyper_resistivity_term && solve_for_Faraday) {

                        // Interpolate B field to appropriate staggering to match E field
                        Real btot_val = 0._rt;
                        if (hyper_resistivity_has_B_dependence) {
                            const Real br_val = Interp(Br, Br_stag, Ez_stag, coarsen, i, j, 0, 0);
                            const Real bt_val = Interp(Btheta, Btheta_stag, Ez_stag, coarsen, i, j, 0, 0);
                            const Real bz_val = Interp(Bz, Bz_stag, Ez_stag, coarsen, i, j, 0, 0);
                            btot_val = std::sqrt(br_val*br_val + bt_val*bt_val + bz_val*bz_val);
                        }

                        // r on nodal point (Jz is nodal in r)
                        const Real r = rmin + i*dr;

                        auto nabla2Jz = T_Algo::Dzz(Jz, coefs_z, n_coefs_z, i, j, 0, 0);
                        if (r > 0.5_rt*dr) {
                            nabla2Jz += T_Algo::Dr_rDr_over_r(Jz, r, dr, coefs_r, n_coefs_r, i, j, 0, 0);
                        } else {
                            // On the axis, (1/r) d/dr (r dJz/dr) is the flux of dJz/dr
                            // through the cylinder of radius dr/2 around the axis,
                            // divided by the area of its cross section:
                            // 2 pi (dr/2) [Jz(dr) - Jz(0)]/dr / (pi dr^2/4).
                            // This is the same on-axis rule as for the curl in Ampere's law,
                            // and it does not read the guard cell below the axis.
                            nabla2Jz += 4._rt*(Jz(i+1, j, 0) - Jz(i, j, 0))/(dr*dr);
                        }

                        Ez(i, j, 0) -= eta_h(rho_val, btot_val) * nabla2Jz;
                    }
                }

                if (include_external_fields && (rho_val >= rho_floor)) {
                    Ez(i, j, 0) -= Ez_ext(i, j, 0);
                }
            }
        );

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}

#elif defined(WARPX_DIM_RSPHERE)
template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveESpherical (
    ablastr::fields::VectorField const& /*Efield*/,
    ablastr::fields::VectorField const& /*Jfield*/,
    ablastr::fields::VectorField const& /*Jifield*/,
    ablastr::fields::VectorField const& /*Bfield*/,
    amrex::MultiFab const& /*rhofield*/,
    amrex::MultiFab const& /*Pefield*/,
    int /*lev*/, HybridPICModel const* /*hybrid_model*/,
    const bool /*solve_for_Faraday*/ )
{
    WARPX_ABORT_WITH_MESSAGE("HybridPICSolveESphrical not fully implemented");
}
#else

template<typename T_Algo>
void FiniteDifferenceSolver::HybridPICSolveECartesian (
    ablastr::fields::VectorField const& Efield,
    ablastr::fields::VectorField const& Jfield,
    ablastr::fields::VectorField const& Jifield,
    ablastr::fields::VectorField const& Bfield,
    amrex::MultiFab const& rhofield,
    amrex::MultiFab const& Pefield,
    std::array< std::unique_ptr<amrex::iMultiFab>,3 > const& eb_update_E,
    int lev, HybridPICModel const* hybrid_model,
    const bool solve_for_Faraday )
{
    // for the profiler
    amrex::LayoutData<amrex::Real>* cost = WarpX::getCosts(lev);

    using namespace ablastr::coarsen::sample;

    // get hybrid model parameters
    const auto eta = hybrid_model->m_eta;
    const auto eta_h = hybrid_model->m_eta_h;
    const auto rho_floor = hybrid_model->m_n_floor * PhysConst::q_e;
    const auto resistivity_has_J_dependence = hybrid_model->m_resistivity_has_J_dependence;
    const auto hyper_resistivity_has_B_dependence = hybrid_model->m_hyper_resistivity_has_B_dependence;
    const bool include_hyper_resistivity_term = hybrid_model->m_include_hyper_resistivity_term;

    // Resistive terms in the push field when the drag is active; see the
    // design notes in HybridPICSolveECylindrical.
    const bool include_resistivity =
        solve_for_Faraday || hybrid_model->m_has_resistive_drag;

    // Electron pressure term in the Faraday solves with the electron energy
    // equation; see HybridPICSolveECylindrical.
    const bool include_grad_pe =
        !solve_for_Faraday || hybrid_model->m_solve_electron_energy_equation;

    const bool include_external_fields = hybrid_model->m_add_external_fields;

    const bool holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;
    // Decision-density sampling for the vacuum seam (VacuumSeamSwitchMode):
    // Edge is the legacy per-component average; Node and Cell give one
    // decision field for all three E components. The decision drives the
    // holmstrom vacuum branch when that treatment is on and the
    // density-floor selection of the guarded Hall term otherwise.
    const VacuumSeamSwitchMode switch_mode = hybrid_model->m_vacuum_seam_switch_mode;
    // With the Hall-term filter, the Hall term is divided by rho on the nodes
    // (see CalculateFilteredHallTerm), so enE_nodal_mf holds E_Hall itself and
    // the density floor of the Hall term does not follow the vacuum-seam decision.
    const bool hall_divided_by_rho = hybrid_model->UseHallFilter();

    auto & warpx = WarpX::GetInstance();
    amrex::Geometry const& geom = warpx.Geom(lev);
    const amrex::Real t_new = warpx.gett_new(lev);
    ablastr::fields::VectorField Bfield_external, Efield_external;
    if (include_external_fields) {
        Bfield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_B_fp_external, 0); // lev=0
        Efield_external = warpx.m_fields.get_alldirs(FieldType::hybrid_E_fp_external, 0); // lev=0
    }

    // Index type required for interpolating fields from their respective
    // staggering to the Ex, Ey, Ez locations
    amrex::GpuArray<int, 3> const& Ex_stag = hybrid_model->Ex_IndexType;
    amrex::GpuArray<int, 3> const& Ey_stag = hybrid_model->Ey_IndexType;
    amrex::GpuArray<int, 3> const& Ez_stag = hybrid_model->Ez_IndexType;
    amrex::GpuArray<int, 3> const& Jx_stag = hybrid_model->Jx_IndexType;
    amrex::GpuArray<int, 3> const& Jy_stag = hybrid_model->Jy_IndexType;
    amrex::GpuArray<int, 3> const& Jz_stag = hybrid_model->Jz_IndexType;
    amrex::GpuArray<int, 3> const& Bx_stag = hybrid_model->Bx_IndexType;
    amrex::GpuArray<int, 3> const& By_stag = hybrid_model->By_IndexType;
    amrex::GpuArray<int, 3> const& Bz_stag = hybrid_model->Bz_IndexType;

    // Parameters for `interp` that maps from Yee to nodal mesh and back
    amrex::GpuArray<int, 3> const& nodal = {1, 1, 1};
    // The "coarsening is just 1 i.e. no coarsening"
    amrex::GpuArray<int, 3> const& coarsen = {1, 1, 1};

    // The E-field calculation is done in 2 steps:
    // 1) The J x B term is calculated on a nodal mesh in order to ensure
    //    energy conservation. With hall_filter_npass > 0 it is
    //    filtered and already divided by rho on the nodes.
    // 2) The nodal E-field values are averaged onto the Yee grid and the
    //    electron pressure & resistivity terms are added (these terms are
    //    naturally located on the Yee grid).

    // Create a temporary multifab to hold the nodal E-field values
    // Note the multifab has 3 values for Ex, Ey and Ez which we can do here
    // since all three components will be calculated on the same grid.
    // Also note that enE_nodal_mf does not need to have any guard cells since
    // these values will be interpolated to the Yee mesh which is contained
    // by the nodal mesh.
    auto const& ba = convert(rhofield.boxArray(), IntVect::TheNodeVector());
    MultiFab enE_nodal_mf(ba, rhofield.DistributionMap(), 3, IntVect::TheZeroVector());

    // Per-species resistive friction added to Ohm's-law E alongside
    // +eta_global J: frozen ion-drift remainder plus lagged coefficient
    // times the live plasma current (see HybridPICSolveECylindrical and
    // HybridPICModel::ComputeResistiveOverlay). Not allocated when no
    // per-species parser is registered.
    const bool has_eta_overlay = hybrid_model->m_has_per_species_eta;
    ablastr::fields::VectorField eta_overlay_mf = {nullptr, nullptr, nullptr};
    ablastr::fields::VectorField eta_coef_mf = {nullptr, nullptr, nullptr};
    if (has_eta_overlay) {
        eta_overlay_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_fp", lev);
        eta_coef_mf = warpx.m_fields.get_alldirs("hybrid_eta_overlay_coef_fp", lev);
    }

    if (hybrid_model->UseHallFilter()) {
        CalculateFilteredHallTerm(
            enE_nodal_mf, Jfield, Jifield, Bfield, Bfield_external,
            include_external_fields, rhofield, rho_floor, hybrid_model, geom);
    } else {
        // Loop through the grids, and over the tiles within each grid for the
        // initial, nodal calculation of E
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(enE_nodal_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
            if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
            {
                amrex::Gpu::synchronize();
            }
            auto wt = static_cast<amrex::Real>(amrex::second());

            Array4<Real> const& enE_nodal = enE_nodal_mf.array(mfi);
            Array4<Real const> const& Jx = Jfield[0]->const_array(mfi);
            Array4<Real const> const& Jy = Jfield[1]->const_array(mfi);
            Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
            Array4<Real const> const& Jix = Jifield[0]->const_array(mfi);
            Array4<Real const> const& Jiy = Jifield[1]->const_array(mfi);
            Array4<Real const> const& Jiz = Jifield[2]->const_array(mfi);
            Array4<Real const> const& Bx = Bfield[0]->const_array(mfi);
            Array4<Real const> const& By = Bfield[1]->const_array(mfi);
            Array4<Real const> const& Bz = Bfield[2]->const_array(mfi);

            Array4<Real> Bx_ext, By_ext, Bz_ext;
            if (include_external_fields) {
                Bx_ext = Bfield_external[0]->array(mfi);
                By_ext = Bfield_external[1]->array(mfi);
                Bz_ext = Bfield_external[2]->array(mfi);
            }

            // Loop over the cells and update the nodal E field
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k){

                // interpolate the total plasma current to a nodal grid
                auto const jx_interp = Interp(Jx, Jx_stag, nodal, coarsen, i, j, k, 0);
                auto const jy_interp = Interp(Jy, Jy_stag, nodal, coarsen, i, j, k, 0);
                auto const jz_interp = Interp(Jz, Jz_stag, nodal, coarsen, i, j, k, 0);

                // interpolate the ion current to a nodal grid
                auto const jix_interp = Interp(Jix, Jx_stag, nodal, coarsen, i, j, k, 0);
                auto const jiy_interp = Interp(Jiy, Jy_stag, nodal, coarsen, i, j, k, 0);
                auto const jiz_interp = Interp(Jiz, Jz_stag, nodal, coarsen, i, j, k, 0);

                // interpolate the B field to a nodal grid
                auto Bx_interp = Interp(Bx, Bx_stag, nodal, coarsen, i, j, k, 0);
                auto By_interp = Interp(By, By_stag, nodal, coarsen, i, j, k, 0);
                auto Bz_interp = Interp(Bz, Bz_stag, nodal, coarsen, i, j, k, 0);

                if (include_external_fields) {
                    Bx_interp += Interp(Bx_ext, Bx_stag, nodal, coarsen, i, j, k, 0);
                    By_interp += Interp(By_ext, By_stag, nodal, coarsen, i, j, k, 0);
                    Bz_interp += Interp(Bz_ext, Bz_stag, nodal, coarsen, i, j, k, 0);
                }

                // calculate enE = (J - Ji) x B
                enE_nodal(i, j, k, 0) = (
                    (jy_interp - jiy_interp) * Bz_interp
                    - (jz_interp - jiz_interp) * By_interp
                );
                enE_nodal(i, j, k, 1) = (
                    (jz_interp - jiz_interp) * Bx_interp
                    - (jx_interp - jix_interp) * Bz_interp
                );
                enE_nodal(i, j, k, 2) = (
                    (jx_interp - jix_interp) * By_interp
                    - (jy_interp - jiy_interp) * Bx_interp
                );
            });

            if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
            {
                amrex::Gpu::synchronize();
                wt = static_cast<amrex::Real>(amrex::second()) - wt;
                amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
            }
        }
    }

    // Loop through the grids, and over the tiles within each grid again
    // for the Yee grid calculation of the E field
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*Efield[0], TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
        }
        auto wt = static_cast<amrex::Real>(amrex::second());

        // Extract field data for this grid/tile
        Array4<Real> const& Ex = Efield[0]->array(mfi);
        Array4<Real> const& Ey = Efield[1]->array(mfi);
        Array4<Real> const& Ez = Efield[2]->array(mfi);
        Array4<Real const> const& Jx = Jfield[0]->const_array(mfi);
        Array4<Real const> const& Jy = Jfield[1]->const_array(mfi);
        Array4<Real const> const& Jz = Jfield[2]->const_array(mfi);
        Array4<Real const> const& enE = enE_nodal_mf.const_array(mfi);
        Array4<Real const> const& rho = rhofield.const_array(mfi);
        Array4<Real const> const& Pe = Pefield.array(mfi);
        Array4<Real> const& Bx = Bfield[0]->array(mfi);
        Array4<Real> const& By = Bfield[1]->array(mfi);
        Array4<Real> const& Bz = Bfield[2]->array(mfi);
        // Default-constructed (never indexed) unless has_eta_overlay.
        Array4<Real const> eta_overlay_x, eta_overlay_y, eta_overlay_z;
        Array4<Real const> eta_coef_x, eta_coef_y, eta_coef_z;
        if (has_eta_overlay) {
            eta_overlay_x = eta_overlay_mf[0]->const_array(mfi);
            eta_overlay_y = eta_overlay_mf[1]->const_array(mfi);
            eta_overlay_z = eta_overlay_mf[2]->const_array(mfi);
            eta_coef_x = eta_coef_mf[0]->const_array(mfi);
            eta_coef_y = eta_coef_mf[1]->const_array(mfi);
            eta_coef_z = eta_coef_mf[2]->const_array(mfi);
        }

        // Extract structures indicating where the fields
        // should be updated, given the position of the embedded boundaries
        amrex::Array4<int> update_Ex_arr, update_Ey_arr, update_Ez_arr;
        if (EB::enabled()) {
            update_Ex_arr = eb_update_E[0]->array(mfi);
            update_Ey_arr = eb_update_E[1]->array(mfi);
            update_Ez_arr = eb_update_E[2]->array(mfi);
        }

        Array4<Real> Ex_ext, Ey_ext, Ez_ext;
        if (include_external_fields) {
            Ex_ext = Efield_external[0]->array(mfi);
            Ey_ext = Efield_external[1]->array(mfi);
            Ez_ext = Efield_external[2]->array(mfi);
        }

        // Extract stencil coefficients
        Real const * const AMREX_RESTRICT coefs_x = m_stencil_coefs_x.dataPtr();
        auto const n_coefs_x = static_cast<int>(m_stencil_coefs_x.size());
        Real const * const AMREX_RESTRICT coefs_y = m_stencil_coefs_y.dataPtr();
        auto const n_coefs_y = static_cast<int>(m_stencil_coefs_y.size());
        Real const * const AMREX_RESTRICT coefs_z = m_stencil_coefs_z.dataPtr();
        auto const n_coefs_z = static_cast<int>(m_stencil_coefs_z.size());

        Box const& tex  = mfi.tilebox(Efield[0]->ixType().toIntVect());
        Box const& tey  = mfi.tilebox(Efield[1]->ixType().toIntVect());
        Box const& tez  = mfi.tilebox(Efield[2]->ixType().toIntVect());

        // Loop over the cells and update the E field
        // Ex calculation
        amrex::ParallelFor(tex, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field update in the embedded boundaries
            if (update_Ex_arr && update_Ex_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ex_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ex_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ex_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ex(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDx(Pe, coefs_x, n_coefs_x, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_x = Interp(enE, nodal, Ex_stag, coarsen, i, j, k, 0);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ex(i, j, k) = hall_divided_by_rho
                    ? enE_x - grad_Pe / rho_val_limited
                    : (enE_x - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Jx(i, j, k);
                    const Real jy_val = Interp(Jy, Jy_stag, Ex_stag, coarsen, i, j, k, 0);
                    const Real jz_val = Interp(Jz, Jz_stag, Ex_stag, coarsen, i, j, k, 0);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ex(i, j, k) += eta(rho_val, jtot_val, t_new) * Jx(i, j, k);
                // Per-species resistive friction: frozen ion-drift remainder
                // plus the lagged coefficient times the live plasma current.
                if (has_eta_overlay) {
                    Ex(i, j, k) += eta_overlay_x(i, j, k)
                                   + eta_coef_x(i, j, k) * Jx(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ex_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ex_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ex_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jx = T_Algo::Dxx(Jx, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jx, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jx, coefs_z, n_coefs_z, i, j, k);

                    Ex(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jx;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ex(i, j, k) -= Ex_ext(i, j, k);
            }
        });

        // Ey calculation
        amrex::ParallelFor(tey, [=] AMREX_GPU_DEVICE (int i, int j, int k) {

            // Skip field update in the embedded boundaries
            if (update_Ey_arr && update_Ey_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ey_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ey_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ey_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ey(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDy(Pe, coefs_y, n_coefs_y, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_y = Interp(enE, nodal, Ey_stag, coarsen, i, j, k, 1);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ey(i, j, k) = hall_divided_by_rho
                    ? enE_y - grad_Pe / rho_val_limited
                    : (enE_y - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Interp(Jx, Jx_stag, Ey_stag, coarsen, i, j, k, 0);
                    const Real jy_val = Jy(i, j, k);
                    const Real jz_val = Interp(Jz, Jz_stag, Ey_stag, coarsen, i, j, k, 0);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ey(i, j, k) += eta(rho_val, jtot_val, t_new) * Jy(i, j, k);
                if (has_eta_overlay) {
                    Ey(i, j, k) += eta_overlay_y(i, j, k)
                                   + eta_coef_y(i, j, k) * Jy(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ey_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ey_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ey_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jy = T_Algo::Dxx(Jy, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jy, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jy, coefs_z, n_coefs_z, i, j, k);

                    Ey(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jy;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ey(i, j, k) -= Ey_ext(i, j, k);
            }
        });

        // Ez calculation
        amrex::ParallelFor(tez, [=] AMREX_GPU_DEVICE (int i, int j, int k){

            // Skip field update in the embedded boundaries
            if (update_Ez_arr && update_Ez_arr(i, j, k) == 0) { return; }

            // Interpolate to get the appropriate charge density in space
            const Real rho_val = Interp(rho, nodal, Ez_stag, coarsen, i, j, k, 0);
            // The physics keeps rho_val; only the vacuum-seam decision
            // (holmstrom branch or guarded-floor selection) resamples.
            const Real rho_dec =
                (switch_mode == VacuumSeamSwitchMode::Node) ? NodalSwitchRho(rho, Ez_stag, i, j, k) :
                (switch_mode == VacuumSeamSwitchMode::Cell) ? CellSwitchRho(rho, Ez_stag, i, j, k) :
                rho_val;

            if (rho_dec < rho_floor && holmstrom_vacuum_region) {
                Ez(i, j, k) = 0._rt;
            } else {
                // Get the gradient of the electron pressure; see include_grad_pe above
                const Real grad_Pe = include_grad_pe ?
                    T_Algo::UpwardDz(Pe, coefs_z, n_coefs_z, i, j, k)
                    : 0._rt;

                // interpolate the nodal neE values to the Yee grid
                const auto enE_z = Interp(enE, nodal, Ez_stag, coarsen, i, j, k, 2);

                // Floor selection follows the vacuum-seam decision: a
                // vacuum-decided component divides by the floor, a
                // plasma-decided one by rho_val (still floored for division
                // safety). At mode 0 rho_dec == rho_val and this reduces to
                // the legacy max(rho_val, rho_floor).
                const auto rho_val_limited = (rho_dec < rho_floor)
                    ? rho_floor : std::max(rho_val, rho_floor);

                Ez(i, j, k) = hall_divided_by_rho
                    ? enE_z - grad_Pe / rho_val_limited
                    : (enE_z - grad_Pe) / rho_val_limited;
            }

            // Resistive terms; see include_resistivity above.
            if (include_resistivity) {
                Real jtot_val = 0._rt;
                if (resistivity_has_J_dependence) {
                    // Interpolate current to appropriate staggering to match E field
                    const Real jx_val = Interp(Jx, Jx_stag, Ez_stag, coarsen, i, j, k, 0);
                    const Real jy_val = Interp(Jy, Jy_stag, Ez_stag, coarsen, i, j, k, 0);
                    const Real jz_val = Jz(i, j, k);
                    jtot_val = std::sqrt(jx_val*jx_val + jy_val*jy_val + jz_val*jz_val);
                }

                Ez(i, j, k) += eta(rho_val, jtot_val, t_new) * Jz(i, j, k);
                if (has_eta_overlay) {
                    Ez(i, j, k) += eta_overlay_z(i, j, k)
                                   + eta_coef_z(i, j, k) * Jz(i, j, k);
                }

                if (include_hyper_resistivity_term && solve_for_Faraday) {

                    // Interpolate B field to appropriate staggering to match E field
                    Real btot_val = 0._rt;
                    if (hyper_resistivity_has_B_dependence) {
                        const Real bx_val = Interp(Bx, Bx_stag, Ez_stag, coarsen, i, j, k, 0);
                        const Real by_val = Interp(By, By_stag, Ez_stag, coarsen, i, j, k, 0);
                        const Real bz_val = Interp(Bz, Bz_stag, Ez_stag, coarsen, i, j, k, 0);
                        btot_val = std::sqrt(bx_val*bx_val + by_val*by_val + bz_val*bz_val);
                    }

                    auto nabla2Jz = T_Algo::Dxx(Jz, coefs_x, n_coefs_x, i, j, k)
                        + T_Algo::Dyy(Jz, coefs_y, n_coefs_y, i, j, k)
                        + T_Algo::Dzz(Jz, coefs_z, n_coefs_z, i, j, k);

                    Ez(i, j, k) -= eta_h(rho_val, btot_val) * nabla2Jz;
                }
            }

            if (include_external_fields && (rho_val >= rho_floor)) {
                Ez(i, j, k) -= Ez_ext(i, j, k);
            }
        });

        if (cost && WarpX::load_balance_costs_update_algo == LoadBalanceCostsUpdateAlgo::Timers)
        {
            amrex::Gpu::synchronize();
            wt = static_cast<amrex::Real>(amrex::second()) - wt;
            amrex::HostDevice::Atomic::Add( &(*cost)[mfi.index()], wt);
        }
    }
}
#endif
