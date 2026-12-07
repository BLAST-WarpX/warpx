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
#include <AMReX_Geometry.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_IndexType.H>
#include <AMReX_IntVect.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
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

    /** Largest hybrid_pic_model.hall_filter_npass_each_dir supported by
     *  HallFilterStencil. */
    constexpr int hall_filter_max_npass = HybridPICModel::hall_filter_max_npass;

    /** Binomial filter of the Hall term, for nodal vector fields with 3
     *  components. It equals npass[d] passes of the 1-2-1 filter in each
     *  direction d, applied in one kernel to all 3 components.
     *  A node outside the domain in a non-periodic direction is read as the
     *  mirror image of a node inside it, which makes the filter a symmetric
     *  operator. At PEC boundaries the extension has the mirror symmetry of
     *  the electric field (and of J_e and J_e x B): about the boundary node,
     *  the normal component is even and the tangential components are odd and
     *  zero on the boundary, like the tangential E on a PEC boundary. At other
     *  boundaries the extension mirrors about the point half a cell beyond the
     *  boundary node, f(lo - m) = f(lo + m - 1), which makes the filter equal
     *  repeated 1-2-1 passes with no flux across the boundary. */
    struct HallFilterStencil
    {
        // All arrays are indexed by the direction of the array index (i, j, k);
        // directions beyond AMREX_SPACEDIM have npass 0 and no boundaries.
        amrex::GpuArray<int, 3> npass;
        // Filter weight of the node at offset m: weight[d][|m|]
        amrex::GpuArray<amrex::GpuArray<amrex::Real, hall_filter_max_npass + 1>, 3> weight;
        // Boundary nodes of the domain; the extreme int values in periodic directions
        amrex::GpuArray<int, 3> lo, hi;
        // A node p below lo (above hi) is the mirror image of node mirror_lo - p (mirror_hi - p)
        amrex::GpuArray<int, 3> mirror_lo, mirror_hi;
        amrex::GpuArray<int, 3> pec_lo, pec_hi;
        // Vector component normal to the boundaries of each direction (-1 for none)
        amrex::GpuArray<int, 3> normal;

        /** Map the node index p in direction d into the domain and return the
         *  factor (1, -1 or 0) of the vector components tangential to the
         *  boundaries of direction d. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real MapNode (int d, int& p) const noexcept
        {
            if (p < lo[d]) {
                p = mirror_lo[d] - p;
                return pec_lo[d] ? -1._rt : 1._rt;
            }
            if (p > hi[d]) {
                p = mirror_hi[d] - p;
                return pec_hi[d] ? -1._rt : 1._rt;
            }
            if ((p == lo[d] && pec_lo[d]) || (p == hi[d] && pec_hi[d])) { return 0._rt; }
            return 1._rt;
        }

        /** Factor of component n from the tangential factor t of direction d. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real ComponentFactor (int d, int n, amrex::Real t) const noexcept
        {
            return (n == normal[d]) ? 1._rt : t;
        }

        /** Whether node (i, j, k) lies inside the domain or in guard nodes of
         *  periodic directions. */
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool InDomain (int i, int j, int k) const noexcept
        {
            return lo[0] <= i && i <= hi[0] && lo[1] <= j && j <= hi[1] && lo[2] <= k && k <= hi[2];
        }

        /** Zero the components of v tangential to a PEC boundary when node
         *  (i, j, k), inside the domain, lies on that boundary. */
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void ZeroTangentialOnPEC (int i, int j, int k, amrex::Real (&v)[3]) const noexcept
        {
            int const idx[3] = {i, j, k};
            for (int d = 0; d < 3; ++d) {
                int p = idx[d];
                amrex::Real const t = MapNode(d, p);
                for (int n = 0; n < 3; ++n) { v[n] *= ComponentFactor(d, n, t); }
            }
        }

        /** Number of passes in direction d. N > 0: N passes in every
         *  direction, known at compile time; N == 0: from npass. */
        template <int N>
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        int NumPasses (int d) const noexcept
        {
            if (d >= AMREX_SPACEDIM) { return 0; }
            if constexpr (N > 0) { return N; }
            else { return npass[d]; }
        }

        /** Filter weight of the node at offset m in direction d. */
        template <int N>
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real Weight (int d, int m) const noexcept
        {
            int const am = (m < 0) ? -m : m;
            if (d >= AMREX_SPACEDIM) { return 1._rt; }
            if constexpr (N == 1) { return (am == 0) ? 0.5_rt : 0.25_rt; }
            else if constexpr (N == 2) { return (am == 0) ? 0.375_rt : ((am == 1) ? 0.25_rt : 0.0625_rt); }
            else { return weight[d][am]; }
        }

        /** out = (S src)(i, j, k), summing the rows direction by direction, so
         *  that each node of the stencil is read once per component. With
         *  mirror, nodes outside the domain are read as mirror images. */
        template <int N, bool mirror>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void Sum (amrex::Array4<amrex::Real const> const& src, int i, int j, int k,
                  amrex::Real (&out)[3]) const noexcept
        {
            int const n0 = NumPasses<N>(0);
            int const n1 = NumPasses<N>(1);
            int const n2 = NumPasses<N>(2);
            for (int n = 0; n < 3; ++n) { out[n] = 0._rt; }
            for (int mk = -n2; mk <= n2; ++mk) {
                int kk = k + mk;
                amrex::Real tk = 1._rt;
                if constexpr (mirror) { tk = MapNode(2, kk); }
                amrex::Real sk[3] = {0._rt, 0._rt, 0._rt};
                for (int mj = -n1; mj <= n1; ++mj) {
                    int jj = j + mj;
                    amrex::Real tj = 1._rt;
                    if constexpr (mirror) { tj = MapNode(1, jj); }
                    amrex::Real sj[3] = {0._rt, 0._rt, 0._rt};
                    for (int mi = -n0; mi <= n0; ++mi) {
                        int ii = i + mi;
                        amrex::Real const wi = Weight<N>(0, mi);
                        if constexpr (mirror) {
                            amrex::Real const ti = MapNode(0, ii);
                            for (int n = 0; n < 3; ++n) {
                                sj[n] += wi * ComponentFactor(0, n, ti) * src(ii, jj, kk, n);
                            }
                        } else {
                            for (int n = 0; n < 3; ++n) { sj[n] += wi * src(ii, jj, kk, n); }
                        }
                    }
                    amrex::Real const wj = Weight<N>(1, mj);
                    for (int n = 0; n < 3; ++n) {
                        sk[n] += (mirror ? wj * ComponentFactor(1, n, tj) : wj) * sj[n];
                    }
                }
                amrex::Real const wk = Weight<N>(2, mk);
                for (int n = 0; n < 3; ++n) {
                    out[n] += (mirror ? wk * ComponentFactor(2, n, tk) : wk) * sk[n];
                }
            }
        }

        /** (S src)(i, j, k) of component 0 of a scalar field, which is even
         *  about every boundary. With mirror, nodes outside the domain are read
         *  as mirror images. */
        template <int N, bool mirror>
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real SumScalar (amrex::Array4<amrex::Real const> const& src, int i, int j, int k) const noexcept
        {
            int const n0 = NumPasses<N>(0);
            int const n1 = NumPasses<N>(1);
            int const n2 = NumPasses<N>(2);
            amrex::Real out = 0._rt;
            for (int mk = -n2; mk <= n2; ++mk) {
                int kk = k + mk;
                if constexpr (mirror) { amrex::ignore_unused(MapNode(2, kk)); }
                amrex::Real sk = 0._rt;
                for (int mj = -n1; mj <= n1; ++mj) {
                    int jj = j + mj;
                    if constexpr (mirror) { amrex::ignore_unused(MapNode(1, jj)); }
                    amrex::Real sj = 0._rt;
                    for (int mi = -n0; mi <= n0; ++mi) {
                        int ii = i + mi;
                        if constexpr (mirror) { amrex::ignore_unused(MapNode(0, ii)); }
                        sj += Weight<N>(0, mi) * src(ii, jj, kk);
                    }
                    sk += Weight<N>(1, mj) * sj;
                }
                out += Weight<N>(2, mk) * sk;
            }
            return out;
        }

        /** Whether the stencil of node (i, j, k) stays clear of the
         *  boundaries, so that no node needs a mirror image (strict
         *  inequalities, so the stencil does not reach a boundary node
         *  either). */
        template <int N>
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool Interior (int i, int j, int k) const noexcept
        {
            int const n0 = NumPasses<N>(0);
            int const n1 = NumPasses<N>(1);
            int const n2 = NumPasses<N>(2);
            return lo[0] < i - n0 && i + n0 < hi[0]
                && lo[1] < j - n1 && j + n1 < hi[1]
                && lo[2] < k - n2 && k + n2 < hi[2];
        }

        /** (S src)(i, j, k) of a scalar field; see SumScalar. */
        template <int N>
        [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        amrex::Real ApplyScalar (amrex::Array4<amrex::Real const> const& src, int i, int j, int k) const noexcept
        {
            return Interior<N>(i, j, k) ? SumScalar<N, false>(src, i, j, k)
                                        : SumScalar<N, true>(src, i, j, k);
        }

        /** out = (S src)(i, j, k); see Sum. */
        template <int N>
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void Apply (amrex::Array4<amrex::Real const> const& src, int i, int j, int k,
                    amrex::Real (&out)[3]) const noexcept
        {
            // Most nodes are far enough from the boundaries to skip the mirror
            // images
            if (Interior<N>(i, j, k)) {
                Sum<N, false>(src, i, j, k, out);
            } else {
                Sum<N, true>(src, i, j, k, out);
            }
        }
    };

    /** Set up the Hall-term filter for the given number of 1-2-1 passes in
     *  each direction and the domain boundaries of geom. */
    HallFilterStencil MakeHallFilterStencil (
        amrex::IntVect const& npass, amrex::Geometry const& geom)
    {
        HallFilterStencil s{};
        amrex::Box const domain = amrex::convert(geom.Domain(), amrex::IntVect::TheNodeVector());
        for (int d = 0; d < 3; ++d) {
            s.npass[d] = 0;
            s.lo[d] = std::numeric_limits<int>::lowest();
            s.hi[d] = std::numeric_limits<int>::max();
            s.mirror_lo[d] = 0;
            s.mirror_hi[d] = 0;
            s.pec_lo[d] = 0;
            s.pec_hi[d] = 0;
            s.normal[d] = -1;
            for (auto& w : s.weight[d]) { w = 0._rt; }
            s.weight[d][0] = 1._rt;
        }
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            int const n = npass[d];
            AMREX_ALWAYS_ASSERT(0 <= n && n <= hall_filter_max_npass);
            s.npass[d] = n;
            // n passes of the 1-2-1 filter: weight C(2n, n + m) / 4^n at offset m
            amrex::Real c = 1._rt;
            for (int m = -n; m <= n; ++m) {
                if (m >= 0) { s.weight[d][m] = std::ldexp(c, -2*n); }
                c = c * static_cast<amrex::Real>(n - m) / static_cast<amrex::Real>(n + m + 1);
            }
            s.normal[d] = NormalComponent(d);
            if (geom.isPeriodic(d)) { continue; }
            s.lo[d] = domain.smallEnd(d);
            s.hi[d] = domain.bigEnd(d);
            s.pec_lo[d] = IsPEC(d, 0) ? 1 : 0;
            s.pec_hi[d] = IsPEC(d, 1) ? 1 : 0;
            s.mirror_lo[d] = s.pec_lo[d] ? 2*s.lo[d] : 2*s.lo[d] - 1;
            s.mirror_hi[d] = s.pec_hi[d] ? 2*s.hi[d] : 2*s.hi[d] + 1;
        }
        return s;
    }

    /** Calculate the filtered Hall term E_Hall = S[(S J_e) x B / (S rho)] on
     *  the nodes, with J_e = J - J_i, S rho floored at rho_floor and S the
     *  binomial filter set by hybrid_pic_model.hall_filter_npass_each_dir.
     *  S is symmetric, so the sum over the grid of E_Hall . J_e is
     *  sum((S J_e x B) . S J_e / S rho) = 0 for any density profile.
     *  Since J_e = rho v_e, (S J_e) / (S rho) is a density-weighted average of
     *  the electron velocity over the filter stencil: next to a steep density
     *  gradient, the current that S J_e moves onto a low-density node comes
     *  with its density, so it is not amplified by that node's small density.
     *  With holmstrom_vacuum_region, the Hall term is zero on vacuum nodes
     *  before the outer filter, as it is on vacuum edges without the filter.
     *  The whistler frequency is reduced by S(k)^2 at short wavelengths, which
     *  relaxes the explicit limit on the B substeps.
     *  Each of the three kernels below is launched once for all boxes. */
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

        amrex::IntVect const& npass = hybrid_model->m_hall_filter_npass;
        HallFilterStencil const stencil = MakeHallFilterStencil(npass, geom);
        // The kernels are compiled with fixed loop bounds for the common case
        // of 1 or 2 passes in every direction (0: bounds set at run time).
        int uniform_npass = npass[0];
        for (int idim = 1; idim < AMREX_SPACEDIM; ++idim) {
            if (npass[idim] != npass[0]) { uniform_npass = 0; }
        }
        if (uniform_npass > 2) { uniform_npass = 0; }

        // (S J_e) x B / rho is needed on npass guard layers beyond those of
        // E_hall. Computing it there locally, from a J_e exchanged one filter
        // width deeper, saves a guard-cell exchange. This needs B consistent
        // one layer beyond (from the exchange after each B update) and rho on
        // those layers. On a guard column, the boundary node of a non-periodic
        // direction would also read B outside the domain at a box corner,
        // which the boundary conditions may not have updated; at PEC
        // boundaries this does not matter, since S J_e has no tangential
        // component there, so other non-periodic boundaries use the exchange.
        amrex::IntVect const ng_h = E_hall_nodal_mf.nGrowVect() + npass;
        bool local_h = E_hall_nodal_mf.nGrowVect() == amrex::IntVect(0)
            && WarpX::GetInstance().get_ng_fieldsolver().allGE(ng_h + 1)
            && rhofield.nGrowVect().allGE(ng_h);
        for (int idim = 0; idim < 3; ++idim) {
            local_h = local_h && Bfield[idim]->nGrowVect().allGE(ng_h + 1);
            if (include_external_fields) {
                local_h = local_h && Bfield_external[idim]->nGrowVect().allGE(ng_h + 1);
            }
        }
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (!geom.isPeriodic(idim)) {
                local_h = local_h && IsPEC(idim, 0) && IsPEC(idim, 1);
            }
        }

        amrex::BoxArray const& ba = E_hall_nodal_mf.boxArray();
        amrex::DistributionMapping const& dm = E_hall_nodal_mf.DistributionMap();
        amrex::MultiFab Je_mf(ba, dm, 3, local_h ? ng_h + npass : ng_h);
        amrex::MultiFab h_mf(ba, dm, 3, ng_h);

        // J_e = J - J_i on the valid nodes
        {
            auto const& Je = Je_mf.arrays();
            auto const& Jx = Jfield[0]->const_arrays();
            auto const& Jy = Jfield[1]->const_arrays();
            auto const& Jz = Jfield[2]->const_arrays();
            auto const& Jix = Jifield[0]->const_arrays();
            auto const& Jiy = Jifield[1]->const_arrays();
            auto const& Jiz = Jifield[2]->const_arrays();
            amrex::ParallelFor(Je_mf, amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) {
                    Je[b](i, j, k, 0) = Interp(Jx[b], Jx_stag, nodal, coarsen, i, j, k, 0)
                        - Interp(Jix[b], Jx_stag, nodal, coarsen, i, j, k, 0);
                    Je[b](i, j, k, 1) = Interp(Jy[b], Jy_stag, nodal, coarsen, i, j, k, 0)
                        - Interp(Jiy[b], Jy_stag, nodal, coarsen, i, j, k, 0);
                    Je[b](i, j, k, 2) = Interp(Jz[b], Jz_stag, nodal, coarsen, i, j, k, 0)
                        - Interp(Jiz[b], Jz_stag, nodal, coarsen, i, j, k, 0);
                });
        }
        ablastr::utils::communication::FillBoundary(
            Je_mf, Je_mf.nGrowVect(), WarpX::do_single_precision_comms, geom.periodicity());

        // S rho needs rho on as many guard nodes as J_e. rho is up to date on
        // its guard cells, so it is read directly when it has enough of them,
        // and otherwise from a copy exchanged to that depth.
        std::unique_ptr<amrex::MultiFab> rho_copy;
        if (!rhofield.nGrowVect().allGE(Je_mf.nGrowVect())) {
            rho_copy = std::make_unique<amrex::MultiFab>(ba, dm, 1, Je_mf.nGrowVect());
            amrex::MultiFab::Copy(*rho_copy, rhofield, 0, 0, 1, 0);
            ablastr::utils::communication::FillBoundary(
                *rho_copy, rho_copy->nGrowVect(), WarpX::do_single_precision_comms, geom.periodicity());
        }
        amrex::MultiFab const& rho_filter_mf = rho_copy ? *rho_copy : rhofield;
        bool const holmstrom_vacuum_region = hybrid_model->m_holmstrom_vacuum_region;

        // h = (S J_e) x B / (S rho) on the valid nodes, or, with local_h, also
        // on the guard nodes inside the domain
        {
            auto const& h = h_mf.arrays();
            auto const& Je = Je_mf.const_arrays();
            auto const& rho = rhofield.const_arrays();
            auto const& rho_f = rho_filter_mf.const_arrays();
            auto const& Bx = Bfield[0]->const_arrays();
            auto const& By = Bfield[1]->const_arrays();
            auto const& Bz = Bfield[2]->const_arrays();
            amrex::MultiArray4<amrex::Real const> Bx_ext, By_ext, Bz_ext;
            if (include_external_fields) {
                Bx_ext = Bfield_external[0]->const_arrays();
                By_ext = Bfield_external[1]->const_arrays();
                Bz_ext = Bfield_external[2]->const_arrays();
            }
            amrex::IntVect const ng_kernel = local_h ? ng_h : amrex::IntVect(0);
            amrex::AnyCTO(amrex::TypeList<amrex::CompileTimeOptions<0, 1, 2>>{}, {uniform_npass},
                [&](auto cto_func) { amrex::ParallelFor(h_mf, ng_kernel, cto_func); },
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, auto N_control) {
                    constexpr int N = decltype(N_control)::value;
                    if (!stencil.InDomain(i, j, k)) { return; }
                    if (holmstrom_vacuum_region && rho[b](i, j, k) < rho_floor) {
                        for (int n = 0; n < 3; ++n) { h[b](i, j, k, n) = 0._rt; }
                        return;
                    }
                    amrex::Real SJe[3];
                    stencil.Apply<N>(Je[b], i, j, k, SJe);
                    // The filtered tangential components are zero on PEC
                    // boundaries up to round-off; make them exactly zero, so
                    // that (S J_e) x B there does not depend on B outside the
                    // domain.
                    stencil.ZeroTangentialOnPEC(i, j, k, SJe);

                    auto Bx_interp = Interp(Bx[b], Bx_stag, nodal, coarsen, i, j, k, 0);
                    auto By_interp = Interp(By[b], By_stag, nodal, coarsen, i, j, k, 0);
                    auto Bz_interp = Interp(Bz[b], Bz_stag, nodal, coarsen, i, j, k, 0);
                    if (include_external_fields) {
                        Bx_interp += Interp(Bx_ext[b], Bx_stag, nodal, coarsen, i, j, k, 0);
                        By_interp += Interp(By_ext[b], By_stag, nodal, coarsen, i, j, k, 0);
                        Bz_interp += Interp(Bz_ext[b], Bz_stag, nodal, coarsen, i, j, k, 0);
                    }
                    amrex::Real const Srho = stencil.ApplyScalar<N>(rho_f[b], i, j, k);
                    amrex::Real const inv_rho = 1._rt / std::max(Srho, rho_floor);
                    h[b](i, j, k, 0) = (SJe[1] * Bz_interp - SJe[2] * By_interp) * inv_rho;
                    h[b](i, j, k, 1) = (SJe[2] * Bx_interp - SJe[0] * Bz_interp) * inv_rho;
                    h[b](i, j, k, 2) = (SJe[0] * By_interp - SJe[1] * Bx_interp) * inv_rho;
                });
        }
        if (!local_h) {
            ablastr::utils::communication::FillBoundary(
                h_mf, h_mf.nGrowVect(), WarpX::do_single_precision_comms, geom.periodicity());
        }

        // E_Hall = S h on the valid and guard nodes of E_hall_nodal_mf
        {
            auto const& E_hall = E_hall_nodal_mf.arrays();
            auto const& h = h_mf.const_arrays();
            amrex::IntVect const ng_kernel = E_hall_nodal_mf.nGrowVect();
            amrex::AnyCTO(amrex::TypeList<amrex::CompileTimeOptions<0, 1, 2>>{}, {uniform_npass},
                [&](auto cto_func) { amrex::ParallelFor(E_hall_nodal_mf, ng_kernel, cto_func); },
                [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, auto N_control) {
                    constexpr int N = decltype(N_control)::value;
                    amrex::Real Sh[3];
                    stencil.Apply<N>(h[b], i, j, k, Sh);
                    for (int n = 0; n < 3; ++n) { E_hall[b](i, j, k, n) = Sh[n]; }
                });
        }
        // Je_mf, h_mf and rho_copy are freed on return
        amrex::Gpu::streamSynchronize();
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

        // Loop over the cells and update the nodal E field
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int /*k*/){

            // interpolate the total current to a nodal grid
            auto const jr_interp = Interp(Jr, Jr_stag, nodal, coarsen, i, j, 0, 0);
            auto const jtheta_interp = Interp(Jtheta, Jtheta_stag, nodal, coarsen, i, j, 0, 0);
            auto const jz_interp = Interp(Jz, Jz_stag, nodal, coarsen, i, j, 0, 0);

            // interpolate the ion current to a nodal grid
            auto const jir_interp = Interp(Jir, Jr_stag, nodal, coarsen, i, j, 0, 0);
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
                            // Special handling of the hyper-resistivity term on axis to avoid division by zero
                            // and ensure that Jz remains well-behaved on axis for m=0 mode
                            // This works since there is a symmetry condition on axis that cancels the geometric 1/r term
                            nabla2Jz += T_Algo::Drr(Jz, coefs_r, n_coefs_r, i, j, 0, 0);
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
    const bool hall_divided_by_rho = hybrid_model->m_use_hall_filter;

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
    //    energy conservation. With hall_filter_npass_each_dir > 0 it is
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

    if (hybrid_model->m_use_hall_filter) {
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
