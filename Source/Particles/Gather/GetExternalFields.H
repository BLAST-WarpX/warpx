#ifndef WARPX_PARTICLES_GATHER_GETEXTERNALFIELDS_H_
#define WARPX_PARTICLES_GATHER_GETEXTERNALFIELDS_H_

#include "Particles/Pusher/GetAndSetPosition.H"

#include "Particles/WarpXParticleContainer_fwd.H"
#include "Utils/WarpXConst.H"

#include "AcceleratorLattice/LatticeElementFinder.H"
#include "AcceleratorLattice/LatticeElements/HardEdged_K.H"

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Parser.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <cmath>
#include <optional>


/** \brief Functor class that assigns external
 *         field values (E and B) to particles.
*/
struct GetExternalEBField
{
    enum ExternalFieldInitType { None, Parser, RepeatedPlasmaLens, Unknown };

    GetExternalEBField () = default;

    /**
     * @param[in] a_pti the particles that the fields are applied to
     * @param[in] a_offset particle index offset
     * @param[in] a_field_time the time of the particle positions, by default the current time.
     *            Implicit stages need to set this.
     * @param[in] a_push_dt the duration of the momentum push that the fields are used for, by default dt.
     *            The push starts dt/2 before the time of the particle positions.
     */
    explicit GetExternalEBField (const WarpXParIter& a_pti, long a_offset = 0,
                                 std::optional<amrex::Real> a_field_time = std::nullopt,
                                 std::optional<amrex::Real> a_push_dt = std::nullopt) noexcept;

    ExternalFieldInitType m_Etype;
    ExternalFieldInitType m_Btype;

    amrex::ParticleReal m_gamma_boost;
    amrex::ParticleReal m_uz_boost;

    amrex::ParserExecutor<4> m_Exfield_partparser;
    amrex::ParserExecutor<4> m_Eyfield_partparser;
    amrex::ParserExecutor<4> m_Ezfield_partparser;
    amrex::ParserExecutor<4> m_Bxfield_partparser;
    amrex::ParserExecutor<4> m_Byfield_partparser;
    amrex::ParserExecutor<4> m_Bzfield_partparser;

    GetParticlePosition<PIdx> m_get_position;
    amrex::Real m_time; // the time of the particle positions

    amrex::ParticleReal m_repeated_plasma_lens_period;
    const amrex::ParticleReal* AMREX_RESTRICT m_repeated_plasma_lens_starts = nullptr;
    const amrex::ParticleReal* AMREX_RESTRICT m_repeated_plasma_lens_lengths = nullptr;
    const amrex::ParticleReal* AMREX_RESTRICT m_repeated_plasma_lens_strengths_E = nullptr;
    const amrex::ParticleReal* AMREX_RESTRICT m_repeated_plasma_lens_strengths_B = nullptr;
    int m_n_lenses;
    // Start and end times of the momentum push, relative to m_time
    amrex::Real m_push_t_start;
    amrex::Real m_push_t_end;
    const amrex::ParticleReal* AMREX_RESTRICT m_ux = nullptr;
    const amrex::ParticleReal* AMREX_RESTRICT m_uy = nullptr;
    const amrex::ParticleReal* AMREX_RESTRICT m_uz = nullptr;

    LatticeElementFinderDevice d_lattice_element_finder;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isNoOp () const { return (m_Etype == None && m_Btype == None && !d_lattice_element_finder.m_initialized); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void operator () (long i,
                      amrex::ParticleReal& field_Ex,
                      amrex::ParticleReal& field_Ey,
                      amrex::ParticleReal& field_Ez,
                      amrex::ParticleReal& field_Bx,
                      amrex::ParticleReal& field_By,
                      amrex::ParticleReal& field_Bz) const noexcept
    {
        using namespace amrex::literals;

        if (d_lattice_element_finder.m_initialized) {
            d_lattice_element_finder(i, field_Ex, field_Ey, field_Ez,
                                        field_Bx, field_By, field_Bz);
        }

        if (m_Etype == None && m_Btype == None) { return; }

        amrex::ParticleReal Ex = 0._prt;
        amrex::ParticleReal Ey = 0._prt;
        amrex::ParticleReal Ez = 0._prt;
        amrex::ParticleReal Bx = 0._prt;
        amrex::ParticleReal By = 0._prt;
        amrex::ParticleReal Bz = 0._prt;

        constexpr auto inv_c2 = PhysConst::inv_c2_v<amrex::ParticleReal>;

        if (m_Etype == ExternalFieldInitType::Parser)
        {
            amrex::ParticleReal x, y, z;
            m_get_position(i, x, y, z);
            amrex::Real lab_time = m_time;
            if (m_gamma_boost > 1._prt) {
                lab_time = m_gamma_boost*m_time + m_uz_boost*z*inv_c2;
                z = m_gamma_boost*z + m_uz_boost*m_time;
            }
            Ex = m_Exfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
            Ey = m_Eyfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
            Ez = m_Ezfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
        }

        if (m_Btype == ExternalFieldInitType::Parser)
        {
            amrex::ParticleReal x, y, z;
            m_get_position(i, x, y, z);
            amrex::Real lab_time = m_time;
            if (m_gamma_boost > 1._prt) {
                lab_time = m_gamma_boost*m_time + m_uz_boost*z*inv_c2;
                z = m_gamma_boost*z + m_uz_boost*m_time;
            }
            Bx = m_Bxfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
            By = m_Byfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
            Bz = m_Bzfield_partparser((amrex::ParticleReal) x, (amrex::ParticleReal) y, (amrex::ParticleReal) z, lab_time);
        }

        if (m_Etype == RepeatedPlasmaLens ||
            m_Btype == RepeatedPlasmaLens)
        {
            amrex::ParticleReal x, y, z;
            m_get_position(i, x, y, z);

            const amrex::ParticleReal uxp = m_ux[i];
            const amrex::ParticleReal uyp = m_uy[i];
            const amrex::ParticleReal uzp = m_uz[i];

            const amrex::ParticleReal gamma = std::sqrt(1._prt + (uxp*uxp + uyp*uyp + uzp*uzp)*inv_c2);
            const amrex::ParticleReal vzp = uzp/gamma;

            // The residence correction needs the positions at the start and end of the momentum push
            amrex::ParticleReal z_start = z + vzp*m_push_t_start;
            amrex::ParticleReal z_end = z + vzp*m_push_t_end;

            if (m_gamma_boost > 1._prt) {
                z_start = m_gamma_boost*z_start + m_uz_boost*(m_time + m_push_t_start);
                z_end = m_gamma_boost*z_end + m_uz_boost*(m_time + m_push_t_end);
            }

            // Loop over the periods that the particle passes during the push.
            // The plasma lens periods do not start before z=0.
            amrex::ParticleReal const inv_period = 1._prt/m_repeated_plasma_lens_period;
            int const i_first = std::max(static_cast<int>(std::floor(std::min(z_start, z_end)*inv_period)), 0);
            int const i_last = std::min(static_cast<int>(std::floor(std::max(z_start, z_end)*inv_period)), m_n_lenses - 1);
            for (int i_lens = i_first; i_lens <= i_last; ++i_lens) {
                amrex::ParticleReal const lens_start = m_repeated_plasma_lens_starts[i_lens] + i_lens*m_repeated_plasma_lens_period;
                amrex::ParticleReal const lens_end = lens_start + m_repeated_plasma_lens_lengths[i_lens];

                // Calculate the residence correction, the fraction of the time step
                // the particle spends inside the lens
                amrex::ParticleReal const frac = hard_edged_fraction(z_start, z_end, lens_start, lens_end);

                // Note that "+=" is used since the fields may have been set above
                // if a different E or Btype was specified.
                Ex += x*frac*m_repeated_plasma_lens_strengths_E[i_lens];
                Ey += y*frac*m_repeated_plasma_lens_strengths_E[i_lens];
                Bx += +y*frac*m_repeated_plasma_lens_strengths_B[i_lens];
                By += -x*frac*m_repeated_plasma_lens_strengths_B[i_lens];
            }

        }

        if (m_gamma_boost > 1._prt) {
            // Transform the fields to the boosted frame
            const amrex::ParticleReal Ex_boost = m_gamma_boost*Ex - m_uz_boost*By;
            const amrex::ParticleReal Ey_boost = m_gamma_boost*Ey + m_uz_boost*Bx;
            const amrex::ParticleReal Bx_boost = m_gamma_boost*Bx + m_uz_boost*Ey*inv_c2;
            const amrex::ParticleReal By_boost = m_gamma_boost*By - m_uz_boost*Ex*inv_c2;
            Ex = Ex_boost;
            Ey = Ey_boost;
            Bx = Bx_boost;
            By = By_boost;
        }

        field_Ex += Ex;
        field_Ey += Ey;
        field_Ez += Ez;
#if defined(WARPX_DIM_RSPHERE)
        amrex::ignore_unused(Bx, By, Bz);
#else
        field_Bx += Bx;
        field_By += By;
        field_Bz += Bz;
#endif
    }
};

#endif
