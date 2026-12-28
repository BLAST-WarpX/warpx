#include "PressureHeatFluxFunctor.H"

#include "Diagnostics/ComputeDiagFunctors/ComputeDiagFunctor.H"
#include "Particles/MultiParticleContainer.H"
#include "Particles/WarpXParticleContainer.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <ablastr/coarsen/sample.H>

#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>

#include <optional>
#include <string>
#include <vector>

PressureHeatFluxFunctor::PressureHeatFluxFunctor (const int lev,
        const amrex::IntVect crse_ratio, const int ispec,
        const Moment moment, const int icomp, const bool deposit)
    : ComputeDiagFunctor(1, crse_ratio), m_lev(lev), m_ispec(ispec),
      m_moment(moment), m_icomp(icomp), m_deposit(deposit)
{}

void
PressureHeatFluxFunctor::operator() (amrex::MultiFab& mf_dst, const int dcomp, const int /*i_buffer*/) const
{
    auto& warpx = WarpX::GetInstance();
    auto& pc = warpx.GetPartContainer().GetParticleContainer(m_ispec);
    bool const pressure = (m_moment == Moment::Pressure);

    if (m_deposit) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(pc.getMass() > 0.,
            "The pressure tensor and heat flux diagnostics can not be calculated for a massless species.");
        if (pressure) {
            pc.DepositNGPPressureTensor(m_lev);
        } else {
            pc.DepositNGPHeatFlux(m_lev);
        }
    }
    std::string const field_name = (pressure ? "P_" : "Q_") + pc.getName();
    amrex::MultiFab const & mf_src = *warpx.m_fields.get(field_name, m_lev);

    ablastr::coarsen::sample::Coarsen(mf_dst, mf_src, dcomp, m_icomp, nComp(), 0, m_crse_ratio);
}

std::vector<std::string>
PressureHeatFluxFunctor::ComponentNames (const Moment moment)
{
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    std::string const dir = "rtz";
#elif defined(WARPX_DIM_RSPHERE)
    std::string const dir = "rtp";
#else
    std::string const dir = "xyz";
#endif
    std::vector<std::string> names;
    if (moment == Moment::Pressure) {
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                names.push_back(std::string{'P', dir[i], dir[j]});
            }
        }
    } else {
        for (int i = 0; i < 3; ++i) {
            names.push_back(std::string{'Q', dir[i]});
        }
    }
    return names;
}

std::optional<PressureHeatFluxFunctor::Component>
PressureHeatFluxFunctor::ParseName (std::string const & name)
{
    for (auto const moment : {Moment::Pressure, Moment::HeatFlux}) {
        auto const names = ComponentNames(moment);
        for (int icomp = 0; icomp < static_cast<int>(names.size()); ++icomp) {
            std::string const prefix = names[icomp] + "_";
            if (name.starts_with(prefix)) {
                return Component{moment, icomp, name.substr(prefix.size())};
            }
        }
    }
    return std::nullopt;
}
