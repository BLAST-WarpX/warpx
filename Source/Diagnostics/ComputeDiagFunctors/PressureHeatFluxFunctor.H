#ifndef WARPX_PRESSUREHEATFLUXFUNCTOR_H_
#define WARPX_PRESSUREHEATFLUXFUNCTOR_H_

#include "ComputeDiagFunctor.H"

#include <AMReX_BaseFwd.H>

#include <optional>
#include <string>
#include <vector>

/**
 * \brief Functor for one component of the pressure tensor or the heat flux of a species.
 *
 * The pressure tensor `P_ij = (m/V) sum_p w_p du_i du_j` [Pa] and the heat flux
 * `Q_i = (m/2V) sum_p w_p |du|^2 du_i` [W/m^2] are central moments of the
 * macroparticles in each cell (nearest-grid-point assignment), with
 * `du = u_p - <u>` and `u = gamma*v`. In RZ, RCYLINDER and RSPHERE, u is
 * expressed in the local curvilinear basis.
 *
 * As for JFunctor, the first functor of a species deposits all components into
 * the field `P_<species>` or `Q_<species>`, and the other functors of that
 * species read the result.
 */
class PressureHeatFluxFunctor final : public ComputeDiagFunctor
{
public:
    enum class Moment { Pressure, HeatFlux };

    /** \brief Constructor
     * \param[in] lev level of multifab
     * \param[in] crse_ratio for interpolating field values from simulation MultiFabs
                  to the output diagnostic MultiFab mf_dst
     * \param[in] ispec index of the species
     * \param[in] moment pressure tensor or heat flux
     * \param[in] icomp component, in the order of ComponentNames()
     * \param[in] deposit whether to deposit all components before output
     */
    PressureHeatFluxFunctor (int lev, amrex::IntVect crse_ratio, int ispec,
                             Moment moment, int icomp, bool deposit);

    /** \brief Write the component to mf_dst, depositing all components first if m_deposit is set.
     *
     * \param[out] mf_dst output MultiFab where the result is written
     * \param[in] dcomp component of mf_dst in which cell-centered data is stored
     */
    void operator() (amrex::MultiFab& mf_dst, int dcomp, int /*i_buffer=0*/) const override;

    /** \brief Names of the components, without the species suffix
     *
     * Pressure tensor: Pxx, Pxy, Pxz, Pyy, Pyz, Pzz in Cartesian geometries,
     * Prr, Prt, Prz, Ptt, Ptz, Pzz in RZ and RCYLINDER, and
     * Prr, Prt, Prp, Ptt, Ptp, Ppp in RSPHERE.
     * Heat flux: Qx, Qy, Qz, with the same direction names.
     */
    static std::vector<std::string> ComponentNames (Moment moment);

    /** A field name `<component>_<species>`, split into its parts */
    struct Component {
        Moment moment;
        int icomp;
        std::string species;
    };

    /** \brief Split a field name of the form `<component>_<species>`
     *
     * \return the parts, or no value if the name does not start with a component name
     */
    static std::optional<Component> ParseName (std::string const & name);

private:
    int m_lev; /**< level on which mf_src is defined */
    int m_ispec; /**< index of the species */
    Moment m_moment; /**< pressure tensor or heat flux */
    int m_icomp; /**< component to output */
    bool m_deposit; /**< whether to deposit all components before output */
};

#endif // WARPX_PRESSUREHEATFLUXFUNCTOR_H_
