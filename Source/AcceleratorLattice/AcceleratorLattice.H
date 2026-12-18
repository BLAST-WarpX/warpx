/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_
#define WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_

#include "LatticeElementFinder.H"
#include "LatticeElements/Drift.H"
#include "LatticeElements/HardEdgedQuadrupole.H"
#include "LatticeElements/HardEdgedPlasmaLens.H"
#include "LatticeElements/LatticeElementTable.H"
#include "LatticeElements/Sol.H"

#include <AMReX_LayoutData.H>
#include <AMReX_Vector.H>

#include <memory>
#include <string>
#include <vector>

/* \brief AcceleratorLattice contains the lattice elements, which are the same on all levels of refinement,
 * and the element finders, one per level of refinement
 */
class AcceleratorLattice
{
public:

    AcceleratorLattice ();

    /**
     * \brief Read in the MAD like lattice description
     *
     * @param[in] root_name base name for the input variables
     * @param[in] z_location starting z location for the lattice
     */
    void
    ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location);

    /* Flags where any lattice elements have been specified by the user */
    bool m_lattice_defined = false;

    /**
     * \brief Initialize the element finder instance at the given level of refinement
     *
     * @param[in] lev the level of refinement
     * @param[in] gamma_boost the Lorentz factor of the boosted frame
     * @param[in] time the current time at all refinement levels
     * @param[in] ba the box array at the level of refinement
     * @param[in] dm the distribution map at the level of refinement
     */
    void InitElementFinder (
        int lev,
        amrex::Real gamma_boost,
        const amrex::Vector<amrex::Real>& time,
        amrex::BoxArray const & ba,
        amrex::DistributionMapping const & dm);

    /**
     * \brief Update the element finder, needed when the simulation frame has moved relative to the lab frame
     *
     * @param[in] lev the level of refinement
     * @param[in] time the current time at all refinement levels
     */
    void UpdateElementFinder (int lev, const amrex::Vector<amrex::Real>& time);

    /* The lattice element finders, one per level of refinement, handle the lookup that finds the elements
     * at the particle locations. Each should follow the same grid layout as the main grids at its level.
     */
    amrex::Vector<std::unique_ptr<amrex::LayoutData<LatticeElementFinder>>> m_element_finder;

    /**
     * \brief Return an instance of a lattice finder associated with the grid and that can be used
     * on the device (such as a GPU)
     *
     * @param[in] a_pti the grid where the finder is needed
     * @param[in] a_offset the particle offset since the finded needs information about the particles as well
     * @param[in] time the time of the particle positions
     * @param[in] push_t_start, push_t_end the start and end times of the momentum push, relative to time
     */
    [[nodiscard]] LatticeElementFinderDevice
    GetFinderDeviceInstance (WarpXParIter const& a_pti, int a_offset, amrex::Real time,
                             amrex::Real push_t_start, amrex::Real push_t_end) const;

    /* All of the available lattice element types */
    LatticeElementTable<Drift> m_drift;
    LatticeElementTable<HardEdgedQuadrupole> m_quad;
    LatticeElementTable<HardEdgedPlasmaLens> m_plasmalens;
    LatticeElementTable<Sol> m_sol;

private:

    /**
     * \brief Read in the MAD like lattice description of a line
     *
     * @param[in] root_name base name for the input variables of the line
     * @param[in,out] z_location starting z location for the line, updated to its end
     * @param[in,out] open_lines names of the lines that are currently being read,
     *                to detect a line that contains itself
     */
    void
    ReadLattice (std::string const & root_name, amrex::ParticleReal & z_location,
                 std::vector<std::string> & open_lines);

};

#endif // WARPX_ACCELERATORLATTICE_ACCELERATORLATTICE_H_
