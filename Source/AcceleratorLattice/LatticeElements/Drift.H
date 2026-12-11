/* Copyright 2022 David Grote
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_DRIFT_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_DRIFT_H_

#include "LatticeElementBase.H"

/**
 * \brief A drift, a section of the lattice without fields
 *
 * Drifts only set the location of the elements that follow them.
 */
struct Drift
    : LatticeElementBase
{
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_DRIFT_H_
