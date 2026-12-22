/* Copyright 2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of WarpX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTTABLE_H_
#define WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTTABLE_H_

#include "LatticeElementBase.H"

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_TrackedVector.H>

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * \brief A non-owning view of all elements of one type, to be copied into a kernel
 *
 * The view is only valid until the elements are next changed on the host,
 * see LatticeElementTable::device_view.
 */
template <typename T_Element>
struct LatticeElementTableView
{
    T_Element const * AMREX_RESTRICT m_elements = nullptr;
    int m_size = 0;

    /** \brief The number of elements */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int size () const noexcept { return m_size; }

    /** \brief The element with the given index */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    T_Element const & operator[] (int i) const noexcept { return m_elements[i]; }
};

/**
 * \brief All elements of one type in the lattice, in the order of the lattice
 *
 * The elements are stored in an amrex::Gpu::TrackedVector. The host data is
 * authoritative and does not need an AMReX session. It is copied to the device
 * when a device view is requested after a change on the host, and the device memory
 * is released when the table is destroyed, at the latest at amrex::Finalize. Element
 * names are host-only metadata that never enter a kernel.
 *
 * Like amrex::Gpu::TrackedVector, this is not thread-safe. In GPU builds, request
 * device views outside of OpenMP parallel regions.
 *
 * @tparam T_Element the element type, a trivially copyable struct derived from LatticeElementBase
 */
template <typename T_Element>
class LatticeElementTable
{
    static_assert(std::is_base_of_v<LatticeElementBase, T_Element>,
                  "Lattice elements must derive from LatticeElementBase");
    static_assert(std::is_trivially_copyable_v<T_Element>,
                  "Lattice elements are copied to the device and must be trivially copyable");

public:
    /**
     * \brief Add an element at the end
     *
     * @param[in] name the name of the element in the inputs
     * @param[in] element the element
     */
    void push_back (std::string name, T_Element const & element)
    {
        // Append the element first, so that the element and name counts stay the same if it fails
        m_elements.host().push_back(element);
        m_names.push_back(std::move(name));
    }

    /** \brief The number of elements */
    [[nodiscard]] int size () const { return static_cast<int>(m_names.size()); }

    /** \brief Whether there are no elements */
    [[nodiscard]] bool empty () const { return m_names.empty(); }

    /** \brief The names of the elements, in the same order as the elements */
    [[nodiscard]] std::vector<std::string> const & names () const { return m_names; }

    /** \brief The element with the given index, on the host */
    [[nodiscard]] T_Element const & operator[] (int i) const { return m_elements.host_const()[i]; }

    /**
     * \brief Get a view of the elements on the device
     *
     * This first copies the elements to the device if they changed on the host.
     * The view is valid until the elements are next changed on the host,
     * which can reallocate the device memory. Do not keep it beyond that.
     */
    [[nodiscard]] LatticeElementTableView<T_Element> device_view () const
    {
        return {m_elements.device_const().data(), size()};
    }

private:
    amrex::Gpu::TrackedVector<T_Element> m_elements;
    std::vector<std::string> m_names;
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTTABLE_H_
