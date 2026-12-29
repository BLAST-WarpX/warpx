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
#include <AMReX_REAL.H>
#include <AMReX_TrackedVector.H>

#include <algorithm>
#include <cstddef>
#include <limits>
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
    amrex::ParticleReal const * AMREX_RESTRICT m_max_field_end = nullptr;
    int m_size = 0;

    /** \brief The number of elements */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int size () const noexcept { return m_size; }

    /** \brief The element with the given index */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    T_Element const & operator[] (int i) const noexcept { return m_elements[i]; }

    /**
     * \brief Find the last element whose field starts at or before z
     *
     * Together with reaches, this finds all elements with a field between z_min and z_max:
     *
     *     for (int i = elements.find_last(z_max); elements.reaches(i, z_min); --i)
     *
     * This can include elements that end before z_min, whose field is zero there.
     *
     * @param[in] z the location in the lab frame
     * @return the index of the element, -1 if there is none
     */
    // Not inlined to keep the particle push kernels small. Otherwise, nvcc no longer inlines
    // the kernel body with external fields, which makes it more than two times slower.
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_NO_INLINE
    int find_last (amrex::ParticleReal const z) const noexcept
    {
        int first = 0;
        int last = m_size;
        while (first < last) {
            int const middle = first + (last - first)/2;
            if (m_elements[middle].field_start() <= z) {
                first = middle + 1;
            } else {
                last = middle;
            }
        }
        return first - 1;
    }

    /** \brief Whether the field of the element i, or of any element before it, ends at or after z */
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool reaches (int const i, amrex::ParticleReal const z) const noexcept
    {
        return i >= 0 && m_max_field_end[i] >= z;
    }
};

/**
 * \brief All elements of one type in the lattice, sorted by the start of their fields
 *
 * The fields of the elements can overlap.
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
     * \brief Add an element
     *
     * @param[in] name the name of the element in the inputs
     * @param[in] element the element
     */
    void push_back (std::string name, T_Element const & element)
    {
        auto & elements = m_elements.host();
        auto & max_field_end = m_max_field_end.host();

        // Insert the element after the ones whose fields start before or at the same location
        auto const position = std::upper_bound(elements.begin(), elements.end(), element,
            [](T_Element const & a, T_Element const & b) { return a.field_start() < b.field_start(); });
        auto const index = position - elements.begin();
        elements.insert(position, element);
        m_names.insert(m_names.begin() + index, std::move(name));

        max_field_end.resize(elements.size());
        amrex::ParticleReal field_end = std::numeric_limits<amrex::ParticleReal>::lowest();
        for (std::size_t i = 0; i < elements.size(); ++i) {
            field_end = std::max(field_end, elements[i].field_end());
            max_field_end[i] = field_end;
        }
    }

    /** \brief The number of elements */
    [[nodiscard]] int size () const { return static_cast<int>(m_names.size()); }

    /** \brief Whether there are no elements */
    [[nodiscard]] bool empty () const { return m_names.empty(); }

    /** \brief The names of the elements, in the same order as the elements */
    [[nodiscard]] std::vector<std::string> const & names () const { return m_names; }

    /**
     * \brief Get a view of the elements on the device
     *
     * This first copies the elements to the device if they changed on the host.
     * The view is valid until the elements are next changed on the host,
     * which can reallocate the device memory. Do not keep it beyond that.
     */
    [[nodiscard]] LatticeElementTableView<T_Element> device_view () const
    {
        return {m_elements.device_const().data(), m_max_field_end.device_const().data(), size()};
    }

private:
    amrex::Gpu::TrackedVector<T_Element> m_elements;
    /* The largest field end of each element and all elements before it, to know when to stop the search */
    amrex::Gpu::TrackedVector<amrex::ParticleReal> m_max_field_end;
    std::vector<std::string> m_names;
};

#endif // WARPX_ACCELERATORLATTICE_LATTICEELEMENTS_LATTICEELEMENTTABLE_H_
