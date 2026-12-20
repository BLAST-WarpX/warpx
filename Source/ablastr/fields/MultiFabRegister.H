/* Copyright 2024 The ABLASTR Community
 *
 * This file is part of ABLASTR.
 *
 * License: BSD-3-Clause-LBNL
 * Authors: Axel Huebl
 */
#ifndef ABLASTR_FIELDS_MF_REGISTER_H
#define ABLASTR_FIELDS_MF_REGISTER_H

#include <AMReX_BaseFwd.H>
#include <AMReX_Enum.H>
#include <AMReX_Extension.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>


namespace
{
    // type trait helpers in lieu of an amrex::is_amrex_enum
    template <typename, typename = std::void_t<>>
    struct is_castable_to_string : std::false_type {};

    template <typename T>
    struct is_castable_to_string<T, std::void_t<decltype(static_cast<std::string>(std::declval<T>()))>> : std::true_type {};

    /** helper to either cast a string/char array to string to query an AMREX_ENUM */
    template<typename T>
    std::string getExtractedName (T name)
    {
        if constexpr(is_castable_to_string<T>())
        {
            // already a unique string key
            return std::string(std::move(name));
        } else
        {
            // user-defined AMREX_ENUM or compile error
            return amrex::getEnumNameString(name);
        }
    }
}

namespace ablastr::fields
{
    /** Components (base vector directions) of vector/tensor fields.
     *
     * Because of different staggering, the components of vector/tensor fields are stored
     * in separate (i)MultiFab.
     *
     * Cartesian: always x,y,z in any ND
     * RZ: r,t(heta),z (r,z over azimuthal modes)
     * RCylinder: r,t(heta),z
     * RSphere: r,t(heta),p(hi)
     * @see https://warpx.readthedocs.io/en/latest/developers/dimensionality.html
     *
     * @todo: synchronize with AMReX "enum class Direction"
     */
    class Direction
    {
        int dir = 0;

        /** std::string_view{nullptr} is undefined behavior (strlen), so throw instead */
        static constexpr std::string_view checked_string_view (char const * c)
        {
            if (c == nullptr) {
                throw std::runtime_error("invalid direction: nullptr");
            }
            return std::string_view{c};
        }

    public:
        constexpr explicit Direction (int d) : dir(d)
        {
            // vector/tensor fields have three components in all dimensionalities
            if (d < 0 || d > 2) {
                throw std::runtime_error("invalid direction: " + std::to_string(d));
            }
        }

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
        static const Direction r;
        static const Direction theta;

        static constexpr std::string_view r_string = "r";
        static constexpr std::string_view theta_string = "theta";
#endif
#if defined(WARPX_DIM_RSPHERE)
        static const Direction phi;

        static constexpr std::string_view phi_string = "phi";
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
        static const Direction x;
        static const Direction y;

        static constexpr std::string_view x_string = "x";
        static constexpr std::string_view y_string = "y";
#endif
#if !defined(WARPX_DIM_RSPHERE)
        static const Direction z;

        static constexpr std::string_view z_string = "z";
#endif

        bool operator<(const Direction& other) const
        {
            return this->dir < other.dir;
        }

        operator std::string() const // NOLINT(google-explicit-constructor)
        {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            if (dir == r) { return std::string{r_string}; }
            if (dir == theta) { return std::string{theta_string}; }
#endif
#if defined(WARPX_DIM_RSPHERE)
            if (dir == phi) { return std::string{phi_string}; }
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
            if (dir == x) { return std::string{x_string}; }
            if (dir == y) { return std::string{y_string}; }
#endif
#if !defined(WARPX_DIM_RSPHERE)
            if (dir == z) { return std::string{z_string}; }
#endif
            throw std::runtime_error("invalid direction: " + std::to_string(dir));
            return std::to_string(dir);
        }

        constexpr Direction (const std::string_view sv) : // NOLINT(google-explicit-constructor)
            dir{-1}
        {
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
            if (sv == r_string) { dir = r; }
            if (sv == theta_string) { dir = theta; }
#endif
#if defined(WARPX_DIM_RSPHERE)
            if (sv == phi_string) { dir = phi; }
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
            if (sv == x_string) { dir = x; }
            if (sv == y_string) { dir = y; }
#endif
#if !defined(WARPX_DIM_RSPHERE)
            if (sv == z_string) { dir = z; }
#endif

            if (dir == -1) {
                throw std::runtime_error("invalid direction: " + std::string{sv});
            }
        }

        // e.g., std::string{"x"}
        //   needed for implicit conversion: std::string -> std::string_view -> Direction would
        //   be two user-defined conversions
        Direction (std::string const & s) : // NOLINT(google-explicit-constructor)
            Direction{std::string_view{s}}
        {}

        // e.g., "x"
        //   needed for implicit conversion, same as above
        constexpr Direction (char const * c) : // NOLINT(google-explicit-constructor)
            Direction{checked_string_view(c)}
        {}

        // e.g., 'x'
        //   deleted, because a char would otherwise promote silently to Direction (int)
        Direction (char) = delete;

        // e.g., nullptr
        //   deleted, so a literal nullptr fails at compile time instead of at runtime
        Direction (std::nullptr_t) = delete;

        /* TODO: just temporary int compatibility */
        constexpr operator int() const { return dir; } // NOLINT(google-explicit-constructor)

    };

#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    inline constexpr Direction Direction::r = Direction{0};
    inline constexpr Direction Direction::theta = Direction{1};
#endif
#if defined(WARPX_DIM_RSPHERE)
    inline constexpr Direction Direction::phi = Direction{2};
#endif

#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
    inline constexpr Direction Direction::x = Direction{0};
    inline constexpr Direction Direction::y = Direction{1};
#endif

#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z) || defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
    inline constexpr Direction Direction::z = Direction{2};
#endif

    /** A scalar field (a MultiFab)
     *
     * Note: might still have components, e.g., for copies at different times.
     */
    using ScalarField = amrex::MultiFab*;

    /** A read-only scalar field (a MultiFab)
     *
     * Note: might still have components, e.g., for copies at different times.
     */
    using ConstScalarField = amrex::MultiFab const *;

    /** A vector field of three MultiFab
     */
    //using VectorField = ablastr::utils::ConstMap<Direction, amrex::MultiFab *>;
    using VectorField = std::array<amrex::MultiFab *, 3>;

    /** A read-only vector field of three MultiFab
     */
    //using VectorField = ablastr::utils::ConstMap<Direction, amrex::MultiFab const *>;
    using ConstVectorField = std::array<amrex::MultiFab const *, 3>;

    /** A multi-level scalar field
     */
    using MultiLevelScalarField = amrex::Vector<ScalarField>;

    /** A read-only multi-level scalar field
     */
    using ConstMultiLevelScalarField = amrex::Vector<ConstScalarField>;

    /** A multi-level vector field
    */
    using MultiLevelVectorField = amrex::Vector<VectorField>;

    /** A read-only multi-level vector field
    */
    using ConstMultiLevelVectorField = amrex::Vector<ConstVectorField>;

    /** A scalar integer field (an iMultiFab), e.g., flags or masks
     */
    using iScalarField = amrex::iMultiFab*;

    /** A read-only scalar integer field (an iMultiFab)
     */
    using ConstiScalarField = amrex::iMultiFab const *;

    /** A vector integer field of three iMultiFab
     */
    using iVectorField = std::array<amrex::iMultiFab *, 3>;

    /** A read-only vector integer field of three iMultiFab
     */
    using ConstiVectorField = std::array<amrex::iMultiFab const *, 3>;

    /** A multi-level scalar integer field
     */
    using MultiLeveliScalarField = amrex::Vector<iScalarField>;

    /** A read-only multi-level scalar integer field
     */
    using ConstMultiLeveliScalarField = amrex::Vector<ConstiScalarField>;

    /** A multi-level vector integer field
     */
    using MultiLeveliVectorField = amrex::Vector<iVectorField>;

    /** A read-only multi-level vector integer field
     */
    using ConstMultiLeveliVectorField = amrex::Vector<ConstiVectorField>;

    /** A class to control the lifetime and properties of a MultiFab or iMultiFab (field).
     *
     * This class is used to own the lifetime of an amrex::MultiFab or amrex::iMultiFab
     * and to store associated information around it regarding unique naming,
     * scalar/vector/tensor properties, aliasing, load balancing, etc.
     */
    struct MultiFabOwner
    {
        /** owned (i)MultiFab */
        std::variant<amrex::MultiFab, amrex::iMultiFab> m_mf;

        /** Components (base vector directions) of this MultiFab */
        std::optional<Direction> m_dir = std::nullopt;

        /** the MR level of this (i)MultiFab */
        int m_level = 0;

        /** remake distribution map on load balance, @see amrex::AmrCore::RemakeLevel */
        bool m_remake = true;

        /** redistribute on @see amrex::AmrCore::RemakeLevel */
        bool m_redistribute_on_remake = true;

        /** whether to include in checkpoint/restart */
        bool m_checkpoint_restart = false;

        /** if m_mf is a non-owning alias, this string tracks the name of the owner */
        std::string m_owner;

        /** Is this part of a vector/tensor? */
        AMREX_INLINE
        bool
        is_vector () const { return m_dir.has_value(); }

        /** Is this an alias MultiFab?
         *
         * If yes, that means we do not own the memory.
         */
        AMREX_INLINE
        bool
        is_alias () const { return !m_owner.empty(); }

        /** Is this an integer field (iMultiFab)? */
        AMREX_INLINE
        bool
        is_imultifab () const { return std::holds_alternative<amrex::iMultiFab>(m_mf); }
    };

    /** This is a register of fields aka amrex::MultiFabs and amrex::iMultiFabs.
     *
     * This is owned by a simulation instance. All used fields should be registered here.
     * Internally, this contains @see MultiFabOwner values.
     *
     * MultiFabs and iMultiFabs share one set of names: a name (with its direction and
     * MR level) can be registered only once, either as a MultiFab or as an iMultiFab.
     * Functions with an "i" prefix (ialloc_init, iget, ...) create and return iMultiFabs.
     * Functions that only need the name (has, erase, ...) work for both.
     */
    struct MultiFabRegister
    {
        // Avoid accidental copies when passing to member functions
        MultiFabRegister() = default;
        MultiFabRegister(MultiFabRegister const &) = delete;
        MultiFabRegister(MultiFabRegister&&) = delete;
        MultiFabRegister& operator=(MultiFabRegister const &) = delete;
        MultiFabRegister& operator=(MultiFabRegister&&) = delete;
        ~MultiFabRegister() = default;

        /** Allocate and optionally initialize a MultiFab (field)
         *
         * This registers a new MultiFab under a unique name, allocates it and
         * optionally assigns it an initial value.
         *
         * @param name a unique name for this field
         * @param level the MR level to represent
         * @param ba the list of boxes to cover the field
         * @param dm the distribution mapping for load balancing with MPI
         * @param ncomp the number of components of the field (all with the same staggering)
         * @param ngrow the number of guard (ghost, halo) cells
         * @param initial_value the optional initial value
         * @param remake follow the default domain decomposition of the simulation
         * @param redistribute_on_remake redistribute on @see amrex::AmrCore::RemakeLevel
         * @param checkpoint_restart whether to include in checkpoint/restart
         * @return pointer to newly allocated MultiFab
         */
        template<typename T>
        amrex::MultiFab*
        alloc_init (
            T name,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<amrex::Real const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        )
        {
            return internal_alloc_init(
                getExtractedName(std::move(name)),
                level,
                ba,
                dm,
                ncomp,
                ngrow,
                initial_value,
                remake,
                redistribute_on_remake,
                checkpoint_restart
            );
        }

        /** Allocate and optionally initialize a MultiFab (field)
         *
         * This registers a new MultiFab under a unique name, allocates it and
         * optionally assigns it an initial value.
         *
         * @param name a unique name for this field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level to represent
         * @param ba the list of boxes to cover the field
         * @param dm the distribution mapping for load balancing with MPI
         * @param ncomp the number of components of the field (all with the same staggering)
         * @param ngrow the number of guard (ghost, halo) cells
         * @param initial_value the optional initial value
         * @param remake follow the default domain decomposition of the simulation
         * @param redistribute_on_remake redistribute on @see amrex::AmrCore::RemakeLevel
         * @param checkpoint_restart whether to include in checkpoint/restart
         * @return pointer to newly allocated MultiFab
         */
        template<typename T>
        amrex::MultiFab*
        alloc_init (
            T name,
            Direction dir,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<amrex::Real const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        )
        {
            return internal_alloc_init(
                getExtractedName(std::move(name)),
                dir,
                level,
                ba,
                dm,
                ncomp,
                ngrow,
                initial_value,
                remake,
                redistribute_on_remake,
                checkpoint_restart
            );
        }

        /** Allocate and optionally initialize an iMultiFab (integer field)
         *
         * This registers a new iMultiFab under a unique name, allocates it and
         * optionally assigns it an initial value.
         *
         * @param name a unique name for this field
         * @param level the MR level to represent
         * @param ba the list of boxes to cover the field
         * @param dm the distribution mapping for load balancing with MPI
         * @param ncomp the number of components of the field (all with the same staggering)
         * @param ngrow the number of guard (ghost, halo) cells
         * @param initial_value the optional initial value
         * @param remake follow the default domain decomposition of the simulation
         * @param redistribute_on_remake redistribute on @see amrex::AmrCore::RemakeLevel
         * @param checkpoint_restart whether to include in checkpoint/restart
         * @return pointer to newly allocated iMultiFab
         */
        template<typename T>
        amrex::iMultiFab*
        ialloc_init (
            T name,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<int const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        )
        {
            return internal_ialloc_init(
                getExtractedName(std::move(name)),
                level,
                ba,
                dm,
                ncomp,
                ngrow,
                initial_value,
                remake,
                redistribute_on_remake,
                checkpoint_restart
            );
        }

        /** Allocate and optionally initialize an iMultiFab (integer field)
         *
         * This registers a new iMultiFab under a unique name, allocates it and
         * optionally assigns it an initial value.
         *
         * @param name a unique name for this field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level to represent
         * @param ba the list of boxes to cover the field
         * @param dm the distribution mapping for load balancing with MPI
         * @param ncomp the number of components of the field (all with the same staggering)
         * @param ngrow the number of guard (ghost, halo) cells
         * @param initial_value the optional initial value
         * @param remake follow the default domain decomposition of the simulation
         * @param redistribute_on_remake redistribute on @see amrex::AmrCore::RemakeLevel
         * @param checkpoint_restart whether to include in checkpoint/restart
         * @return pointer to newly allocated iMultiFab
         */
        template<typename T>
        amrex::iMultiFab*
        ialloc_init (
            T name,
            Direction dir,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<int const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        )
        {
            return internal_ialloc_init(
                getExtractedName(std::move(name)),
                dir,
                level,
                ba,
                dm,
                ncomp,
                ngrow,
                initial_value,
                remake,
                redistribute_on_remake,
                checkpoint_restart
            );
        }

        /** Create an alias of a MultiFab (field)
         *
         * Registers a new name for an existing MultiFab (field) and optionally assigning
         * a value.
         *
         * @param new_name new name
         * @param alias_name owner name to alias
         * @param level the MR level to represent
         * @param initial_value the optional value to assign
         * @return the newly aliased MultiFab
         */
        template<typename N, typename A>
        amrex::MultiFab*
        alias_init (
            N new_name,
            A alias_name,
            int level,
            std::optional<amrex::Real const> initial_value = std::nullopt
        )
        {
            return internal_alias_init(
                getExtractedName(new_name),
                getExtractedName(alias_name),
                level,
                initial_value
            );
        }

        /** Create an alias of a MultiFab (field)
         *
         * Registers a new name for an existing MultiFab (field) and optionally assigning
         * a value.
         *
         * @param new_name new name
         * @param alias_name owner name to alias
         * @param dir the field component for vector fields ("direction" of the unit vector) both in the alias and aliased
         * @param level the MR level to represent
         * @param initial_value the optional value to assign
         * @return the newly aliased MultiFab
         */
        template<typename N, typename A>
        amrex::MultiFab*
        alias_init (
            N new_name,
            A alias_name,
            Direction dir,
            int level,
            std::optional<amrex::Real const> initial_value = std::nullopt
        )
        {
            return internal_alias_init(
                getExtractedName(new_name),
                getExtractedName(alias_name),
                dir,
                level,
                initial_value
            );
        }

        /** Create an alias of an iMultiFab (integer field)
         *
         * Registers a new name for an existing iMultiFab (integer field) and optionally assigning
         * a value.
         *
         * @param new_name new name
         * @param alias_name owner name to alias
         * @param level the MR level to represent
         * @param initial_value the optional value to assign
         * @return the newly aliased iMultiFab
         */
        template<typename N, typename A>
        amrex::iMultiFab*
        ialias_init (
            N new_name,
            A alias_name,
            int level,
            std::optional<int const> initial_value = std::nullopt
        )
        {
            return internal_ialias_init(
                getExtractedName(std::move(new_name)),
                getExtractedName(std::move(alias_name)),
                level,
                initial_value
            );
        }

        /** Create an alias of an iMultiFab (integer field)
         *
         * Registers a new name for an existing iMultiFab (integer field) and optionally assigning
         * a value.
         *
         * @param new_name new name
         * @param alias_name owner name to alias
         * @param dir the field component for vector fields ("direction" of the unit vector) both in the alias and aliased
         * @param level the MR level to represent
         * @param initial_value the optional value to assign
         * @return the newly aliased iMultiFab
         */
        template<typename N, typename A>
        amrex::iMultiFab*
        ialias_init (
            N new_name,
            A alias_name,
            Direction dir,
            int level,
            std::optional<int const> initial_value = std::nullopt
        )
        {
            return internal_ialias_init(
                getExtractedName(std::move(new_name)),
                getExtractedName(std::move(alias_name)),
                dir,
                level,
                initial_value
            );
        }

        /** Check if a scalar MultiFab or iMultiFab (field) is registered.
         *
         * Since names are unique across MultiFabs and iMultiFabs, use
         * @see is_imultifab to find out which of the two a field is.
         *
         * @param name the name to check if registered
         * @param level the MR level to check
         * @return true if contained, otherwise false
         */
        template<typename T>
        [[nodiscard]] bool
        has (
            T name,
            int level
        ) const
        {
            return internal_has(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Check if a MultiFab or iMultiFab that is part of a vector/tensor field is registered.
         *
         * @param name the name to check if registered
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level to check
         * @return true if contained, otherwise false
         */
        template<typename T>
        [[nodiscard]] bool
        has (
            T name,
            Direction dir,
            int level
        ) const
        {
            return internal_has(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Check if a MultiFab or iMultiFab vector field is registered.
         *
         * @param name the name to check if registered
         * @param level the MR level to check
         * @return true if contained, otherwise false
         */
        template<typename T>
        [[nodiscard]] bool
        has_vector (
            T name,
            int level
        ) const
        {
            return internal_has_vector(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Check if a registered scalar field is an iMultiFab (integer field).
         *
         * This throws a runtime error if the requested field is not present.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return true for an iMultiFab, false for a MultiFab
         */
        template<typename T>
        [[nodiscard]] bool
        is_imultifab (
            T name,
            int level
        ) const
        {
            return internal_is_imultifab(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Check if a registered field that is part of a vector/tensor field is an iMultiFab (integer field).
         *
         * This throws a runtime error if the requested field is not present.
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return true for an iMultiFab, false for a MultiFab
         */
        template<typename T>
        [[nodiscard]] bool
        is_imultifab (
            T name,
            Direction dir,
            int level
        ) const
        {
            return internal_is_imultifab(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Return a scalar MultiFab (field).
         *
         * This throws a runtime error if the requested field is not present or is an iMultiFab.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return a non-owning pointer to the MultiFab (field)
         */
        template<typename T>
        [[nodiscard]] amrex::MultiFab*
        get (
            T name,
            int level
        )
        {
            return internal_get(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Return a MultiFab that is part of a vector/tensor field.
         *
         * This throws a runtime error if the requested field is not present or is an iMultiFab.
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return a non-owning pointer to the MultiFab (field)
         */
        template<typename T>
        [[nodiscard]] amrex::MultiFab*
        get (
            T name,
            Direction dir,
            int level
        )
        {
            return internal_get(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Return a scalar MultiFab (field).
         *
         * This throws a runtime error if the requested field is not present or is an iMultiFab.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return a non-owning pointer to the MultiFab (field)
         */
        template<typename T>
        [[nodiscard]] amrex::MultiFab const *
        get (
            T name,
            int level
        ) const
        {
            return internal_get(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Return a MultiFab that is part of a vector/tensor field.
         *
         * This throws a runtime error if the requested field is not present or is an iMultiFab.
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return a non-owning pointer to the MultiFab (field)
         */
        template<typename T>
        [[nodiscard]] amrex::MultiFab const *
        get (
            T name,
            Direction dir,
            int level
        ) const
        {
            return internal_get(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Return a scalar iMultiFab (integer field).
         *
         * This throws a runtime error if the requested field is not present or is a MultiFab.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return a non-owning pointer to the iMultiFab (integer field)
         */
        template<typename T>
        [[nodiscard]] amrex::iMultiFab*
        iget (
            T name,
            int level
        )
        {
            return internal_iget(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Return an iMultiFab that is part of a vector/tensor integer field.
         *
         * This throws a runtime error if the requested field is not present or is a MultiFab.
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return a non-owning pointer to the iMultiFab (integer field)
         */
        template<typename T>
        [[nodiscard]] amrex::iMultiFab*
        iget (
            T name,
            Direction dir,
            int level
        )
        {
            return internal_iget(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Return a scalar iMultiFab (integer field).
         *
         * This throws a runtime error if the requested field is not present or is a MultiFab.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return a non-owning pointer to the iMultiFab (integer field)
         */
        template<typename T>
        [[nodiscard]] amrex::iMultiFab const *
        iget (
            T name,
            int level
        ) const
        {
            return internal_iget(
                getExtractedName(std::move(name)),
                level
            );
        }

        /** Return an iMultiFab that is part of a vector/tensor integer field.
         *
         * This throws a runtime error if the requested field is not present or is a MultiFab.
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return a non-owning pointer to the iMultiFab (integer field)
         */
        template<typename T>
        [[nodiscard]] amrex::iMultiFab const *
        iget (
            T name,
            Direction dir,
            int level
        ) const
        {
            return internal_iget(
                getExtractedName(std::move(name)),
                dir,
                level
            );
        }

        /** Return the MultiFab of a scalar field on all MR levels.
         *
         * This throws a runtime error if the requested field is not present.
         *
         * @param name the name of the field
         * @param finest_level the highest MR level to return
         * @param skip_level_0 return a nullptr for level 0
         * @return non-owning pointers to the MultiFab (field) on all levels
         */
        //@{
        template<typename T>
        [[nodiscard]] MultiLevelScalarField
        get_mr_levels (
            T name,
            int finest_level,
            bool skip_level_0=false
        )
        {
            return internal_get_mr_levels(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        template<typename T>
        [[nodiscard]] ConstMultiLevelScalarField
        get_mr_levels (
            T name,
            int finest_level,
            bool skip_level_0=false
        ) const
        {
            return internal_get_mr_levels(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        //@}

        /** Return the iMultiFab of a scalar integer field on all MR levels.
         *
         * This throws a runtime error if the requested field is not present or is a MultiFab.
         *
         * @param name the name of the field
         * @param finest_level the highest MR level to return
         * @param skip_level_0 return a nullptr for level 0
         * @return non-owning pointers to the iMultiFab (integer field) on all levels
         */
        //@{
        template<typename T>
        [[nodiscard]] MultiLeveliScalarField
        iget_mr_levels (
            T name,
            int finest_level,
            bool skip_level_0=false
        )
        {
            return internal_iget_mr_levels(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        template<typename T>
        [[nodiscard]] ConstMultiLeveliScalarField
        iget_mr_levels (
            T name,
            int finest_level,
            bool skip_level_0=false
        ) const
        {
            return internal_iget_mr_levels(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        //@}

        /** title
         *
         * Same as get above, but returns all levels for a name.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return non-owning pointers to all components of a vector field
         */
        //@{
        template<typename T>
        [[nodiscard]] VectorField
        get_alldirs  (
            T name,
            int level
        )
        {
            return internal_get_alldirs(
                getExtractedName(std::move(name)),
                level
            );
        }
        template<typename T>
        [[nodiscard]] ConstVectorField
        get_alldirs  (
            T name,
            int level
        ) const
        {
            return internal_get_alldirs(
                getExtractedName(std::move(name)),
                level
            );
        }
        //@}

        /** Return all components of a vector integer field.
         *
         * Same as iget above, but returns all directions for a name.
         *
         * @param name the name of the field
         * @param level the MR level
         * @return non-owning pointers to all components of a vector integer field
         */
        //@{
        template<typename T>
        [[nodiscard]] iVectorField
        iget_alldirs  (
            T name,
            int level
        )
        {
            return internal_iget_alldirs(
                getExtractedName(std::move(name)),
                level
            );
        }
        template<typename T>
        [[nodiscard]] ConstiVectorField
        iget_alldirs  (
            T name,
            int level
        ) const
        {
            return internal_iget_alldirs(
                getExtractedName(std::move(name)),
                level
            );
        }
        //@}

        /** Return a vector field on all MR levels.
         *
         * Out loop: MR levels.
         * Inner loop: directions (components).
         *
         * @param name the name of the field
         * @param finest_level the highest MR level to return
         * @param skip_level_0 return a nullptr for level 0
         * @return non-owning pointers to all components of a vector field on all MR levels
         */
        //@{
        template<typename T>
        [[nodiscard]] MultiLevelVectorField
        get_mr_levels_alldirs (
            T name,
            int finest_level,
            bool skip_level_0=false
        )
        {
            return internal_get_mr_levels_alldirs(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        template<typename T>
        [[nodiscard]] ConstMultiLevelVectorField
        get_mr_levels_alldirs (
            T name,
            int finest_level,
            bool skip_level_0=false
        ) const
        {
            return internal_get_mr_levels_alldirs(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        //@}

        /** Return a vector integer field on all MR levels.
         *
         * Out loop: MR levels.
         * Inner loop: directions (components).
         *
         * @param name the name of the field
         * @param finest_level the highest MR level to return
         * @param skip_level_0 return a nullptr for level 0
         * @return non-owning pointers to all components of a vector integer field on all MR levels
         */
        //@{
        template<typename T>
        [[nodiscard]] MultiLeveliVectorField
        iget_mr_levels_alldirs (
            T name,
            int finest_level,
            bool skip_level_0=false
        )
        {
            return internal_iget_mr_levels_alldirs(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        template<typename T>
        [[nodiscard]] ConstMultiLeveliVectorField
        iget_mr_levels_alldirs (
            T name,
            int finest_level,
            bool skip_level_0=false
        ) const
        {
            return internal_iget_mr_levels_alldirs(
                getExtractedName(std::move(name)),
                finest_level,
                skip_level_0
            );
        }
        //@}

        /** List the internal names of all registered fields.
         *
         * This includes both MultiFabs and iMultiFabs.
         *
         * @return all currently allocated and registered fields
         */
        [[nodiscard]] std::vector<std::string>
        list () const;

        /** Deallocate and remove a scalar field (MultiFab or iMultiFab).
         *
         * @param name the name of the field
         * @param level the MR level
         */
        template<typename T>
        void
        erase (
            T name,
            int level
        )
        {
            internal_erase(getExtractedName(std::move(name)), level);
        }

        /** Deallocate and remove a vector field component (MultiFab or iMultiFab).
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         */
        template<typename T>
        void
        erase (
            T name,
            Direction dir,
            int level
        )
        {
            internal_erase(getExtractedName(name), dir, level);
        }

        /** Erase all MultiFabs and iMultiFabs on a specific MR level.
         *
         * Calls @see erase for all (i)MultiFabs on a specific level.
         *
         * @param level the MR level to erase all (i)MultiFabs from
         */
        void
        clear_level (
            int level
        );

        /** Remake all (i)MultiFab with a new distribution mapping.
         *
         * If redistribute is true, we also copy from the old data into the new.
         *
         * @param other_level the MR level to erase all MultiFabs from
         * @param new_dm new distribution mapping
         */
        void
        remake_level (
            int other_level,
            amrex::DistributionMapping const & new_dm
        );

        /** Write out any (i)MultiFabs that are flagged checkpoint_restart to the checkpoint files
         *
         * @param level the MR level of the MF
         * @param dir the pathname to the checkpoint files
         */
        void
        write_checkpoints (
            int level,
            std::string const & dir
        );

        /** Read in any (i)MultiFabs that are flagged checkpoint_restart from the checkpoint files
         *
         * A flagged field whose file is absent from the checkpoint (e.g. a
         * checkpoint written before the field was flagged, or by a run with
         * a different set of flagged fields) is skipped rather than fatal,
         * so that older checkpoints remain restartable; the field keeps its
         * runtime initialization.
         *
         * @param level the MR level of the MF
         * @param dir the pathname to the checkpoint files
         */
        void
        read_restarts (
            int level,
            std::string const & dir
        );

        /** Create the register name of scalar field and MR level
         *
         * @param name the name of the field
         * @param level the MR level
         * @return internal name of the field in the register
         */
        [[nodiscard]] std::string
        mf_name (
            std::string name,
            int level
        ) const;

        /** Create the register name of vector field, component direction and MR level
         *
         * @param name the name of the field
         * @param dir the field component for vector fields ("direction" of the unit vector)
         * @param level the MR level
         * @return internal name of the field in the register
         */
        [[nodiscard]] std::string
        mf_name (
            std::string name,
            Direction dir,
            int level
        ) const;

        /** Temporary test function for legacy Python bindings */
        [[nodiscard]] bool
        internal_has (
            std::string const & internal_name
        );
        [[nodiscard]] amrex::MultiFab *
        internal_get (
            std::string const & internal_name
        );

    private:

        [[nodiscard]] amrex::MultiFab const *
        internal_get (
            std::string const & internal_name
        ) const;

        amrex::MultiFab*
        internal_alloc_init (
            std::string const & name,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<amrex::Real const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        );
        amrex::MultiFab*
        internal_alloc_init (
            std::string const & name,
            Direction dir,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<amrex::Real const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        );

        amrex::MultiFab*
        internal_alias_init (
            std::string const & new_name,
            std::string const & alias_name,
            int level,
            std::optional<amrex::Real const> initial_value = std::nullopt
        );
        amrex::MultiFab*
        internal_alias_init (
            std::string const & new_name,
            std::string const & alias_name,
            Direction dir,
            int level,
            std::optional<amrex::Real const> initial_value = std::nullopt
        );

        amrex::iMultiFab*
        internal_ialloc_init (
            std::string const & name,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<int const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        );
        amrex::iMultiFab*
        internal_ialloc_init (
            std::string const & name,
            Direction dir,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<int const> initial_value = std::nullopt,
            bool remake = true,
            bool redistribute_on_remake = true,
            bool checkpoint_restart = false
        );

        amrex::iMultiFab*
        internal_ialias_init (
            std::string const & new_name,
            std::string const & alias_name,
            int level,
            std::optional<int const> initial_value = std::nullopt
        );
        amrex::iMultiFab*
        internal_ialias_init (
            std::string const & new_name,
            std::string const & alias_name,
            Direction dir,
            int level,
            std::optional<int const> initial_value = std::nullopt
        );

        [[nodiscard]] bool
        internal_has (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] bool
        internal_has (
            std::string const & name,
            Direction dir,
            int level
        ) const;
        [[nodiscard]] bool
        internal_has_vector (
            std::string const & name,
            int level
        ) const;

        [[nodiscard]] bool
        internal_is_imultifab (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] bool
        internal_is_imultifab (
            std::string const & name,
            Direction dir,
            int level
        ) const;

        [[nodiscard]] amrex::MultiFab *
        internal_get (
            std::string const & name,
            int level
        );
        [[nodiscard]] amrex::MultiFab const *
        internal_get (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] amrex::MultiFab *
        internal_get (
            std::string const & name,
            Direction dir,
            int level
        );
        [[nodiscard]] amrex::MultiFab const *
        internal_get (
            std::string const & name,
            Direction dir,
            int level
        ) const;
        [[nodiscard]] MultiLevelScalarField
        internal_get_mr_levels (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        );
        [[nodiscard]] ConstMultiLevelScalarField
        internal_get_mr_levels (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        ) const;
        [[nodiscard]] VectorField
        internal_get_alldirs (
            std::string const & name,
            int level
        );
        [[nodiscard]] ConstVectorField
        internal_get_alldirs (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] MultiLevelVectorField
        internal_get_mr_levels_alldirs (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        );
        [[nodiscard]] ConstMultiLevelVectorField
        internal_get_mr_levels_alldirs (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        ) const;

        [[nodiscard]] amrex::iMultiFab *
        internal_iget (
            std::string const & name,
            int level
        );
        [[nodiscard]] amrex::iMultiFab const *
        internal_iget (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] amrex::iMultiFab *
        internal_iget (
            std::string const & name,
            Direction dir,
            int level
        );
        [[nodiscard]] amrex::iMultiFab const *
        internal_iget (
            std::string const & name,
            Direction dir,
            int level
        ) const;
        [[nodiscard]] MultiLeveliScalarField
        internal_iget_mr_levels (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        );
        [[nodiscard]] ConstMultiLeveliScalarField
        internal_iget_mr_levels (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        ) const;
        [[nodiscard]] iVectorField
        internal_iget_alldirs (
            std::string const & name,
            int level
        );
        [[nodiscard]] ConstiVectorField
        internal_iget_alldirs (
            std::string const & name,
            int level
        ) const;
        [[nodiscard]] MultiLeveliVectorField
        internal_iget_mr_levels_alldirs (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        );
        [[nodiscard]] ConstMultiLeveliVectorField
        internal_iget_mr_levels_alldirs (
            std::string const & name,
            int finest_level,
            bool skip_level_0
        ) const;

        void
        internal_erase (
            std::string const & name,
            int level
        );
        void
        internal_erase (
            std::string const & name,
            Direction dir,
            int level
        );

        /** data storage: ownership and lifetime control */
        std::map<
            std::string,
            MultiFabOwner
        > m_mf_register;

      public:
        /** The directions of a vector field as stored in the simulation.
         *
         * Cartesian: always x,y,z in any ND
         * RZ: r,t(heta),z (r,z over azimuthal modes)
         * RCylinder: r,t(heta),z
         * RSphere: r,t(heta),p(hi)
         * @see https://warpx.readthedocs.io/en/latest/developers/dimensionality.html
         */
        static inline std::vector<Direction> m_all_dirs =
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
            {Direction::x, Direction::y, Direction::z};
#elif defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER)
            {Direction::r, Direction::theta, Direction::z};
#elif defined(WARPX_DIM_RSPHERE)
            {Direction::r, Direction::theta, Direction::phi};
#endif
    };

    /** Little temporary helper function to pass temporary MultiFabs as VectorField.
     *
     * @return pointers to externally managed vector field components (3 MultiFab)
     */
    VectorField
    a2m (
        std::array< std::unique_ptr<amrex::MultiFab>, 3 > const & old_vectorfield
    );

} // namespace ablastr::fields

#endif  // ABLASTR_FIELDS_MF_REGISTER_H
