/* Copyright 2024 The ABLASTR Community
 *
 * This file is part of ABLASTR.
 *
 * License: BSD-3-Clause-LBNL
 * Authors: Axel Huebl
 */
#include "MultiFabRegister.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_IntVect.H>
#include <AMReX_MakeType.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Vector.H>
#include <AMReX_VisMF.H>
#include <AMReX_iMultiFab.H>

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>


namespace ablastr::fields
{
    // Direction: implicit conversion from strings, e.g., in MultiFabRegister::get(name, "x", level)
    static_assert(std::is_convertible_v<char const *, Direction>);
    static_assert(std::is_convertible_v<std::string, Direction>);
    static_assert(std::is_convertible_v<std::string_view, Direction>);
    // Direction: a char must not promote silently to Direction (int), e.g., 'x' -> 120
    static_assert(!std::is_constructible_v<Direction, char>);
    // Direction: a literal nullptr must fail at compile time
    static_assert(!std::is_constructible_v<Direction, std::nullptr_t>);
    // Direction: string constructors are constexpr, so these also fail to compile if they recurse
#if defined(WARPX_DIM_RZ) || defined(WARPX_DIM_RCYLINDER) || defined(WARPX_DIM_RSPHERE)
    static_assert(int{Direction{"r"}} == int{Direction::r});
    static_assert(int{Direction{std::string_view{"theta"}}} == int{Direction::theta});
#endif
#if defined(WARPX_DIM_3D) || defined(WARPX_DIM_XZ) || defined(WARPX_DIM_1D_Z)
    static_assert(int{Direction{"x"}} == int{Direction::x});
    static_assert(int{Direction{std::string_view{"y"}}} == int{Direction::y});
#endif

    namespace
    {
        using Register = std::map<std::string, MultiFabOwner>;
        using FabVariant = decltype(MultiFabOwner::m_mf);

        /** Name prefix of the register functions for a field type, for error messages
         *
         * @tparam MF amrex::MultiFab or amrex::iMultiFab
         * @return "i" for iMultiFab (e.g., iget), empty for MultiFab (e.g., get)
         */
        template <typename MF>
        std::string
        fn_prefix ()
        {
            return std::is_same_v<MF, amrex::iMultiFab> ? "i" : "";
        }

        /** Describe the field type stored in a register entry, for error messages */
        std::string
        type_name (MultiFabOwner const & owner)
        {
            return owner.is_imultifab() ? "an iMultiFab" : "a MultiFab";
        }

        /** Look up a field in the register and check that it has the requested type
         *
         * @tparam MF amrex::MultiFab or amrex::iMultiFab
         * @tparam Map the register type, possibly const
         * @param reg the register
         * @param internal_name the internal name of the field in the register
         * @return non-owning pointer to the field, const if reg is const
         */
        template <typename MF, typename Map>
        auto *
        find_field (
            Map & reg,
            std::string const & internal_name
        )
        {
            auto const it = reg.find(internal_name);
            if (it == reg.end()) {
                throw std::runtime_error(
                    "MultiFabRegister::" + fn_prefix<MF>() + "get name does not exist in register: " + internal_name);
            }
            auto * mf = std::get_if<MF>(&it->second.m_mf);
            if (mf == nullptr) {
                std::string const other_fn = std::is_same_v<MF, amrex::iMultiFab> ? "get" : "iget";
                throw std::runtime_error(
                    "MultiFabRegister::" + fn_prefix<MF>() + "get failed because " + internal_name +
                    " is " + type_name(it->second) + ", use " + other_fn + " instead.");
            }
            return mf;
        }

        /** Check if a registered field is an iMultiFab
         *
         * @param reg the register
         * @param internal_name the internal name of the field in the register
         * @return true for an iMultiFab, false for a MultiFab
         */
        bool
        is_imultifab_impl (
            Register const & reg,
            std::string const & internal_name
        )
        {
            auto const it = reg.find(internal_name);
            if (it == reg.end()) {
                throw std::runtime_error(
                    "MultiFabRegister::is_imultifab name does not exist in register: " + internal_name);
            }
            return it->second.is_imultifab();
        }

        /** Allocate, register and optionally initialize a MultiFab or iMultiFab
         *
         * @tparam MF amrex::MultiFab or amrex::iMultiFab
         * @see MultiFabRegister::alloc_init for the other parameters
         * @param reg the register
         * @param internal_name the internal name of the field in the register
         * @param dir the field component for vector fields, std::nullopt for scalar fields
         * @return pointer to newly allocated field
         */
        template <typename MF>
        MF *
        alloc_init_impl (
            Register & reg,
            std::string const & internal_name,
            std::optional<Direction> dir,
            int level,
            amrex::BoxArray const & ba,
            amrex::DistributionMapping const & dm,
            int ncomp,
            amrex::IntVect const & ngrow,
            std::optional<typename MF::value_type const> initial_value,
            bool remake,
            bool redistribute_on_remake,
            bool checkpoint_restart
        )
        {
            std::string const fn = "MultiFabRegister::" + fn_prefix<MF>() + "alloc_init";

            // checks: MultiFabs and iMultiFabs share the same names
            if (auto const existing = reg.find(internal_name); existing != reg.end()) {
                throw std::runtime_error(
                    fn + " failed because " + internal_name + " already exists as " +
                    type_name(existing->second) + ".");
            }

            // allocate
            const auto tag = amrex::MFInfo().SetTag(internal_name);
            auto [it, success] = reg.emplace(
                internal_name,
                MultiFabOwner{
                    FabVariant{std::in_place_type<MF>, ba, dm, ncomp, ngrow, tag},
                    dir,
                    level,
                    remake,
                    redistribute_on_remake,
                    checkpoint_restart,
                    ""   // we own the memory
                }
            );
            if (!success) {
                throw std::runtime_error(fn + " failed for " + internal_name);
            }

            // a shorthand alias for the code below
            MF & mf = std::get<MF>(it->second.m_mf);

            // initialize with value
            if (initial_value) {
                mf.setVal(*initial_value);
            }

            return &mf;
        }

        /** Register a new name for an existing MultiFab or iMultiFab
         *
         * @tparam MF amrex::MultiFab or amrex::iMultiFab, must match the type of the aliased field
         * @see MultiFabRegister::alias_init for the other parameters
         * @param reg the register
         * @param internal_new_name the internal name of the new alias in the register
         * @param internal_alias_name the internal name of the aliased field in the register
         * @param dir the field component for vector fields, std::nullopt for scalar fields
         * @return the newly aliased field
         */
        template <typename MF>
        MF *
        alias_init_impl (
            Register & reg,
            std::string const & internal_new_name,
            std::string const & internal_alias_name,
            std::optional<Direction> dir,
            int level,
            std::optional<typename MF::value_type const> initial_value
        )
        {
            std::string const fn = "MultiFabRegister::" + fn_prefix<MF>() + "alias_init";

            // checks
            if (auto const existing = reg.find(internal_new_name); existing != reg.end()) {
                throw std::runtime_error(
                    fn + " failed because " + internal_new_name + " already exists as " +
                    type_name(existing->second) + ".");
            }
            auto const alias_it = reg.find(internal_alias_name);
            if (alias_it == reg.end()) {
                throw std::runtime_error(
                    fn + " failed because " + internal_alias_name + " does not exist.");
            }

            // references to std::map elements stay valid when other elements are inserted
            MultiFabOwner const & alias = alias_it->second;
            MF const * mf_alias = std::get_if<MF>(&alias.m_mf);
            if (mf_alias == nullptr) {
                throw std::runtime_error(
                    fn + " failed because " + internal_alias_name + " is " + type_name(alias) + ".");
            }

            // An alias of an alias shares the data of the owning field, so track that owner:
            // remake_level updates the aliases in name order and would otherwise alias the
            // freed data of an alias that is not updated yet.
            std::string const & internal_owner_name = alias.is_alias() ? alias.m_owner : internal_alias_name;

            // allocate
            auto [it, success] = reg.emplace(
                internal_new_name,
                MultiFabOwner{
                    FabVariant{std::in_place_type<MF>, *mf_alias, amrex::make_alias, 0, mf_alias->nComp()},
                    dir,
                    level,
                    alias.m_remake,
                    alias.m_redistribute_on_remake,
                    alias.m_checkpoint_restart,
                    internal_owner_name
                }
            );
            if (!success) {
                throw std::runtime_error(fn + " failed for " + internal_new_name);
            }

            // a shorthand alias for the code below
            MF & mf = std::get<MF>(it->second.m_mf);

            // initialize with value
            if (initial_value) {
                mf.setVal(*initial_value);
            }

            return &mf;
        }

        /** Read the number of guard cells of an iMultiFab from its header file on disk
         *
         * @param name the base name of the files written by amrex::Write, without the "_H" suffix
         * @return the number of guard cells of the iMultiFab on disk
         */
        amrex::IntVect
        imultifab_ngrow_on_disk (
            std::string const & name
        )
        {
            amrex::Vector<char> header_chars;
            amrex::ParallelDescriptor::ReadAndBcastFile(name + "_H", header_chars);
            std::istringstream is(std::string(header_chars.dataPtr()));

            std::string type;
            std::string version;
            int ncomp = 0;
            amrex::IntVect ngrow;
            is >> type >> version >> ncomp >> ngrow;
            if (type != "amrex::FabArray<amrex::IArrayBox>") {
                throw std::runtime_error(
                    "MultiFabRegister::read_restarts failed because " + name +
                    " is registered as an iMultiFab, but the checkpoint does not contain an iMultiFab.");
            }
            return ngrow;
        }

        /** Collect the pointers to a field on all MR levels
         *
         * @tparam T pointer to a field, or array of pointers to the components of a vector field
         * @param get_level returns the field on one MR level
         * @param finest_level the highest MR level to return
         * @param skip_level_0 return a nullptr for level 0
         */
        template <typename T, typename GetLevel>
        amrex::Vector<T>
        collect_mr_levels (
            GetLevel && get_level,
            int finest_level,
            bool skip_level_0
        )
        {
            amrex::Vector<T> field_on_level;
            field_on_level.reserve(finest_level+1);
            for (int lvl = 0; lvl <= finest_level; lvl++)
            {
                if (lvl == 0 && skip_level_0)
                {
                    // nullptr, or an array of nullptr for vector fields
                    field_on_level.push_back(T{});
                }
                else
                {
                    field_on_level.push_back(get_level(lvl));
                }
            }
            return field_on_level;
        }

        /** Collect the pointers to all components of a vector field
         *
         * @tparam T pointer to a field
         * @param get_dir returns the field component in one direction
         */
        template <typename T, typename GetDir>
        std::array<T, 3>
        collect_alldirs (
            GetDir && get_dir
        )
        {
            std::array<T, 3> vectorField;
            for (Direction const & dir : MultiFabRegister::m_all_dirs)
            {
                vectorField[dir] = get_dir(dir);
            }
            return vectorField;
        }
    } // namespace

    amrex::MultiFab*
    MultiFabRegister::internal_alloc_init (
        std::string const & name,
        int level,
        amrex::BoxArray const & ba,
        amrex::DistributionMapping const & dm,
        int ncomp,
        amrex::IntVect const & ngrow,
        std::optional<amrex::Real const> initial_value,
        bool remake,
        bool redistribute_on_remake,
        bool checkpoint_restart
    )
    {
        return alloc_init_impl<amrex::MultiFab>(
            m_mf_register, mf_name(name, level), std::nullopt, level, ba, dm, ncomp, ngrow,
            initial_value, remake, redistribute_on_remake, checkpoint_restart);
    }

    amrex::MultiFab*
    MultiFabRegister::internal_alloc_init (
        std::string const & name,
        Direction dir,
        int level,
        amrex::BoxArray const & ba,
        amrex::DistributionMapping const & dm,
        int ncomp,
        amrex::IntVect const & ngrow,
        std::optional<amrex::Real const> initial_value,
        bool remake,
        bool redistribute_on_remake,
        bool checkpoint_restart
    )
    {
        return alloc_init_impl<amrex::MultiFab>(
            m_mf_register, mf_name(name, dir, level), dir, level, ba, dm, ncomp, ngrow,
            initial_value, remake, redistribute_on_remake, checkpoint_restart);
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_ialloc_init (
        std::string const & name,
        int level,
        amrex::BoxArray const & ba,
        amrex::DistributionMapping const & dm,
        int ncomp,
        amrex::IntVect const & ngrow,
        std::optional<int const> initial_value,
        bool remake,
        bool redistribute_on_remake,
        bool checkpoint_restart
    )
    {
        return alloc_init_impl<amrex::iMultiFab>(
            m_mf_register, mf_name(name, level), std::nullopt, level, ba, dm, ncomp, ngrow,
            initial_value, remake, redistribute_on_remake, checkpoint_restart);
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_ialloc_init (
        std::string const & name,
        Direction dir,
        int level,
        amrex::BoxArray const & ba,
        amrex::DistributionMapping const & dm,
        int ncomp,
        amrex::IntVect const & ngrow,
        std::optional<int const> initial_value,
        bool remake,
        bool redistribute_on_remake,
        bool checkpoint_restart
    )
    {
        return alloc_init_impl<amrex::iMultiFab>(
            m_mf_register, mf_name(name, dir, level), dir, level, ba, dm, ncomp, ngrow,
            initial_value, remake, redistribute_on_remake, checkpoint_restart);
    }

    amrex::MultiFab*
    MultiFabRegister::internal_alias_init (
        std::string const & new_name,
        std::string const & alias_name,
        int level,
        std::optional<amrex::Real const> initial_value
    )
    {
        return alias_init_impl<amrex::MultiFab>(
            m_mf_register, mf_name(new_name, level), mf_name(alias_name, level),
            std::nullopt, level, initial_value);
    }

    amrex::MultiFab*
    MultiFabRegister::internal_alias_init (
            std::string const & new_name,
            std::string const & alias_name,
            Direction dir,
            int level,
            std::optional<amrex::Real const> initial_value
    )
    {
        return alias_init_impl<amrex::MultiFab>(
            m_mf_register, mf_name(new_name, dir, level), mf_name(alias_name, dir, level),
            dir, level, initial_value);
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_ialias_init (
        std::string const & new_name,
        std::string const & alias_name,
        int level,
        std::optional<int const> initial_value
    )
    {
        return alias_init_impl<amrex::iMultiFab>(
            m_mf_register, mf_name(new_name, level), mf_name(alias_name, level),
            std::nullopt, level, initial_value);
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_ialias_init (
            std::string const & new_name,
            std::string const & alias_name,
            Direction dir,
            int level,
            std::optional<int const> initial_value
    )
    {
        return alias_init_impl<amrex::iMultiFab>(
            m_mf_register, mf_name(new_name, dir, level), mf_name(alias_name, dir, level),
            dir, level, initial_value);
    }

    void
    MultiFabRegister::remake_level (
        int level,
        amrex::DistributionMapping const & new_dm
    )
    {
        // Owning (i)MultiFabs
        for (auto & element : m_mf_register )
        {
            MultiFabOwner & mf_owner = element.second;

            // keep distribution map as it is?
            if (!mf_owner.m_remake) {
                continue;
            }

            // remake (i)MultiFab with new distribution map
            if (mf_owner.m_level == level && !mf_owner.is_alias()) {
                std::visit([&](auto & mf) {
                    using MF = std::decay_t<decltype(mf)>;

                    amrex::IntVect const & ng = mf.nGrowVect();
                    const auto tag = amrex::MFInfo().SetTag(mf.tags()[0]);
                    MF new_mf(mf.boxArray(), new_dm, mf.nComp(), ng, tag);
                    // keep the FillBoundary setting, which belongs to the (i)MultiFab
                    new_mf.setFaceGhostSource(mf.faceGhostSource());

                    // copy data to new (i)MultiFab: Only done for persistent data like E and B field, not for
                    // temporary things like currents, etc.
                    if (mf_owner.m_redistribute_on_remake) {
                        new_mf.Redistribute(mf, 0, 0, mf.nComp(), ng);
                    }

                    // replace old (i)MultiFab with new one, deallocate old one
                    mf = std::move(new_mf);
                }, mf_owner.m_mf);
            }
        }

        // Aliases
        for (auto & element : m_mf_register )
        {
            MultiFabOwner & mf_owner = element.second;

            // keep distribution map as it is?
            if (!mf_owner.m_remake) {
                continue;
            }

            if (mf_owner.m_level == level && mf_owner.is_alias()) {
                auto const owner_it = m_mf_register.find(mf_owner.m_owner);
                if (owner_it == m_mf_register.end()) {
                    throw std::runtime_error(
                        "MultiFabRegister::remake_level failed because " + element.first +
                        " is an alias of " + mf_owner.m_owner + ", which was erased.");
                }
                FabVariant const & owner_mf = owner_it->second.m_mf;
                std::visit([&](auto & mf) {
                    using MF = std::decay_t<decltype(mf)>;

                    // an alias has the same type as the field it aliases, see alias_init_impl
                    MF const & src = std::get<MF>(owner_mf);
                    MF new_mf(src, amrex::make_alias, 0, src.nComp());

                    // no copy via Redistribute: the owner was already redistributed

                    // replace old (i)MultiFab with new one, deallocate old one
                    mf = std::move(new_mf);
                }, mf_owner.m_mf);
            }
        }
    }

    void
    MultiFabRegister::write_checkpoints (
        int level,
        const std::string & dir
    )
    {
        for (auto & element : m_mf_register )
        {
            MultiFabOwner const & mf_owner = element.second;

            if (mf_owner.m_checkpoint_restart && mf_owner.m_level == level && !mf_owner.is_alias()) {
                // write (i)MultiFabs to checkpoint directory
                // only owning (i)MultiFabs are written out
                const std::string & name = element.first;
                std::visit([&](auto const & mf) {
                    using MF = std::decay_t<decltype(mf)>;
                    if constexpr (std::is_same_v<MF, amrex::iMultiFab>) {
                        // VisMF only writes MultiFabs
                        amrex::Write(mf, dir + name);
                    } else {
                        amrex::VisMF::Write(mf, dir + name);
                    }
                }, mf_owner.m_mf);
            }
        }
    }

    void
    MultiFabRegister::read_restarts (
        int level,
        const std::string & dir
    )
    {
        for (auto & element : m_mf_register )
        {
            MultiFabOwner & mf_owner = element.second;

            if (mf_owner.m_checkpoint_restart && mf_owner.m_level == level && !mf_owner.is_alias()) {
                // read (i)MultiFabs from checkpoint directory
                // only owning (i)MultiFabs are read in
                const std::string & name = element.first;
                // MultiFabs and iMultiFabs both write a header file NAME_H
                if (!amrex::VisMF::Exist(dir + name)) {
                    // The checkpoint predates this field being flagged (or was
                    // written by a run that did not flag it): keep the runtime
                    // initialization instead of failing the whole restart.
                    continue;
                }
                std::visit([&](auto & mf) {
                    using MF = std::decay_t<decltype(mf)>;
                    if constexpr (std::is_same_v<MF, amrex::iMultiFab>) {
                        // VisMF only reads MultiFabs. Unlike VisMF::Read, amrex::Read aborts
                        // if the number of guard cells on disk differs (e.g., a restart with
                        // a different particle shape), so read with the guard cells on disk
                        // and copy the guard cells that both have.
                        amrex::IntVect const ngrow_on_disk = imultifab_ngrow_on_disk(dir + name);
                        if (ngrow_on_disk == mf.nGrowVect()) {
                            amrex::Read(mf, dir + name);
                        } else {
                            amrex::iMultiFab tmp(mf.boxArray(), mf.DistributionMap(), mf.nComp(), ngrow_on_disk);
                            amrex::Read(tmp, dir + name);
                            amrex::iMultiFab::Copy(mf, tmp, 0, 0, mf.nComp(),
                                                   amrex::min(ngrow_on_disk, mf.nGrowVect()));
                        }
                    } else {
                        amrex::VisMF::Read(mf, dir + name);
                    }
                }, mf_owner.m_mf);
            }
        }
    }

    bool
    MultiFabRegister::internal_has (
        std::string const & name,
        int level
    ) const
    {
        std::string const internal_name = mf_name(name, level);

        return m_mf_register.contains(internal_name);
    }

    bool
    MultiFabRegister::internal_has (
        std::string const & name,
        Direction dir,
        int level
    ) const
    {
        std::string const internal_name = mf_name(name, dir, level);

        return m_mf_register.contains(internal_name);
    }

    bool
    MultiFabRegister::internal_has_vector (
        std::string const & name,
        int level
    ) const
    {
        unsigned long count = 0;
        for (Direction const & dir : m_all_dirs)
        {
            std::string const internal_name = mf_name(name, dir, level);
            count += m_mf_register.count(internal_name);
        }

        return count == 3;
    }

    bool
    MultiFabRegister::internal_has (
        std::string const & internal_name
    )
    {
        return m_mf_register.contains(internal_name);
    }

    bool
    MultiFabRegister::internal_is_imultifab (
        std::string const & name,
        int level
    ) const
    {
        return is_imultifab_impl(m_mf_register, mf_name(name, level));
    }

    bool
    MultiFabRegister::internal_is_imultifab (
        std::string const & name,
        Direction dir,
        int level
    ) const
    {
        return is_imultifab_impl(m_mf_register, mf_name(name, dir, level));
    }

    amrex::MultiFab*
    MultiFabRegister::internal_get (
        std::string const & internal_name
    )
    {
        return find_field<amrex::MultiFab>(m_mf_register, internal_name);
    }

    amrex::MultiFab const *
    MultiFabRegister::internal_get (
        std::string const & internal_name
    ) const
    {
        return find_field<amrex::MultiFab>(m_mf_register, internal_name);
    }

    amrex::MultiFab*
    MultiFabRegister::internal_get (
        std::string const & name,
        int level
    )
    {
        std::string const internal_name = mf_name(name, level);
        return internal_get(internal_name);
    }

    amrex::MultiFab*
    MultiFabRegister::internal_get (
        std::string const & name,
        Direction dir,
        int level
    )
    {
        std::string const internal_name = mf_name(name, dir, level);
        return internal_get(internal_name);
    }

    amrex::MultiFab const *
    MultiFabRegister::internal_get (
        std::string const & name,
        int level
    ) const
    {
        std::string const internal_name = mf_name(name, level);
        return internal_get(internal_name);
    }

    amrex::MultiFab const *
    MultiFabRegister::internal_get (
        std::string const & name,
        Direction dir,
        int level
    ) const
    {
        std::string const internal_name = mf_name(name, dir, level);
        return internal_get(internal_name);
    }

    MultiLevelScalarField
    MultiFabRegister::internal_get_mr_levels (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    )
    {
        return collect_mr_levels<ScalarField>(
            [&](int lvl) { return internal_get(name, lvl); },
            finest_level, skip_level_0);
    }

    ConstMultiLevelScalarField
    MultiFabRegister::internal_get_mr_levels (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    ) const
    {
        return collect_mr_levels<ConstScalarField>(
            [&](int lvl) { return internal_get(name, lvl); },
            finest_level, skip_level_0);
    }

    VectorField
    MultiFabRegister::internal_get_alldirs (
        std::string const & name,
        int level
    )
    {
        return collect_alldirs<ScalarField>(
            [&](Direction dir) { return internal_get(name, dir, level); });
    }

    ConstVectorField
    MultiFabRegister::internal_get_alldirs (
        std::string const & name,
        int level
    ) const
    {
        return collect_alldirs<ConstScalarField>(
            [&](Direction dir) { return internal_get(name, dir, level); });
    }

    MultiLevelVectorField
    MultiFabRegister::internal_get_mr_levels_alldirs (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    )
    {
        return collect_mr_levels<VectorField>(
            [&](int lvl) { return internal_get_alldirs(name, lvl); },
            finest_level, skip_level_0);
    }

    ConstMultiLevelVectorField
    MultiFabRegister::internal_get_mr_levels_alldirs (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    ) const
    {
        return collect_mr_levels<ConstVectorField>(
            [&](int lvl) { return internal_get_alldirs(name, lvl); },
            finest_level, skip_level_0);
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_iget (
        std::string const & name,
        int level
    )
    {
        return find_field<amrex::iMultiFab>(m_mf_register, mf_name(name, level));
    }

    amrex::iMultiFab const *
    MultiFabRegister::internal_iget (
        std::string const & name,
        int level
    ) const
    {
        return find_field<amrex::iMultiFab>(m_mf_register, mf_name(name, level));
    }

    amrex::iMultiFab*
    MultiFabRegister::internal_iget (
        std::string const & name,
        Direction dir,
        int level
    )
    {
        return find_field<amrex::iMultiFab>(m_mf_register, mf_name(name, dir, level));
    }

    amrex::iMultiFab const *
    MultiFabRegister::internal_iget (
        std::string const & name,
        Direction dir,
        int level
    ) const
    {
        return find_field<amrex::iMultiFab>(m_mf_register, mf_name(name, dir, level));
    }

    MultiLeveliScalarField
    MultiFabRegister::internal_iget_mr_levels (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    )
    {
        return collect_mr_levels<iScalarField>(
            [&](int lvl) { return internal_iget(name, lvl); },
            finest_level, skip_level_0);
    }

    ConstMultiLeveliScalarField
    MultiFabRegister::internal_iget_mr_levels (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    ) const
    {
        return collect_mr_levels<ConstiScalarField>(
            [&](int lvl) { return internal_iget(name, lvl); },
            finest_level, skip_level_0);
    }

    iVectorField
    MultiFabRegister::internal_iget_alldirs (
        std::string const & name,
        int level
    )
    {
        return collect_alldirs<iScalarField>(
            [&](Direction dir) { return internal_iget(name, dir, level); });
    }

    ConstiVectorField
    MultiFabRegister::internal_iget_alldirs (
        std::string const & name,
        int level
    ) const
    {
        return collect_alldirs<ConstiScalarField>(
            [&](Direction dir) { return internal_iget(name, dir, level); });
    }

    MultiLeveliVectorField
    MultiFabRegister::internal_iget_mr_levels_alldirs (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    )
    {
        return collect_mr_levels<iVectorField>(
            [&](int lvl) { return internal_iget_alldirs(name, lvl); },
            finest_level, skip_level_0);
    }

    ConstMultiLeveliVectorField
    MultiFabRegister::internal_iget_mr_levels_alldirs (
        std::string const & name,
        int finest_level,
        bool skip_level_0
    ) const
    {
        return collect_mr_levels<ConstiVectorField>(
            [&](int lvl) { return internal_iget_alldirs(name, lvl); },
            finest_level, skip_level_0);
    }

    std::vector<std::string>
    MultiFabRegister::list () const
    {
        std::vector<std::string> names;
        names.reserve(m_mf_register.size());
        for (auto const & str : m_mf_register) { names.push_back(str.first); }

        return names;
    }

    void
    MultiFabRegister::internal_erase (
        std::string const & name,
        int level
    )
    {
        std::string const internal_name = mf_name(name, level);

        if (m_mf_register.count(internal_name) != 1) {
            throw std::runtime_error("MultiFabRegister::erase name does not exist in register: " + internal_name);
        }
        m_mf_register.erase(internal_name);
    }

    void
    MultiFabRegister::internal_erase (
        std::string const & name,
        Direction dir,
        int level
    )
    {
        std::string const internal_name = mf_name(name, dir, level);

        if (m_mf_register.count(internal_name) != 1) {
            throw std::runtime_error("MultiFabRegister::erase name does not exist in register: " + internal_name);
        }
        m_mf_register.erase(internal_name);
    }

    void
    MultiFabRegister::clear_level (
        int level
    )
    {
        // C++20: Replace with std::erase_if
        for (auto first = m_mf_register.begin(), last = m_mf_register.end(); first != last;)
        {
            if (first->second.m_level == level) {
                first = m_mf_register.erase(first);
            } else {
                ++first;
            }
        }
    }

    std::string
    MultiFabRegister::mf_name (
        std::string name,
        int level
    ) const
    {
        // Add the suffix "[level=level]"
        return name.append("[level=")
                .append(std::to_string(level))
                .append("]");
    }

    std::string
    MultiFabRegister::mf_name (
        std::string name,
        Direction dir,
        int level
    ) const
    {
        // Add the suffix for the direction [dir=x] or [dir=y] or [dir=z] or [dir=r]
        std::string const component_name = dir;
        return mf_name(
            name
            .append("[dir=")
            .append(component_name)
            .append("]"),
            level
        );
    }

    VectorField
    a2m (
        std::array< std::unique_ptr<amrex::MultiFab>, 3 > const & old_vectorfield
    )
    {
        VectorField field_on_level;

        // insert components
        for (auto const dir : MultiFabRegister::m_all_dirs)
        {
            field_on_level[Direction{dir}] = old_vectorfield[dir].get();
        }
        return field_on_level;
    }
} // namespace ablastr::fields
