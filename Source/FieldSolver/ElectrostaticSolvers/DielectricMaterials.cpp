/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#include "DielectricMaterials.H"

#include "EmbeddedBoundary/ParserIF.H"
#include "Fields.H"
#include "Utils/Parser/ParserUtils.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuControl.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#ifdef AMREX_USE_EB
#   include <AMReX_EB2.H>
#   include <AMReX_EB2_GeometryShop.H>
#   include <AMReX_EB_utils.H>
#   include <AMReX_EBFabFactory.H>
#   include <AMReX_EB2_IndexSpace_STL.H>
#   include <AMReX_EB_STL_utils.H>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace amrex::literals;

namespace
{
    void
    AssertPermittivityFunctionValues (
        amrex::MultiFab const& epsilon,
        std::string const& material_name)
    {
        // Only check valid cells: permittivity_function(x,y,z) is evaluated only there,
        // and ghost cells outside the domain are never used by the Poisson solver.
        bool const local = true;
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            epsilon.is_finite(0, 1, amrex::IntVect(0), local),
            "Dielectric material '" + material_name +
            "' has non-finite values from permittivity_function(x,y,z). "
            "Relative permittivity must be finite and greater than or equal to 1.");
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            epsilon.min(0, 0, local) >= 1.0_rt,
            "Dielectric material '" + material_name +
            "' has values less than 1 from permittivity_function(x,y,z). "
            "Relative permittivity must be finite and greater than or equal to 1.");
    }

    void
    MergeSignedDistanceAndMask (
        amrex::MultiFab& sdf,
        amrex::MultiFab& material_id,
        amrex::MultiFab const& object_sdf,
        int const object_id)
    {
        bool const first_object = (object_id == 1);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(sdf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            amrex::Box const& bx = mfi.growntilebox();
            amrex::Array4<amrex::Real> const& s = sdf.array(mfi);
            amrex::Array4<amrex::Real const> const& os = object_sdf.const_array(mfi);
            amrex::Array4<amrex::Real> const& m = material_id.array(mfi);

            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                amrex::Real const d = os(i, j, k);
                if (first_object) {
                    s(i, j, k) = d;
                } else {
                    s(i, j, k) = amrex::min(s(i, j, k), d);
                }
                if (d <= 0.0_rt) {
                    m(i, j, k) = static_cast<amrex::Real>(object_id);
                }
            });
        }
    }

#ifdef AMREX_USE_EB
    /** Fill a nodal signed distance from the EB index space on top of the AMReX EB2 stack,
     * then remove that index space so that it does not interfere with the conductor EB.
     */
    void
    FillSignedDistanceFromTopIndexSpace (
        amrex::MultiFab& object_sdf,
        amrex::Geometry const& geom,
        int const ngrow)
    {
        amrex::EB2::IndexSpace* dielectric_index_space = &amrex::EB2::IndexSpace::top();
        {
            amrex::EB2::Level const& eb_level = dielectric_index_space->getLevel(geom);
            auto eb_factory = amrex::makeEBFabFactory(
                &eb_level, object_sdf.boxArray(), object_sdf.DistributionMap(),
                amrex::Vector<int>{ngrow, ngrow, ngrow},
                amrex::EBSupport::full);

            amrex::FillSignedDistance(object_sdf, eb_level, *eb_factory, 1, true);
        }
        amrex::EB2::IndexSpace::erase(dielectric_index_space);
    }
#endif

    /** Set the cell-centered permittivity in the valid cells covered by one material.
     *
     * A cell is covered when the average of the material's nodal signed distance over the
     * cell corners is <= 0, i.e. the same signed distance that defines the material mask.
     * Ghost cells are left untouched and must be filled with FillBoundary afterwards.
     */
    template <typename PermittivityFunc>
    void
    SetPermittivityFromSignedDistance (
        amrex::MultiFab& epsilon,
        amrex::MultiFab const& object_sdf,
        amrex::Geometry const& geom,
        PermittivityFunc const permittivity_func)
    {
        auto const dx = geom.CellSizeArray();
        auto const problo = geom.ProbLoArray();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(epsilon, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            amrex::Box const& bx = mfi.tilebox();
            amrex::Array4<amrex::Real> const& eps = epsilon.array(mfi);
            amrex::Array4<amrex::Real const> const& d = object_sdf.const_array(mfi);

            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
#if defined(WARPX_DIM_3D)
                amrex::Real const d_cc = 0.125_rt * (
                    d(i, j  , k  ) + d(i+1, j  , k  ) + d(i, j+1, k  ) + d(i+1, j+1, k  ) +
                    d(i, j  , k+1) + d(i+1, j  , k+1) + d(i, j+1, k+1) + d(i+1, j+1, k+1));
                amrex::Real const x = problo[0] + (i + 0.5_rt) * dx[0];
                amrex::Real const y = problo[1] + (j + 0.5_rt) * dx[1];
                amrex::Real const z = problo[2] + (k + 0.5_rt) * dx[2];
#elif defined(WARPX_DIM_XZ) || defined(WARPX_DIM_RZ)
                amrex::Real const d_cc = 0.25_rt * (
                    d(i, j, k) + d(i+1, j, k) + d(i, j+1, k) + d(i+1, j+1, k));
                amrex::Real const x = problo[0] + (i + 0.5_rt) * dx[0];
                amrex::Real const y = 0.0_rt;
                amrex::Real const z = problo[1] + (j + 0.5_rt) * dx[1];
#else
                amrex::Real const d_cc = 0.5_rt * (d(i, j, k) + d(i+1, j, k));
                amrex::Real const x = 0.0_rt;
                amrex::Real const y = 0.0_rt;
                amrex::Real const z = problo[0] + (i + 0.5_rt) * dx[0];
#endif
                if (d_cc <= 0.0_rt) {
                    eps(i, j, k) = permittivity_func(x, y, z);
                }
            });
        }
    }

    struct ConstantPermittivity
    {
        amrex::Real value;

        AMREX_GPU_HOST_DEVICE
        amrex::Real operator() (amrex::Real, amrex::Real, amrex::Real) const noexcept
        {
            return value;
        }
    };

}

void
DielectricMaterials::ReadParameters ()
{
    amrex::ParmParse const pp_dielectrics("dielectrics");
    std::vector<std::string> names;
    pp_dielectrics.queryarr("names", names);

    if (names.empty()) {
        return;
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !WarpX::do_moving_window,
        "Dielectric materials are not compatible with the moving window.");

#if !defined(AMREX_USE_EB)
    WARPX_ABORT_WITH_MESSAGE(
        "Dielectric materials require an AMReX EB build because AMReX EB "
        "classes are used to build the dielectric signed-distance function.");
#endif

#if !defined(WARPX_DIM_3D) && !defined(WARPX_DIM_XZ) && !defined(WARPX_DIM_RZ)
    WARPX_ABORT_WITH_MESSAGE(
        "Dielectric materials are currently implemented only for 2D XZ, RZ, and 3D.");
#endif

    m_materials.clear();
    m_materials.reserve(names.size());
    for (auto const& name : names) {
        ReadMaterial(name);
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::LabFrame ||
        WarpX::electrostatic_solver_id == ElectrostaticSolverAlgo::LabFrameElectroMagnetostatic,
        "dielectrics.names is currently supported only with "
        "warpx.do_electrostatic = labframe or labframe-electromagnetostatic.");
}

void
DielectricMaterials::ReadMaterial (std::string const& name)
{
    amrex::ParmParse const pp_material(name);

    Material material;
    material.name = name;

    bool const has_implicit_function =
        pp_material.query("implicit_function", material.implicit_function);
    bool const has_stl_file =
        pp_material.query("stl_file", material.stl_file);

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        has_implicit_function != has_stl_file,
        "Dielectric material '" + name + "' must specify exactly one of "
        "implicit_function or stl_file.");

    if (has_implicit_function) {
        material.shape_type = ShapeType::ImplicitFunction;
    } else {
        material.shape_type = ShapeType::STL;
        utils::parser::queryWithParser(pp_material, "stl_scale", material.stl_scale);
        pp_material.query("stl_reverse_normal", material.stl_reverse_normal);

        std::vector<amrex::Real> center{
            material.stl_center[0], material.stl_center[1], material.stl_center[2]};
        utils::parser::queryArrWithParser(pp_material, "stl_center", center);
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            center.size() == 3,
            "Dielectric material '" + name + "' stl_center must have three values.");
        material.stl_center = {{center[0], center[1], center[2]}};
    }

    bool const has_constant =
        utils::parser::queryWithParser(pp_material, "permittivity", material.permittivity);
    bool const has_function =
        pp_material.query(
            "permittivity_function(x,y,z)", material.permittivity_function);

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<int>(has_constant) + static_cast<int>(has_function) == 1,
        "Dielectric material '" + name + "' must specify exactly one of "
        "permittivity or permittivity_function(x,y,z).");

    if (has_function) {
        material.permittivity_type = PermittivityType::Function;
    } else {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::isfinite(material.permittivity) && material.permittivity >= 1.0_rt,
            "Dielectric material '" + name + "' has invalid permittivity. "
            "Relative permittivity must be finite and greater than or equal to 1.");
        material.permittivity_type = PermittivityType::Constant;
    }

    m_materials.push_back(std::move(material));
}

void
DielectricMaterials::AllocLevelData (
    WarpX& warpx,
    int const lev,
    amrex::BoxArray const& ba,
    amrex::DistributionMapping const& dm) const
{
    if (!hasDielectrics()) { return; }

    using warpx::fields::FieldType;

    amrex::IntVect const ng_epsilon(2);
    warpx.GetMultiFabRegister().alloc_init(
        FieldType::dielectric_epsilon, lev, ba, dm, 1, ng_epsilon, 1.0_rt);

    amrex::IntVect const ng_sdf(2);
    amrex::BoxArray const nodal_ba = amrex::convert(ba, amrex::IntVect::TheNodeVector());
    warpx.GetMultiFabRegister().alloc_init(
        FieldType::dielectric_signed_distance, lev, nodal_ba, dm, 1, ng_sdf, 0.0_rt);
    warpx.GetMultiFabRegister().alloc_init(
        FieldType::dielectric_mask, lev, nodal_ba, dm, 1, ng_sdf, 0.0_rt);
}

void
DielectricMaterials::InitData (WarpX& warpx)
{
    if (!hasDielectrics()) { return; }

    using warpx::fields::FieldType;
    auto& fields = warpx.GetMultiFabRegister();

    for (int lev = 0; lev <= warpx.finestLevel(); ++lev) {
        auto& sdf = *fields.get(FieldType::dielectric_signed_distance, lev);
        auto& material_id = *fields.get(FieldType::dielectric_mask, lev);
        auto& epsilon = *fields.get(FieldType::dielectric_epsilon, lev);
        amrex::Geometry const& geom = warpx.Geom(lev);

        sdf.setVal(0.0_rt);
        material_id.setVal(0.0_rt);
        epsilon.setVal(1.0_rt);

        int object_id = 1;
        for (auto const& material : m_materials) {
            amrex::MultiFab object_sdf(
                sdf.boxArray(), sdf.DistributionMap(), 1, sdf.nGrowVect());

            if (material.shape_type == ShapeType::ImplicitFunction) {
                FillParserSignedDistance(object_sdf, material, geom);
            } else {
                FillSTLSignedDistance(object_sdf, material, geom);
            }

            MergeSignedDistanceAndMask(sdf, material_id, object_sdf, object_id);
            // Derive epsilon from the same object signed distance as the mask, so that the
            // geometry is built only once per material and the mask and epsilon agree.
            SetMaterialPermittivity(epsilon, object_sdf, material, geom);
            amrex::Gpu::streamSynchronize();
            ++object_id;
        }

        sdf.FillBoundary(geom.periodicity());
        material_id.FillBoundary(geom.periodicity());
        epsilon.FillBoundary(geom.periodicity());
    }
}

void
DielectricMaterials::FillParserSignedDistance (
    amrex::MultiFab& object_sdf,
    Material const& material,
    amrex::Geometry const& geom) const
{
#if defined(AMREX_USE_EB)
    auto parser = utils::parser::makeParser(material.implicit_function, {"x", "y", "z"});
    ParserIF const parser_if(parser.compile<3>());
    auto gshop = amrex::EB2::makeShop(parser_if, parser);

    // getBoxType samples the implicit function at the nodes of the box
    amrex::Box const nodal_domain = amrex::surroundingNodes(geom.Domain());
    int const box_type = gshop.getBoxType(nodal_domain, geom, amrex::RunOn::Cpu, nodal_domain);
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        box_type != decltype(gshop)::allcovered,
        "Dielectric material " + material.name +
        " covers the entire simulation domain. Full-domain dielectric materials "
        "are not supported yet.");

    int const ngrow = std::max(4, object_sdf.nGrowVect().max());
    amrex::EB2::Build(gshop, geom, 0, 0, ngrow);
    FillSignedDistanceFromTopIndexSpace(object_sdf, geom, ngrow);
#else
    amrex::ignore_unused(object_sdf, material, geom);
#endif
}

void
DielectricMaterials::FillSTLSignedDistance (
    amrex::MultiFab& object_sdf,
    Material const& material,
    amrex::Geometry const& geom) const
{
#if defined(AMREX_USE_EB) && defined(WARPX_DIM_3D)
    // In 3D, compute the exact distance to the STL triangles.
    amrex::STLtools stl_tools;
    stl_tools.setBVHOptimization(true);
    stl_tools.read_stl_file(
        material.stl_file, material.stl_scale, material.stl_center,
        material.stl_reverse_normal);
    stl_tools.fillSignedDistance(object_sdf, object_sdf.nGrowVect(), geom);
#elif defined(AMREX_USE_EB)
    // AMReX computes the exact STL distance only in 3D. In 2D, build the EB from the STL
    // file in the same way as eb2.geom_type = stl does for conductors, i.e. in the z = 0
    // plane of the STL coordinates, then compute the signed distance from that EB.
    int const ngrow = std::max(4, object_sdf.nGrowVect().max());
    bool const build_coarse_level_by_coarsening = true;
    bool const bvh_optimization = true;
    bool const support_mvmc = false;
    amrex::EB2::IndexSpace::push(std::make_unique<amrex::EB2::IndexSpaceSTL>(
        material.stl_file, material.stl_scale, material.stl_center,
        material.stl_reverse_normal, geom, 0, 0, ngrow,
        build_coarse_level_by_coarsening, amrex::EB2::ExtendDomainFace(),
        amrex::EB2::NumCoarsenOpt(), bvh_optimization, support_mvmc));
    FillSignedDistanceFromTopIndexSpace(object_sdf, geom, ngrow);
#else
    amrex::ignore_unused(object_sdf, material, geom);
#endif
}

void
DielectricMaterials::SetMaterialPermittivity (
    amrex::MultiFab& epsilon,
    amrex::MultiFab const& object_sdf,
    Material const& material,
    amrex::Geometry const& geom) const
{
    if (material.permittivity_type == PermittivityType::Constant) {
        SetPermittivityFromSignedDistance(
            epsilon, object_sdf, geom, ConstantPermittivity{material.permittivity});
    } else {
        auto permittivity_parser = utils::parser::makeParser(
            material.permittivity_function, {"x", "y", "z"});
        auto const permittivity_exec = permittivity_parser.compile<3>();
        SetPermittivityFromSignedDistance(epsilon, object_sdf, geom, permittivity_exec);
        // Function-valued permittivity is validated after evaluating every covered cell.
        AssertPermittivityFunctionValues(epsilon, material.name);
    }
}
