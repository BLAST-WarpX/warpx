/* Copyright 2021 Lorenzo Giacomel
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */

#include "WarpXFaceInfoBox.H"
#include "EmbeddedBoundary/Enabled.H"
#include "Fields.H"
#include "Utils/TextMsg.H"
#include "WarpX.H"

#include <ablastr/warn_manager/WarnManager.H>
#include <ablastr/fields/MultiFabRegister.H>
#include <ablastr/utils/Communication.H>

#include <AMReX_Functional.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Math.H>
#include <AMReX_Scan.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>

#include <limits>

using namespace ablastr::fields;

namespace
{

#ifdef AMREX_USE_EB
    /**
    * \brief Auxiliary function to count the amount of faces which still need to be extended
    */
    amrex::Array1D<int, 0, 2>
    CountExtFaces (
        [[maybe_unused]] amrex::Vector<std::array< std::unique_ptr<amrex::iMultiFab>, 3 > >& flag_ext_face,
        [[maybe_unused]] const int max_level)
    {
        amrex::Array1D<int, 0, 2> sums{0, 0, 0};

        if (EB::enabled()) {
#ifndef WARPX_DIM_RZ

#ifdef WARPX_DIM_XZ
            // In 2D we change the extrema of the for loop so that we only have the case idim=1
            for(int idim = 1; idim < AMREX_SPACEDIM; ++idim) {
#elif defined(WARPX_DIM_3D)
            for(int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
#else
                WARPX_ABORT_WITH_MESSAGE(
                    "CountExtFaces: Only implemented in 2D3V and 3D3V");
#endif
                amrex::ReduceOps<amrex::ReduceOpSum> reduce_ops;
                amrex::ReduceData<int> reduce_data(reduce_ops);
                for (amrex::MFIter mfi(*flag_ext_face[max_level][idim]); mfi.isValid(); ++mfi) {
                    amrex::Box const &box = mfi.validbox();
                    auto const &r_flag_ext_face = flag_ext_face[max_level][idim]->array(mfi);
                    reduce_ops.eval(box, reduce_data,
                        [=] AMREX_GPU_DEVICE(int i, int j, int k) -> amrex::GpuTuple<int> {
                            return r_flag_ext_face(i, j, k);
                        });
                }

                auto r = reduce_data.value();
                sums(idim) = amrex::get<0>(r);
            }

            amrex::ParallelDescriptor::ReduceIntSum(&(sums(0)), AMREX_SPACEDIM);
#endif
        }
        return sums;
    }

#endif


    /**
    * \brief Compute the minimal area for stability for the face i, j, k with normal 'dim'.
    *
    * \tparam dim normal direction to the plane in consideration (0 for x, 1 for y, 2 for z)
    *
    * \param[in] i, j, k the indices of the cell
    * \param[in] lx, ly, lz arrays containing the edge lengths
    * \param[in] dx, dy, dz the mesh with in each direction
    */
    template <int dim>
    [[nodiscard]]
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real
    ComputeSStab (const int i, const int j, const int k,
                  const amrex::Array4<const amrex::Real> lx,
                  const amrex::Array4<const amrex::Real> ly,
                  const amrex::Array4<const amrex::Real> lz,
                  const amrex::Real dx, const amrex::Real dy, const amrex::Real dz)
    {

        using namespace amrex::literals;

        if constexpr (dim == 0) {
            return 0.5_rt * std::max({ly(i, j, k) * dz, ly(i, j, k + 1) * dz,
                                      lz(i, j, k) * dy, lz(i, j + 1, k) * dy});
        }
        else if constexpr (dim == 1)
        {
#ifdef WARPX_DIM_XZ
            return 0.5_rt * std::max({lx(i, j, k) * dz, lx(i, j + 1, k) * dz,
                                      lz(i, j, k) * dx, lz(i + 1, j, k) * dx});
#elif defined(WARPX_DIM_3D)
            return 0.5_rt * std::max({lx(i, j, k) * dz, lx(i, j, k + 1) * dz,
                                      lz(i, j, k) * dx, lz(i + 1, j, k) * dx});
#else
            amrex::Abort("ComputeSStab: Only implemented in 2D3V and 3D3V");
#endif
        }
        else if constexpr(dim == 2){
            return 0.5_rt * std::max({lx(i, j, k) * dy, lx(i, j + 1, k) * dy,
                                      ly(i, j, k) * dx, ly(i + 1, j, k) * dx});
        }

        amrex::Abort("ComputeSStab: dim must be 0, 1 or 2");

        return -1;
    }


    /**
    * \brief Compute the minimal area for stability for the face i, j, k with normal 'dim'.
    * (wrapper to allow using ComputeSStab as a non-templated function, by passing 'dim' as an argument)
    *
    * \param[in] i, j, k the indices of the cell
    * \param[in] lx, ly, lz arrays containing the edge lengths
    * \param[in] dx, dy, dz the mesh with in each direction
    * \param[in] dim normal direction to the plane in consideration (0 for x, 1 for y, 2 for z)
    */
   [[nodiscard]] [[maybe_unused]]
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    amrex::Real
    ComputeSStab (const int i, const int j, const int k,
                  const amrex::Array4<const amrex::Real> lx,
                  const amrex::Array4<const amrex::Real> ly,
                  const amrex::Array4<const amrex::Real> lz,
                  const amrex::Real dx, const amrex::Real dy, const amrex::Real dz,
                  const int dim)
    {
        if (dim == 0) {
            return ::ComputeSStab<0>(i,j,k,lx,ly,lz,dx,dy,dz);
        }
        else if (dim == 1) {
            return ::ComputeSStab<1>(i,j,k,lx,ly,lz,dx,dy,dz);
        }
        else if (dim == 2) {
            return ::ComputeSStab<2>(i,j,k,lx,ly,lz,dx,dy,dz);
        }
        return -1;
    }


    /**
    * \brief Whenever an unstable cell cannot be extended we increase its area to be the minimal for stability.
    *        This is the method Benkler-Chavannes-Kuster method and it is less accurate than the regular ECT but it
    *        still works better than staircasing. (see https://ieeexplore.ieee.org/document/1638381)
    *
    * @tparam      idim Integer indicating the dimension (x->0, y->1, z->2) for which the BCK correction is done
    *
    * @param[in]      cell_size_max_lev The cell size at the maximum refinement level
    * @param[in, out] all_fields The field manager
    * @param[in]      flag_ext_face The extension flag used by the ECT solver
    * @param[out]     flag_info_face The info flag used by the ECT solver
    */
    template <int idim>
    void ApplyBCKCorrection (
        const std::array<amrex::Real,3> &cell_size_max_lev,
        ablastr::fields::MultiFabRegister& all_fields,
        const int max_level,
        const amrex::Vector<std::array< std::unique_ptr<amrex::iMultiFab>, 3 > >& flag_ext_face,
        const amrex::Vector<std::array< std::unique_ptr<amrex::iMultiFab>, 3 > >& flag_info_face)
    {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(EB::enabled(),
            "ApplyBCKCorrection only works when EBs are enabled at runtime");

#if defined(AMREX_USE_EB) and !defined(WARPX_DIM_RZ)

        using warpx::fields::FieldType;

        const amrex::Real dx = cell_size_max_lev[0];
        const amrex::Real dy = cell_size_max_lev[1];
        const amrex::Real dz = cell_size_max_lev[2];

        for (amrex::MFIter mfi(*all_fields.get(FieldType::Bfield_fp, Direction{idim}, max_level), amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {

            const amrex::Box &box = mfi.tilebox();
            const amrex::Array4<int> &flag_ext_face_max_lev_idim = flag_ext_face[max_level][idim]->array(mfi);
            const amrex::Array4<int> &flag_info_face_max_lev_idim = flag_info_face[max_level][idim]->array(mfi);
            const amrex::Array4<amrex::Real> &S =  all_fields.get(FieldType::face_areas, Direction{idim}, max_level)->array(mfi);
            const amrex::Array4<amrex::Real> &lx = all_fields.get(FieldType::edge_lengths, Direction{0},  max_level)->array(mfi);
            const amrex::Array4<amrex::Real> &ly = all_fields.get(FieldType::edge_lengths, Direction{1},  max_level)->array(mfi);
            const amrex::Array4<amrex::Real> &lz = all_fields.get(FieldType::edge_lengths, Direction{2},  max_level)->array(mfi);

            amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                if (flag_ext_face_max_lev_idim(i, j, k)) {
                    // Modify the area according to the BCK algorithm
                    S(i, j, k) = ::ComputeSStab<idim>(i, j, k, lx, ly, lz, dx, dy, dz);
                    // Update the face info so that the solver doesn't think that this face is being extended
                    flag_info_face_max_lev_idim(i, j, k) = FaceInfo::bck_stabilized;
                }
            });
        }
#else
        amrex::ignore_unused(idim, cell_size_max_lev, all_fields, max_level, flag_ext_face, flag_info_face);
#endif
    }

#ifdef AMREX_USE_EB
    /**
    * \brief Initialize the memory for the FaceInfoBoxes
    */
    void init_borrowing(
        std::array< std::unique_ptr<amrex::LayoutData<FaceInfoBox> >, 3 > & borrowing,
        ablastr::fields::VectorField Bfield)
    {
        for (int idim = 0; idim < 3; ++idim){
            for (amrex::MFIter mfi(*Bfield[idim]); mfi.isValid(); ++mfi){
                amrex::Box const &box = mfi.validbox();
                auto& borrowing_dir = (*borrowing[idim])[mfi];
                borrowing_dir.inds_pointer.resize(box);
                borrowing_dir.size.resize(box);
                borrowing_dir.size.setVal<amrex::RunOn::Device>(0);
                const amrex::Long ncells = box.numPts();
                // Reserve one one-way slot and up to eight eight-way slots per face.
                // Rejected one-way reservations remain in the vectors when a face is
                // retried in the eight-way pass. Unused slots are not referenced by
                // any borrowing size/pointer, and the vectors are shrunk below.
                borrowing_dir.inds.resize(9*ncells);
                borrowing_dir.neigh_faces.resize(9*ncells);
                borrowing_dir.area.resize(9*ncells);
            }
        }
    }

    /**
    * \brief Shrink the vectors in the FaceInfoBoxes
    */
    void shrink_borrowing(
        std::array< std::unique_ptr<amrex::LayoutData<FaceInfoBox> >, 3 > & borrowing,
        ablastr::fields::VectorField Bfield)
    {
        using ablastr::fields::Direction;

        for(int idim = 0; idim < AMREX_SPACEDIM; idim++) {
            for (amrex::MFIter mfi(*Bfield[idim]); mfi.isValid(); ++mfi){
                auto& borrowing_dir = (*borrowing[idim])[mfi];
                borrowing_dir.inds.resize(borrowing_dir.vecs_size);
                borrowing_dir.neigh_faces.resize(borrowing_dir.vecs_size);
                borrowing_dir.area.resize(borrowing_dir.vecs_size);
            }
        }
    }

#endif


    /**
    * \brief Get the value of arr in the neighbor (i_n, j_n) on the plane with normal 'dim'.
    *
    *        I.E. If dim==0 it return arr(i, j + i_n, k + j_n),
    *             if dim==1 it return arr(i + i_n, j, k + j_n),
    *             if dim==2 it return arr(i + i_n, j + j_n, k)
    *
    * \param[in] arr data To be accessed
    * \param[in] i, j, k the indices of the "center" cell
    * \param[in] i_n the offset of the neighbor in the first direction
    * \param[in] j_n the offset of the neighbor in the second direction
    * \param[in] dim normal direction to the plane in consideration (0 for x, 1 for y, 2 for z)
    */
    template <class T>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    constexpr
    T
    GetNeigh(const amrex::Array4<T>& arr,
            const int i, const int j, const int k,
            const int i_n, const int j_n, const int dim){

        if(dim == 0){
            return arr(i, j + i_n, k + j_n);
        }
    #ifdef WARPX_DIM_XZ
        else if(dim == 1 || (dim == 2)){
            return arr(i + i_n, j + j_n, k);
        }
    #elif defined(WARPX_DIM_3D)
        else if(dim == 1){
            return arr(i + i_n, j, k + j_n);
        }
        else if(dim == 2){
            return arr(i + i_n, j + j_n, k);
        }
    #else
        else if(dim == 1){
            amrex::Abort("GetNeigh: Only implemented in 2D3V and 3D3V");
        }
        else if(dim == 2){
            return arr(i + i_n, j + j_n, k);
        }
    #endif

        amrex::Abort("GetNeigh: dim must be 0, 1 or 2");

        return -1;
    }


    /**
    * \brief Set the value of arr in the neighbor (i_n, j_n) on the plane with normal 'dim'.
    *
    *        I.E. If dim==0 it return arr(i, j + i_n, k + j_n),
    *             if dim==1 it return arr(i + i_n, j, k + j_n),
    *             if dim==2 it return arr(i + i_n, j + j_n, k)
    *
    * \param[in] arr data to be modified
    * \param[in] val the value to be set
    * \param[in] i, j, k the indices of the "center" cell
    * \param[in] i_n the offset of the neighbor in the first direction
    * \param[in] j_n the offset of the neighbor in the second direction
    * \param[in] dim normal direction to the plane in consideration (0 for x, 1 for y, 2 for z)
    */
    template <class T>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    constexpr
    void
    SetNeigh(const amrex::Array4<T>& arr, const T val,
            const int i, const int j, const int k,
            const int i_n, const int j_n, const int dim){

        if(dim == 0){
            arr(i, j + i_n, k + j_n) = val;
            return;
        }
    #ifdef WARPX_DIM_XZ
        else if(dim == 1 || (dim == 2)){
            arr(i + i_n, j + j_n, k) = val;
            return;
        }
    #elif defined(WARPX_DIM_3D)
        else if(dim == 1){
            arr(i + i_n, j, k + j_n) = val;
            return;
        }
        else if(dim == 2){
            arr(i + i_n, j + j_n, k) = val;
            return;
        }
    #else
        else if(dim == 1){
            amrex::Abort("SetNeigh: Only implemented in 2D3V and 3D3V");
        }
        else if(dim == 2){
            arr(i + i_n, j + j_n, k) = val;
            return;
        }
    #endif

        amrex::Abort("SetNeigh: dim must be 0, 1 or 2");
    }


    /**
    * \brief Get the address of the value of arr in the neighbor (i_n, j_n) on
    * the plane with normal 'dim' (same indexing convention as GetNeigh), for
    * atomic updates of the neighbor's value.
    *
    * \param[in] arr data to be accessed
    * \param[in] i, j, k the indices of the "center" cell
    * \param[in] i_n the offset of the neighbor in the first direction
    * \param[in] j_n the offset of the neighbor in the second direction
    * \param[in] dim normal direction to the plane in consideration (0 for x, 1 for y, 2 for z)
    */
    template <class T>
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    constexpr
    T*
    GetNeighPtr(const amrex::Array4<T>& arr,
            const int i, const int j, const int k,
            const int i_n, const int j_n, const int dim){

        if(dim == 0){
            return &arr(i, j + i_n, k + j_n);
        }
    #ifdef WARPX_DIM_XZ
        else if(dim == 1 || (dim == 2)){
            return &arr(i + i_n, j + j_n, k);
        }
    #elif defined(WARPX_DIM_3D)
        else if(dim == 1){
            return &arr(i + i_n, j, k + j_n);
        }
        else if(dim == 2){
            return &arr(i + i_n, j + j_n, k);
        }
    #else
        else if(dim == 1){
            amrex::Abort("GetNeighPtr: Only implemented in 2D3V and 3D3V");
        }
        else if(dim == 2){
            return &arr(i + i_n, j + j_n, k);
        }
    #endif

        amrex::Abort("GetNeighPtr: dim must be 0, 1 or 2");

        return nullptr;
    }

#ifdef AMREX_USE_EB

#ifndef WARPX_DIM_RZ

    /**
    * \brief For the face of cell pointing in direction idim, return the number of faces
    * we need to intrude with the one-way extension. Returns only one or zero: one if the
    * face can be extended with the the one-way extension, zeros if it can't.
    *
    * \param[in] cell \c Dim3 storing the indices of the face to extended
    * \param[in] S_ext amount of area needed for the extension
    * \param[in] S_red \c Array4 storing the amount of  area each face can still give away
    * \param[in] flag_info_face \c Array4 storing face information
    * \param[in] flag_ext_face \c Array4 storing face information
    * \param[in] idim normal direction to the face in consideration (0 for x, 1 for y, 2 for z)
    */
    AMREX_GPU_DEVICE
    int ComputeNBorrowOneFaceExtension(
        const amrex::Dim3 cell, const amrex::Real S_ext,
        const amrex::Array4<amrex::Real>& S_red,
        const amrex::Array4<int>& flag_info_face,
        const amrex::Array4<int>& flag_ext_face, const int idim)
    {
        const int i = cell.x;
        const int j = cell.y;
        const int k = cell.z;
        int n_borrow = 0;
        bool stop = false;
        for (int i_n = -1; i_n < 2; i_n++) {
            for (int j_n = -1; j_n < 2; j_n++) {
                //This if makes sure that we don't visit the "diagonal neighbours"
                if ((i_n != j_n) && (i_n != -j_n)) {
                    // Here a face is available if it doesn't need to be extended itself and if its
                    // area exceeds Sz_ext. Here we need to take into account if the intruded face
                    // has given away already some area, so we use Sz_red rather than Sz.
                    // If no face is available we don't do anything and we will need to use the
                    // multi-face extensions.
                    const int flag_neigh = GetNeigh(flag_info_face, i, j, k, i_n, j_n, idim);
                    if (GetNeigh(S_red, i, j, k, i_n, j_n, idim) > S_ext
                        && (flag_neigh == FaceInfo::available
                            || flag_neigh == FaceInfo::intruded)
                        && flag_ext_face(i, j, k) && ! stop) {
                        n_borrow += 1;
                        stop = true;
                    }
                }
            }
        }

        return n_borrow;
    }


    /**
    * \brief For the face of cell pointing in direction idim, return the number of faces
    * we need to intrude with the eight-ways extension.
    *
    * \param[in] cell \c Dim3 storing the indices of the face to extended
    * \param[in] S_ext amount of area needed for the extension
    * \param[in] S_red \c Array4 storing the amount of  area each face can still give away
    * \param[in] S \c Array4 storing the area of face
    * \param[in] flag_info_face \c Array4 storing face information
    * \param[in] idim normal direction to the face in consideration (0 for x, 1 for y, 2 for z)
    */
    AMREX_GPU_DEVICE
    int ComputeNBorrowEightFacesExtension(
        const amrex::Dim3 cell, const amrex::Real S_ext,
        const amrex::Array4<amrex::Real> &S_red,
        const amrex::Array4<amrex::Real> &S,
        const amrex::Array4<int> &flag_info_face,
        int idim)
    {
        const int i = cell.x;
        const int j = cell.y;
        const int k = cell.z;
        int n_borrow = 0;
        amrex::Array2D<int, 0, 2, 0, 2> local_avail{};

        for(int i_loc = 0; i_loc <= 2; i_loc++){
            for(int j_loc = 0; j_loc <= 2; j_loc++){
                const int flag = GetNeigh(flag_info_face, i, j, k, i_loc - 1, j_loc - 1, idim);
                local_avail(i_loc, j_loc) = flag == FaceInfo::available
                                            || flag == FaceInfo::intruded;
            }
        }

        amrex::Real denom = local_avail(0, 1) * GetNeigh(S, i, j, k, -1, 0, idim) +
                            local_avail(2, 1) * GetNeigh(S, i, j, k, 1, 0, idim) +
                            local_avail(1, 0) * GetNeigh(S, i, j, k, 0, -1, idim) +
                            local_avail(1, 2) * GetNeigh(S, i, j, k, 0, 1, idim) +
                            local_avail(0, 0) * GetNeigh(S, i, j, k, -1, -1, idim) +
                            local_avail(2, 0) * GetNeigh(S, i, j, k, 1, -1, idim) +
                            local_avail(0, 2) * GetNeigh(S, i, j, k, -1, 1, idim) +
                            local_avail(2, 2) * GetNeigh(S, i, j, k, 1, 1, idim);

        bool neg_face = true;

        while(denom >= S_ext && neg_face && denom > 0){
            neg_face = false;
            for (int i_n = -1; i_n < 2; i_n++) {
                for (int j_n = -1; j_n < 2; j_n++) {
                    if(local_avail(i_n + 1, j_n + 1)){
                        const amrex::Real patch = S_ext * GetNeigh(S, i, j, k, i_n, j_n, idim) / denom;
                        if(GetNeigh(S_red, i, j, k, i_n, j_n, idim) - patch <= 0) {
                            neg_face = true;
                            local_avail(i_n + 1, j_n + 1) = false;
                        }
                    }
                }
            }

            denom = local_avail(0, 1) * GetNeigh(S, i, j, k, -1, 0, idim) +
                    local_avail(2, 1) * GetNeigh(S, i, j, k, 1, 0, idim) +
                    local_avail(1, 0) * GetNeigh(S, i, j, k, 0, -1, idim) +
                    local_avail(1, 2) * GetNeigh(S, i, j, k, 0, 1, idim) +
                    local_avail(0, 0) * GetNeigh(S, i, j, k, -1, -1, idim) +
                    local_avail(2, 0) * GetNeigh(S, i, j, k, 1, -1, idim) +
                    local_avail(0, 2) * GetNeigh(S, i, j, k, -1, 1, idim) +
                    local_avail(2, 2) * GetNeigh(S, i, j, k, 1, 1, idim);
        }

        // We count the number of entries in local_avail which are still True, this is the number of
        // neighboring faces which are intruded
        for(int ii = 0; ii < 3; ii++) {
            for (int jj = 0; jj < 3; jj++) {
                n_borrow += local_avail(ii, jj);
            }
        }

        return n_borrow;
    }

#endif //WARPX_DIM_RZ

#endif //AMREX_USE_EB
}


void
WarpX::ComputeFaceExtensions ()
{
    if (!EB::enabled()) {
        throw std::runtime_error("ComputeFaceExtensions only works when EBs are enabled at runtime");
    }
#ifdef AMREX_USE_EB
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

    amrex::Array1D<int, 0, 2> N_ext_faces = ::CountExtFaces(m_flag_ext_face, maxLevel());
    ablastr::warn_manager::WMRecordWarning("Embedded Boundary",
            "Faces to be extended in x:\t" + std::to_string(N_ext_faces(0)) + "\n"
            +"Faces to be extended in y:\t" + std::to_string(N_ext_faces(1)) + "\n"
            +"Faces to be extended in z:\t" + std::to_string(N_ext_faces(2)),
            ablastr::warn_manager::WarnPriority::low
    );

    const auto Bfield = m_fields.get_alldirs(FieldType::Bfield_fp, maxLevel());
    ::init_borrowing(m_borrowing[maxLevel()], Bfield);

    // Cross-box bookkeeping: each fab decides borrowing only for the faces it
    // owns, but lending faces may be ghosts or non-owned copies of shared
    // nodal planes. The lent_area must be accumulated and then reduced to
    // owners after the 1- and 8-way passes.  Single-box non-periodic layouts
    // skip reductions.
    //
    // The layout is read off the field, not off AmrMesh::boxArray(): during
    // init from scratch, AmrMesh::MakeNewGrids calls MakeNewLevelFromScratch
    // (-> InitLevelData -> InitializeEBGridData -> here) BEFORE SetBoxArray
    // publishes grids[lev], so boxArray(maxLevel()) is still empty at this
    // point and would silently skip the sync. The field's own BoxArray is
    // always the live one.
    m_ect_needs_seam_sync = (Bfield[0]->boxArray().size() > 1
                             ||  Geom(maxLevel()).isAnyPeriodic());

    std::array< std::unique_ptr<amrex::MultiFab>, 3 > lent_area;
    std::array< std::unique_ptr<amrex::MultiFab>, 3 > area_before;
    std::array< std::unique_ptr<amrex::iMultiFab>, 3 > info_before, ext_before;
    for (int idim = 0; idim < 3; ++idim) {
        auto const& Bmf = *m_fields.get(FieldType::Bfield_fp, Direction{idim}, maxLevel());
        lent_area[idim] = std::make_unique<amrex::MultiFab>(
            Bmf.boxArray(), Bmf.DistributionMap(), 1, amrex::IntVect(1));
        lent_area[idim]->setVal(0.0);
        if (m_ect_needs_seam_sync) {
            area_before[idim] = std::make_unique<amrex::MultiFab>(
                Bmf.boxArray(), Bmf.DistributionMap(), 1, 1);
            info_before[idim] = std::make_unique<amrex::iMultiFab>(
                Bmf.boxArray(), Bmf.DistributionMap(), 1, 1);
            ext_before[idim] = std::make_unique<amrex::iMultiFab>(
                Bmf.boxArray(), Bmf.DistributionMap(), 1, 0);
        }
    }

    // Retain the committed state, including physical-boundary ghosts. Only faces
    // that still need extension at the start of this pass can acquire new loans.
    auto const save_pass_state = [&] () {
        if (!m_ect_needs_seam_sync) { return; }
        for (int idim = 0; idim < 3; ++idim) {
            amrex::MultiFab::Copy(*area_before[idim],
                *m_fields.get(FieldType::area_mod, Direction{idim}, maxLevel()), 0, 0, 1, 1);
            amrex::iMultiFab::Copy(*info_before[idim],
                *m_flag_info_face[maxLevel()][idim], 0, 0, 1, 1);
            amrex::iMultiFab::Copy(*ext_before[idim],
                *m_flag_ext_face[maxLevel()][idim], 0, 0, 1, 0);
        }
    };

    // Reduce the lent-area records to the owners: apply only the remote part
    // (total minus this fab's own records, which were already subtracted
    // directly), mark the lenders that a remote fab borrowed from, then make
    // all copies of area_mod and of the flag fields owner-consistent and
    // ghost-fresh for the next pass.
    //
    // A face is marked intruded exactly when the remote part is non-zero.
    // Both passes record a lent area only once the borrow is known to have
    // succeeded, so a face that a rolled-back extension had briefly taken
    // area from contributes exactly zero here, and is neither charged nor
    // marked. Marking between the passes is safe because FaceInfo::available
    // and FaceInfo::intruded are both lendable, so it changes no availability
    // decision in the pass that follows.
    auto const sync_lent_areas = [&] (char const* phase) {
        if (!m_ect_needs_seam_sync) { return; }
        const auto& period = Geom(maxLevel()).periodicity();
        for (int idim = 0; idim < 3; ++idim) {
            auto& lent = *lent_area[idim];
            amrex::MultiFab lent_local(lent.boxArray(), lent.DistributionMap(), 1,
                                       amrex::IntVect(0));
            amrex::MultiFab::Copy(lent_local, lent, 0, 0, 1, 0);
            lent.SumBoundary(0, 1, lent.nGrowVect(), amrex::IntVect(0), period);
            auto* S_mod_mf = m_fields.get(FieldType::area_mod, Direction{idim}, maxLevel());
            auto* info_mf = m_flag_info_face[maxLevel()][idim].get();
            for (amrex::MFIter mfi(lent); mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.validbox();
                auto const& tot = lent.const_array(mfi);
                auto const& loc = lent_local.const_array(mfi);
                auto const& S_mod = S_mod_mf->array(mfi);
                auto const& info = info_mf->array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k){
                    const amrex::Real rem = tot(i, j, k) - loc(i, j, k);
                    // only-touch-if-changed keeps untouched faces bit-identical
                    if (rem != amrex::Real(0.)) {
                        S_mod(i, j, k) -= rem;
                        // The borrower set the intruded flag in its own copy
                        // of this face, which is a ghost entry or a non-owned
                        // copy of a shared nodal plane; record it here on the
                        // owner
                        if (info(i, j, k) == FaceInfo::available) {
                            info(i, j, k) = FaceInfo::intruded;
                        }
                    }
                });
            }
            S_mod_mf->OverrideSync(period);
            S_mod_mf->FillBoundary(period);

            // Local atomic reservations cannot prevent different fabs from spending
            // the same donor budget. Freeze the conflicts before rejecting borrowers:
            // otherwise an early refund could hide a conflict from a later borrower.
            amrex::iMultiFab conflict(lent.boxArray(), lent.DistributionMap(), 1, 1);
            conflict.setVal(0);
            for (amrex::MFIter mfi(lent); mfi.isValid(); ++mfi) {
                auto const& remaining = S_mod_mf->const_array(mfi);
                auto const& before = area_before[idim]->const_array(mfi);
                auto const& old_info = info_before[idim]->const_array(mfi);
                auto const& total = lent.const_array(mfi);
                auto const& bad = conflict.array(mfi);
                amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    bool const donor = old_info(i,j,k) == FaceInfo::available
                                    || old_info(i,j,k) == FaceInfo::intruded;
                    amrex::Real const budget = before(i,j,k) - total(i,j,k);
                    bad(i,j,k) = donor && total(i,j,k) > 0 &&
                        (!amrex::Math::isfinite(remaining(i,j,k)) || remaining(i,j,k) <= 0
                         || !amrex::Math::isfinite(budget) || budget <= 0);
                });
            }
            conflict.OverrideSync(period);
            if (conflict.max(0, 0) != 0) {
                ablastr::utils::communication::FillBoundary(conflict, period);
                lent.setVal(0.0);
                amrex::ReduceOps<amrex::ReduceOpSum> reject_ops;
                amrex::ReduceData<amrex::Long> reject_data(reject_ops);
                for (amrex::MFIter mfi(lent); mfi.isValid(); ++mfi) {
                    auto const& bad = conflict.const_array(mfi);
                    auto const& pending = ext_before[idim]->const_array(mfi);
                    auto const& owner = m_ect_face_owner_mask[maxLevel()][idim]->const_array(mfi);
                    auto const& before = area_before[idim]->const_array(mfi);
                    auto const& remaining = S_mod_mf->array(mfi);
                    auto const& ext = m_flag_ext_face[maxLevel()][idim]->array(mfi);
                    auto& borrowing = (*m_borrowing[maxLevel()][idim])[mfi];
                    auto const& size = borrowing.size.array();
                    auto const& pointer = borrowing.inds_pointer.array();
                    auto const* neighbors = borrowing.neigh_faces.data();
                    auto const* patches = borrowing.area.data();
                    // Rejection is per borrower, including every patch of an eight-way
                    // extension. Previously committed loans are left untouched.
                    reject_ops.eval(mfi.validbox(), reject_data,
                        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<amrex::Long> {
                            if (!owner(i,j,k) || !pending(i,j,k)) { return {0}; }
                            bool reject = false;
                            for (int n = 0; n < size(i,j,k); ++n) {
                                int const ind = pointer(i,j,k)[n];
                                auto const offset = FaceInfoBox::uint8_to_inds(neighbors[ind]);
                                reject = reject || ::GetNeigh(bad, i,j,k, offset(0),offset(1),idim);
                            }
                            if (reject) {
                                size(i,j,k) = 0;
                                pointer(i,j,k) = nullptr;
                                ext(i,j,k) = 1;
                                remaining(i,j,k) = before(i,j,k);
                            }
                            return {reject};
                        });

                    auto const& surviving = lent.array(mfi);
                    // Scatter surviving NEW loans exactly once. This is not a SIMD
                    // loop: different borrowers can update the same donor on the CPU.
                    amrex::For(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        if (!owner(i,j,k) || !pending(i,j,k)) { return; }
                        for (int n = 0; n < size(i,j,k); ++n) {
                            int const ind = pointer(i,j,k)[n];
                            auto const offset = FaceInfoBox::uint8_to_inds(neighbors[ind]);
                            amrex::Gpu::Atomic::AddNoRet(
                                ::GetNeighPtr(surviving, i,j,k, offset(0),offset(1),idim),
                                patches[ind]);
                        }
                    });
                }
                amrex::Long rejected = amrex::get<0>(reject_data.value());
                amrex::ParallelDescriptor::ReduceLongSum(rejected);
                lent.SumBoundary(0, 1, lent.nGrowVect(), amrex::IntVect(0), period);
                for (amrex::MFIter mfi(lent); mfi.isValid(); ++mfi) {
                    auto const& surviving = lent.const_array(mfi);
                    auto const& before = area_before[idim]->const_array(mfi);
                    auto const& old_info = info_before[idim]->const_array(mfi);
                    auto const& remaining = S_mod_mf->array(mfi);
                    auto const& info = info_mf->array(mfi);
                    // SumBoundary writes valid cells only; outside-domain ghosts
                    // retain their local loans. FillBoundary replaces internal ghosts.
                    amrex::ParallelFor(lent[mfi].box(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        if (old_info(i,j,k) == FaceInfo::available ||
                            old_info(i,j,k) == FaceInfo::intruded) {
                            remaining(i,j,k) = before(i,j,k) - surviving(i,j,k);
                            info(i,j,k) = surviving(i,j,k) > 0
                                ? FaceInfo::intruded : old_info(i,j,k);
                        }
                    });
                }
                S_mod_mf->OverrideSync(period);
                S_mod_mf->FillBoundary(period);
                if (verbose > 1) {
                    amrex::Print() << "ECT rejected extensions: phase=" << phase
                                   << " dir=" << idim << " count=" << rejected << '\n';
                }
            }
            // These are integer flag fields (iMultiFab); the shared-seam
            // reconciliation between owners is done by OverrideSync above, so
            // the ablastr comms Fill interface only needs to propagate ghosts.
            // The iMultiFab overload has no nodal_sync option (no
            // FillBoundaryAndSync for integers), hence the period-only call.
            info_mf->OverrideSync(period);
            ablastr::utils::communication::FillBoundary(*info_mf, period);
            m_flag_ext_face[maxLevel()][idim]->OverrideSync(period);
            ablastr::utils::communication::FillBoundary(
                *m_flag_ext_face[maxLevel()][idim], period);
            lent.setVal(0.0);
        }
    };

    // Check the actual ECT control areas, rather than geometric volume fractions.
    // Covered faces and duplicate nodal copies are not ECT control volumes.
    auto const check_areas = [&] (char const* phase) {
#ifdef WARPX_DIM_XZ
        constexpr int first_dir = 1;
        constexpr int last_dir = 2;
#else
        constexpr int first_dir = 0;
        constexpr int last_dir = 3;
#endif
        for (int idim = first_dir; idim < last_dir; ++idim) {
            auto const& areas = *m_fields.get(FieldType::area_mod, Direction{idim}, maxLevel());
            amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMin> ops;
            amrex::ReduceData<amrex::Long, amrex::Long, amrex::Real> data(ops);
            for (amrex::MFIter mfi(areas); mfi.isValid(); ++mfi) {
                auto const& remaining = areas.const_array(mfi);
                auto const& geometric = m_fields.get(
                    FieldType::face_areas, Direction{idim}, maxLevel())->const_array(mfi);
                auto const& owner = m_ect_face_owner_mask[maxLevel()][idim]->const_array(mfi);
                ops.eval(mfi.validbox(), data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    -> amrex::GpuTuple<amrex::Long, amrex::Long, amrex::Real> {
                        bool const active = owner(i,j,k) && geometric(i,j,k) > 0;
                        amrex::Real const area = remaining(i,j,k);
                        bool const invalid = active && (!amrex::Math::isfinite(area) || area <= 0);
                        if (invalid) {
                            AMREX_DEVICE_PRINTF(
                                "Invalid ECT area: dir=%d index=(%d,%d,%d) remaining=%.17g\n",
                                idim, i, j, k, static_cast<double>(area));
                        }
                        return {active, invalid, active ? area :
                            std::numeric_limits<amrex::Real>::max()};
                    });
            }
            auto result = data.value();
            amrex::Long active = amrex::get<0>(result);
            amrex::Long invalid = amrex::get<1>(result);
            amrex::Real minimum = amrex::get<2>(result);
            amrex::ParallelDescriptor::ReduceLongSum(active);
            amrex::ParallelDescriptor::ReduceLongSum(invalid);
            amrex::ParallelDescriptor::ReduceRealMin(minimum);
            WARPX_ALWAYS_ASSERT_WITH_MESSAGE(invalid == 0,
                "Nonpositive or nonfinite ECT area after " + std::string(phase) +
                " at level " + std::to_string(maxLevel()) + ", direction " +
                std::to_string(idim));
            if (verbose > 1) {
                amrex::Print() << "ECT area check: phase=" << phase << " level=" << maxLevel()
                               << " dir=" << idim << " active=" << active
                               << " min=" << minimum << " invalid=" << invalid << '\n';
            }
        }
    };

    save_pass_state();
    ComputeOneWayExtensions(lent_area);
    sync_lent_areas("one-way");
    check_areas("one-way");

    amrex::Array1D<int, 0, 2> N_ext_faces_after_one_way = ::CountExtFaces(m_flag_ext_face, maxLevel());
    ablastr::warn_manager::WMRecordWarning("Embedded Boundary",
            "Faces to be extended after one way extension in x:\t"
            + std::to_string(N_ext_faces_after_one_way(0)) + "\n"
            +"Faces to be extended after one way extension in y:\t"
            + std::to_string(N_ext_faces_after_one_way(1)) + "\n"
            +"Faces to be extended after one way extension in z:\t"
            + std::to_string(N_ext_faces_after_one_way(2)),
            ablastr::warn_manager::WarnPriority::low
    );

    save_pass_state();
    ComputeEightWaysExtensions(lent_area);
    sync_lent_areas("eight-way");
    check_areas("eight-way");

    ::shrink_borrowing(m_borrowing[maxLevel()], Bfield);

    amrex::Array1D<int, 0, 2> N_ext_faces_after_eight_ways = ::CountExtFaces(m_flag_ext_face, maxLevel());
    ablastr::warn_manager::WMRecordWarning("Embedded Boundary",
            "Faces to be extended after eight ways extension in x:\t"
            + std::to_string(N_ext_faces_after_eight_ways(0)) + "\n"
            +"Faces to be extended after eight ways extension in y:\t"
            + std::to_string(N_ext_faces_after_eight_ways(1)) + "\n"
            +"Faces to be extended after eight ways extension in z:\t"
            + std::to_string(N_ext_faces_after_eight_ways(2)),
            ablastr::warn_manager::WarnPriority::low
    );

    bool using_bck = false;

    // If any cell could not be extended we use the BCK method to stabilize them
#if !defined(WARPX_DIM_XZ) && !defined(WARPX_DIM_RZ)
    if (N_ext_faces_after_eight_ways(0) > 0) {
        ::ApplyBCKCorrection<0>(
            CellSize(maxLevel()), m_fields, maxLevel(),
            m_flag_ext_face, m_flag_info_face);
        using_bck = true;
    }
#endif

    if (N_ext_faces_after_eight_ways(1) > 0) {
        ::ApplyBCKCorrection<1>(
            CellSize(maxLevel()), m_fields, maxLevel(),
            m_flag_ext_face, m_flag_info_face);
        using_bck = true;
    }

#if !defined(WARPX_DIM_XZ) && !defined(WARPX_DIM_RZ)
    if (N_ext_faces_after_eight_ways(2) > 0) {
        ::ApplyBCKCorrection<2>(
            CellSize(maxLevel()), m_fields, maxLevel(),
            m_flag_ext_face, m_flag_info_face);
        using_bck = true;
    }
#endif

    if(using_bck) {
        ablastr::warn_manager::WMRecordWarning("Embedded Boundary",
                             "Some faces could not be stabilized with the ECT and the BCK correction was used.\n"
                             "The BCK correction will be used for:\n"
                             "-" + std::to_string(N_ext_faces_after_eight_ways(0)) + " x-faces\n"
                             + "-" + std::to_string(N_ext_faces_after_eight_ways(1)) + " y-faces\n"
                             + "-" + std::to_string(N_ext_faces_after_eight_ways(2)) + " z-faces\n",
                            ablastr::warn_manager::WarnPriority::low
        );
    }
    check_areas("final");
#endif
}

void
WarpX::ComputeOneWayExtensions (
    std::array< std::unique_ptr<amrex::MultiFab>, 3 >& lent_area)
{
    amrex::ignore_unused(lent_area);
    if (!EB::enabled()) {
        throw std::runtime_error("ComputeOneWayExtensions only works when EBs are enabled at runtime");
    }
#ifdef AMREX_USE_EB
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;
#ifndef WARPX_DIM_RZ
    auto const eb_fact = fieldEBFactory(maxLevel());

    auto const &cell_size = CellSize(maxLevel());

    const amrex::Real dx = cell_size[0];
    const amrex::Real dy = cell_size[1];
    const amrex::Real dz = cell_size[2];

    // Do the extensions
#ifdef WARPX_DIM_XZ
    // In 2D we change the extrema of the for loop so that we only have the case idim=1
    for(int idim = 1; idim < AMREX_SPACEDIM; ++idim) {
#elif defined(WARPX_DIM_3D)
        for(int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
#else
        WARPX_ABORT_WITH_MESSAGE(
            "ComputeOneWayExtensions: Only implemented in 2D3V and 3D3V");
#endif
        for (amrex::MFIter mfi(*m_fields.get(FieldType::Bfield_fp, Direction{idim}, maxLevel())); mfi.isValid(); ++mfi) {

            amrex::Box const &box = mfi.validbox();
            auto const &S = m_fields.get(FieldType::face_areas, Direction{idim}, maxLevel())->array(mfi);
            auto const &flag_ext_face = m_flag_ext_face[maxLevel()][idim]->array(mfi);
            auto const &flag_info_face = m_flag_info_face[maxLevel()][idim]->array(mfi);
            auto &borrowing = (*m_borrowing[maxLevel()][idim])[mfi];
            auto const &borrowing_inds_pointer = borrowing.inds_pointer.array();
            auto const &borrowing_size = borrowing.size.array();
            amrex::Long const ncells = box.numPts();
            int* borrowing_inds = borrowing.inds.data();
            FaceInfoBox::Neighbours* borrowing_neigh_faces = borrowing.neigh_faces.data();
            amrex::Real* borrowing_area = borrowing.area.data();
            int& vecs_size = borrowing.vecs_size;

            auto const &S_mod = m_fields.get(FieldType::area_mod, Direction{idim}, maxLevel())->array(mfi);

            auto const &owner = m_ect_face_owner_mask[maxLevel()][idim]->const_array(mfi);
            auto const &lent = lent_area[idim]->array(mfi);

            const auto &lx = m_fields.get(FieldType::edge_lengths, Direction{0}, maxLevel())->array(mfi);
            const auto &ly = m_fields.get(FieldType::edge_lengths, Direction{1}, maxLevel())->array(mfi);
            const auto &lz = m_fields.get(FieldType::edge_lengths, Direction{2}, maxLevel())->array(mfi);

            vecs_size = amrex::Scan::PrefixSum<int>(ncells,
                                                    [=] AMREX_GPU_DEVICE (int icell) {
                const amrex::Dim3 cell = box.atOffset(icell).dim3();
                const int i = cell.x;
                const int j = cell.y;
                const int k = cell.z;
                // Only the owner copy of a face decides its borrowing (faces
                // on shared nodal planes exist in two fabs)
                if (owner(i, j, k) == 0) {
                    return 0;
                }
                // If the face doesn't need to be extended break the loop
                if (!flag_ext_face(i, j, k)) {
                    return 0;
                }

                const amrex::Real S_stab = ::ComputeSStab(i, j, k, lx, ly, lz, dx, dy, dz, idim);

                const amrex::Real S_ext = S_stab - S(i, j, k);
                const int n_borrow =
                    ::ComputeNBorrowOneFaceExtension(cell, S_ext, S_mod, flag_info_face,
                                                   flag_ext_face, idim);


              borrowing_size(i, j, k) = n_borrow;
                return n_borrow;
            },
                                                [=] AMREX_GPU_DEVICE (int icell, int ps){
                const amrex::Dim3 cell = box.atOffset(icell).dim3();
                const int i = cell.x;
                const int j = cell.y;
                const int k = cell.z;
                const int nborrow = borrowing_size(i, j, k);
                if (nborrow == 0) {
                    borrowing_inds_pointer(i, j, k) = nullptr;
                } else{
                    borrowing_inds_pointer(i, j, k) = borrowing_inds + ps;

                    const amrex::Real S_stab = ::ComputeSStab(i, j, k, lx, ly, lz, dx, dy, dz, idim);

                    const amrex::Real S_ext = S_stab - S(i, j, k);
                    for (int i_n = -1; i_n < 2; i_n++) {
                        for (int j_n = -1; j_n < 2; j_n++) {
                            //This if makes sure that we don't visit the "diagonal neighbours"
                            if (i_n != j_n && i_n != -j_n){
                                // Here a face is available if it doesn't need to be extended itself and if its
                                // area exceeds Sz_ext. Here we need to take into account if the intruded face
                                // has given away already some area, so we use Sz_red rather than Sz.
                                // If no face is available we don't do anything and we will need to use the
                                // multi-face extensions.
                                // The area is taken with an atomic test-and-subtract: on GPU
                                // several faces can try to borrow from the same intruded face
                                // concurrently, and a plain read-test-write lets the intruded
                                // face give the same area away more than once.
                                //
                                // *Atomically* decrement `S_mod` of the neighboring cell by
                                // `S_ext` under the condition that this is possible (i.e. that
                                // S_mod-S_ext is positive, and the cell is marked as available
                                // for borrowing). If this indeed updated `S_mod`, it returns
                                // `true` for `borrowed`. For the syntax, see
                                // https://amrex-codes.github.io/amrex/doxygen/namespaceamrex_1_1Gpu_1_1Atomic.html
                                const bool borrowed = amrex::Gpu::Atomic::If(
                                    ::GetNeighPtr(S_mod, i, j, k, i_n, j_n, idim), // address to atomically update
                                    S_ext, // value to combine
                                    amrex::Minus<amrex::Real>(), // operation to perform when combining the value
                                    // condition: callable that gets called with rem=S_mod-S_ext.
                                    // The `flag_ext_face` test also stops this loop after the
                                    // first successful borrow, as it is cleared just below.
                                    [=] (amrex::Real rem) {
                                        const int flag_neigh = ::GetNeigh(flag_info_face, i, j, k, i_n, j_n, idim);
                                        return rem > amrex::Real(0.)
                                            && (flag_neigh == FaceInfo::available
                                                || flag_neigh == FaceInfo::intruded)
                                            && flag_ext_face(i, j, k);
                                    });

                                if (borrowed) {
                                    // Insert the index of the face info
                                    borrowing_inds[ps] = ps;
                                    // Store the information about the intruded face in the dataset of the
                                    // faces which are borrowing area
                                    FaceInfoBox::addConnectedNeighbor(i_n, j_n, ps,
                                                                      borrowing_neigh_faces);
                                    borrowing_area[ps] = S_ext;

                                    ::SetNeigh(flag_info_face,
                                               static_cast<int>(FaceInfo::intruded),
                                               i, j, k, i_n, j_n, idim);
                                    // Record the lent area for the cross-box reduction
                                    // (the lender may live in a ghost entry or a non-owned
                                    // copy of a shared nodal plane)
                                    amrex::Gpu::Atomic::AddNoRet(
                                        ::GetNeighPtr(lent, i, j, k, i_n, j_n, idim), S_ext);
                                    // Add the area to the intruding face.
                                    S_mod(i, j, k) = S(i, j, k) + S_ext;
                                    flag_ext_face(i, j, k) = false;
                                }
                            }
                        }
                    }
                    // The counting pass reserved one slot for this face, but the atomic
                    // test-and-subtract above fails if a concurrently extended face drained
                    // the intruded face in the meantime. The face is then still flagged, and
                    // has to report that it borrowed nothing: the solver reads
                    // `borrowing_size` entries starting at `*borrowing_inds_pointer` (see
                    // EvolveBCartesianECT), which were never filled in. The face itself is
                    // left to the eight-ways extension.
                    if (flag_ext_face(i, j, k)) {
                        borrowing_size(i, j, k) = 0;
                        borrowing_inds_pointer(i, j, k) = nullptr;
                    }
                }
            }, amrex::Scan::Type::exclusive);
        }
    }

#endif
#endif
}


void
WarpX::ComputeEightWaysExtensions (
    std::array< std::unique_ptr<amrex::MultiFab>, 3 >& lent_area)
{
    amrex::ignore_unused(lent_area);
    if (!EB::enabled()) {
        throw std::runtime_error("ComputeEightWaysExtensions only works when EBs are enabled at runtime");
    }
#ifdef AMREX_USE_EB
    using namespace amrex::literals;
    using ablastr::fields::Direction;
    using warpx::fields::FieldType;

#ifndef WARPX_DIM_RZ
    auto const &cell_size = CellSize(maxLevel());

    const amrex::Real dx = cell_size[0];
    const amrex::Real dy = cell_size[1];
    const amrex::Real dz = cell_size[2];

    // Do the extensions
#ifdef WARPX_DIM_XZ
    // In 2D we change the extrema of the for loop so that we only have the case idim=1
    for(int idim = 1; idim < AMREX_SPACEDIM; ++idim) {
#elif defined(WARPX_DIM_3D)
        for(int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
#else
        WARPX_ABORT_WITH_MESSAGE(
            "ComputeEightWaysExtensions: Only implemented in 2D3V and 3D3V");
#endif
        for (amrex::MFIter mfi(*m_fields.get(FieldType::Bfield_fp, Direction{idim}, maxLevel())); mfi.isValid(); ++mfi) {

            amrex::Box const &box = mfi.validbox();

            auto const &S = m_fields.get(FieldType::face_areas, Direction{idim}, maxLevel())->array(mfi);
            auto const &flag_ext_face = m_flag_ext_face[maxLevel()][idim]->array(mfi);
            auto const &flag_info_face = m_flag_info_face[maxLevel()][idim]->array(mfi);
            auto &borrowing = (*m_borrowing[maxLevel()][idim])[mfi];
            auto const &borrowing_inds_pointer = borrowing.inds_pointer.array();
            auto const &borrowing_size = borrowing.size.array();
            amrex::Long const ncells = box.numPts();
            int* borrowing_inds = borrowing.inds.data();
            FaceInfoBox::Neighbours* borrowing_neigh_faces = borrowing.neigh_faces.data();
            amrex::Real* borrowing_area = borrowing.area.data();
            int& vecs_size = borrowing.vecs_size;

            auto const &S_mod = m_fields.get(FieldType::area_mod, Direction{idim}, maxLevel())->array(mfi);

            auto const &owner = m_ect_face_owner_mask[maxLevel()][idim]->const_array(mfi);
            auto const &lent = lent_area[idim]->array(mfi);

            const auto &lx = m_fields.get(FieldType::edge_lengths, Direction{0}, maxLevel())->array(mfi);
            const auto &ly = m_fields.get(FieldType::edge_lengths, Direction{1}, maxLevel())->array(mfi);
            const auto &lz = m_fields.get(FieldType::edge_lengths, Direction{2}, maxLevel())->array(mfi);

            vecs_size += amrex::Scan::PrefixSum<int>(ncells,
                                                     [=] AMREX_GPU_DEVICE (int icell){
                const amrex::Dim3 cell = box.atOffset(icell).dim3();
                const int i = cell.x;
                const int j = cell.y;
                const int k = cell.z;
                // Only the owner copy of a face decides its borrowing
                if (owner(i, j, k) == 0) {
                    return 0;
                }
                // If the face doesn't need to be extended break the loop
                if (!flag_ext_face(i, j, k)) {
                    return 0;
                }
                const amrex::Real S_stab = ::ComputeSStab(i, j, k, lx, ly, lz, dx, dy, dz, idim);

                const amrex::Real S_ext = S_stab - S(i, j, k);
                const int n_borrow = ::ComputeNBorrowEightFacesExtension(cell, S_ext, S_mod, S,
                                                                       flag_info_face, idim);

              borrowing_size(i, j, k) = n_borrow;
                return n_borrow;
            },
            [=] AMREX_GPU_DEVICE (int icell, int ps) {

                ps += vecs_size;

                const amrex::Dim3 cell = box.atOffset(icell).dim3();
                const int i = cell.x;
                const int j = cell.y;
                const int k = cell.z;

                if (!flag_ext_face(i, j, k)) {
                    return;
                }

                const int nborrow = borrowing_size(i, j, k);
                if (nborrow == 0) {
                    borrowing_inds_pointer(i, j, k) = nullptr;
                } else {
                    borrowing_inds_pointer(i, j, k) = borrowing_inds + ps;

                    S_mod(i, j, k) = S(i, j, k);
                    const amrex::Real S_stab = ::ComputeSStab(i, j, k, lx, ly, lz, dx, dy, dz, idim);

                    const amrex::Real S_ext = S_stab - S(i, j, k);
                    amrex::Array2D<amrex::Real, 0, 2, 0, 2> local_avail{};
                    for(int i_loc = 0; i_loc <= 2; i_loc++){
                        for(int j_loc = 0; j_loc <= 2; j_loc++){
                            auto const flag = ::GetNeigh(flag_info_face, i, j, k, i_loc - 1, j_loc - 1, idim);
                            local_avail(i_loc, j_loc) = flag == FaceInfo::available
                                                        || flag == FaceInfo::intruded;
                        }
                    }

                    amrex::Real denom = local_avail(0, 1) * ::GetNeigh(S, i, j, k, -1, 0, idim) +
                                        local_avail(2, 1) * ::GetNeigh(S, i, j, k, 1, 0, idim) +
                                        local_avail(1, 0) * ::GetNeigh(S, i, j, k, 0, -1, idim) +
                                        local_avail(1, 2) * ::GetNeigh(S, i, j, k, 0, 1, idim) +
                                        local_avail(0, 0) * ::GetNeigh(S, i, j, k, -1, -1, idim) +
                                        local_avail(2, 0) * ::GetNeigh(S, i, j, k, 1, -1, idim) +
                                        local_avail(0, 2) * ::GetNeigh(S, i, j, k, -1, 1, idim) +
                                        local_avail(2, 2) * ::GetNeigh(S, i, j, k, 1, 1, idim);

                    bool neg_face = true;

                    while(denom >= S_ext && neg_face && denom > 0){
                        neg_face = false;
                        for (int i_n = -1; i_n < 2; i_n++) {
                            for (int j_n = -1; j_n < 2; j_n++) {
                                if (local_avail(i_n + 1, j_n + 1) != 0_rt){
                                    const amrex::Real patch = S_ext * ::GetNeigh(S, i, j, k, i_n, j_n, idim) / denom;
                                    if(::GetNeigh(S_mod, i, j, k, i_n, j_n, idim) - patch <= 0) {
                                        neg_face = true;
                                        local_avail(i_n + 1, j_n + 1) = false;
                                    }
                                }
                            }
                        }

                        denom = local_avail(0, 1) * ::GetNeigh(S, i, j, k, -1, 0, idim) +
                                local_avail(2, 1) * ::GetNeigh(S, i, j, k, 1, 0, idim) +
                                local_avail(1, 0) * ::GetNeigh(S, i, j, k, 0, -1, idim) +
                                local_avail(1, 2) * ::GetNeigh(S, i, j, k, 0, 1, idim) +
                                local_avail(0, 0) * ::GetNeigh(S, i, j, k, -1, -1, idim) +
                                local_avail(2, 0) * ::GetNeigh(S, i, j, k, 1, -1, idim) +
                                local_avail(0, 2) * ::GetNeigh(S, i, j, k, -1, 1, idim) +
                                local_avail(2, 2) * ::GetNeigh(S, i, j, k, 1, 1, idim);
                    }

                    if(denom >= S_ext){
                        S_mod(i, j, k) = S(i, j, k);
                        int count = 0;
                        // The extension is all-or-nothing: a face that got only some of its
                        // patches would not reach its stable area, and the area it did take
                        // would be lost to the faces that lent it, since the ECT update of an
                        // intruded face assumes that the area it lent is accounted for by the
                        // face that borrowed it (see EvolveBCartesianECT).
                        bool all_borrowed = true;
                        for (int i_n = -1; i_n < 2; i_n++) {
                            for (int j_n = -1; j_n < 2; j_n++) {
                                if(local_avail(i_n + 1, j_n + 1) != 0_rt){
                                    if (count == nborrow) {
                                        // The borrowing pass found more available neighbors
                                        // than the counting pass reserved slots for
                                        all_borrowed = false;
                                        continue;
                                    }
                                    const amrex::Real patch = S_ext * ::GetNeigh(S, i, j, k, i_n, j_n, idim) / denom;
                                    // Atomic test-and-subtract, for the same reason as in
                                    // ComputeOneWayExtensions: an intruded face shared by
                                    // concurrently extended faces must not give the same
                                    // area away more than once
                                    const bool borrowed = amrex::Gpu::Atomic::If(
                                        ::GetNeighPtr(S_mod, i, j, k, i_n, j_n, idim),
                                        patch, amrex::Minus<amrex::Real>(),
                                        [=] (amrex::Real rem) {
                                            return rem > amrex::Real(0.);
                                        });
                                    if (!borrowed) {
                                        all_borrowed = false;
                                        continue;
                                    }
                                    borrowing_inds[ps + count] = ps + count;
                                    FaceInfoBox::addConnectedNeighbor(i_n, j_n, ps + count,
                                                                      borrowing_neigh_faces);
                                    borrowing_area[ps + count] = patch;

                                    ::SetNeigh(flag_info_face,
                                               static_cast<int>(FaceInfo::intruded),
                                               i, j, k, i_n, j_n, idim);

                                    S_mod(i, j, k) += patch;
                                    count +=1;
                                }
                            }
                        }
                        if (!all_borrowed) {
                            // Give the area of the successful patches back, and leave the face
                            // flagged so that it is stabilized by the BCK correction instead
                            for (int n = 0; n < count; n++) {
                                auto const vec =
                                    FaceInfoBox::uint8_to_inds(borrowing_neigh_faces[ps + n]);
                                amrex::Gpu::Atomic::AddNoRet(
                                    ::GetNeighPtr(S_mod, i, j, k, vec(0), vec(1), idim),
                                    borrowing_area[ps + n]);
                            }
                            count = 0;
                            S_mod(i, j, k) = S(i, j, k);
                        } else {
                            // Record the lent areas for the cross-box reduction, now that
                            // the extension is known to have fully succeeded. Restoring
                            // S_mod above is enough within this fab, but a lender owned by
                            // another fab only ever learns of the borrow through this
                            // ledger: its owner is charged the reduced remote total in
                            // sync_lent_areas, and the local restore lands in a ghost entry
                            // that OverrideSync then discards. Recording here rather than
                            // adding and subtracting per patch also keeps the ledger of a
                            // rolled-back face exactly zero, so it is neither charged nor
                            // marked intruded on its owner.
                            for (int n = 0; n < count; n++) {
                                auto const vec =
                                    FaceInfoBox::uint8_to_inds(borrowing_neigh_faces[ps + n]);
                                amrex::Gpu::Atomic::AddNoRet(
                                    ::GetNeighPtr(lent, i, j, k, vec(0), vec(1), idim),
                                    borrowing_area[ps + n]);
                            }
                        }
                        // The recorded size has to match the entries actually written, since
                        // the solver reads `borrowing_size` entries starting at
                        // `*borrowing_inds_pointer` (see EvolveBCartesianECT)
                        borrowing_size(i, j, k) = count;
                        if (count == 0) {
                            borrowing_inds_pointer(i, j, k) = nullptr;
                        } else {
                            flag_ext_face(i, j, k) = false;
                        }
                    }
                    else {
                        // The area available shrank between the counting and the borrowing
                        // pass: the face cannot be extended after all, and has to report
                        // that it borrowed nothing
                        borrowing_size(i, j, k) = 0;
                        borrowing_inds_pointer(i, j, k) = nullptr;
                    }
                }
            }, amrex::Scan::Type::exclusive);
        }
    }
#endif
#endif
}
