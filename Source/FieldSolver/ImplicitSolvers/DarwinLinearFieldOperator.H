/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (Realta Fusion)
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_DARWIN_LINEAR_FIELD_OPERATOR_H_
#define WARPX_DARWIN_LINEAR_FIELD_OPERATOR_H_

#include "WarpXSolverVec.H"

#include "NonlinearSolvers/LinearFunction.H"

#include <AMReX_MultiFab.H>

#include <memory>

class SemiImplicitDarwin;

/**
 * \brief Matrix-free linear operator of the semi-implicit Darwin solver.
 *
 *  This is the operator `A` of the linear system `A Z = b` that the Darwin
 *  solver hands to GMRES, i.e. the left-hand side of the magnetoinductive
 *  field equation
 *
 *      bilaplacian(Z) + curl(chi curl(Z)) = 2 * laplacian(B) + 2 * mu_0 curl(J)
 *
 *  where `chi` is the deposited mass matrix scaled by `2 mu_0 / dt`. The
 *  action of the operator on a vector is evaluated by apply(), which is
 *  called once per GMRES iteration. With an embedded boundary, the
 *  bilaplacian is written as curl(P_E curl(curl(P_E curl(Z)))), where P_E
 *  zeroes the edges masked by the E update flags (see apply()).
 *
 *  This class is deliberately specific to the Darwin solver rather than a
 *  generic matrix-free wrapper: it owns the scratch space the operator needs,
 *  and it holds a pointer back to the solver for the fields, geometry and
 *  mass matrices that the evaluation reads.
 *
 *  The only preconditioner supported is `pc_darwin_mlmg` (see DarwinMLMGPC.H);
 *  with `none`, precond() applies the identity.
 */
class DarwinLinearFieldOperator final : public LinearFunction<WarpXSolverVec,SemiImplicitDarwin>
{
public:

    DarwinLinearFieldOperator () = default;
    ~DarwinLinearFieldOperator () override = default;

    // Prohibit Move and Copy operations (this class owns MultiFab scratch space)
    DarwinLinearFieldOperator (const DarwinLinearFieldOperator&) = delete;
    DarwinLinearFieldOperator& operator= (const DarwinLinearFieldOperator&) = delete;
    DarwinLinearFieldOperator (DarwinLinearFieldOperator&&) = delete;
    DarwinLinearFieldOperator& operator= (DarwinLinearFieldOperator&&) = delete;

    /**
     * \brief Evaluate the action of the Darwin field operator, i.e. compute
     *  `a_Ax = bilaplacian(a_x) + curl(chi curl(a_x))`.
     *
     * \param[out] a_Ax result of applying the operator
     * \param[in] a_x vector the operator is applied to (a GMRES iterate of Z)
     */
    void apply ( WarpXSolverVec& a_Ax, const WarpXSolverVec& a_x ) override;

    /** \brief Apply the preconditioner, i.e. approximately solve `P a_U = a_X`.
     *  With no preconditioner selected this applies the identity. */
    inline
    void precond ( WarpXSolverVec& a_U, const WarpXSolverVec& a_X ) override
    {
        if (m_preCond) { m_preCond->Apply(a_U, a_X); }
        else           { a_U.Copy(a_X); }
    }

    /** \brief Refresh the preconditioner from the current state of the solver
     *  (the freshly deposited mass matrices). A no-op without a preconditioner. */
    inline
    void updatePreCondMat () override
    {
        if (m_preCond) { m_preCond->Update(); }
    }

    /** \brief Print the preconditioner's parameters, if there is one. */
    inline
    void printParameters () const
    {
        if (m_preCond) { m_preCond->printParameters(); }
    }

    inline
    void getPCMatrix ( amrex::Gpu::DeviceVector<int>& a_ridx_g,
                       amrex::Gpu::DeviceVector<int>& a_nnz,
                       amrex::Gpu::DeviceVector<int>& a_cidx_g,
                       amrex::Gpu::DeviceVector<RT>&  a_aij,
                       int& a_n, int& a_ncols_max ) override
    {
        amrex::ignore_unused(a_ridx_g, a_nnz, a_cidx_g, a_aij, a_n, a_ncols_max);
    }

    [[nodiscard]] WarpXSolverVec makeVecLHS () const override;
    [[nodiscard]] WarpXSolverVec makeVecRHS () const override;

    [[nodiscard]] inline
    bool isDefined () const { return m_is_defined; }

    /**
     * \brief Define the operator, including the scratch space used by apply().
     *
     * \param[in] a_U a defined solver vector with the layout of Z, used both
     *            to make new vectors and to size the scratch space
     * \param[in] a_ops pointer back to the Darwin solver
     * \param[in] a_pc_type preconditioner type; `none` or `pc_darwin_mlmg`
     */
    void define ( const WarpXSolverVec& a_U,
                  SemiImplicitDarwin* a_ops,
                  const PreconditionerType& a_pc_type ) override;

    [[nodiscard]] inline
    PreconditionerType pcType () const override { return m_pc_type; }

private:

    bool m_is_defined = false;

    /** \brief Prototype vector used by makeVecLHS()/makeVecRHS() */
    WarpXSolverVec m_R;

    /** \brief Pointer back to the Darwin solver */
    SemiImplicitDarwin* m_ops = nullptr;

    /** \brief Selected preconditioner type, and the preconditioner itself
     *  (null when no preconditioner is used). */
    PreconditionerType m_pc_type = PreconditionerType::none;
    std::unique_ptr<Preconditioner<WarpXSolverVec,SemiImplicitDarwin>> m_preCond;

    /**
     * \brief Scratch space used by apply(), allocated once in define() rather
     *  than on every GMRES iteration since every iterate of Z shares the same
     *  layout.
     *
     *  apply() evaluates the whole operator from a single guard-cell exchange
     *  on m_Zscratch_*, by computing each intermediate over enough of its own
     *  guard region to feed the next stage. Hence the staggered ghost widths,
     *  set in define():
     *   - m_Zscratch_* (B-staggered) is the widest, and is the only field that
     *     is communicated;
     *   - m_dA_* (E-staggered) holds curl(Z) out to the reach of the mass
     *     matrix gather;
     *   - m_chidA_* (E-staggered) holds chi curl(Z) one cell out, which is
     *     what the final curl reads;
     *   - m_lapZ_* (B-staggered) holds the result, valid region only.
     *
     *  With an embedded boundary, the bilaplacian is evaluated as a chain of
     *  curls instead (see apply()), which uses two more intermediates:
     *   - m_dB_* (B-staggered) holds curl(dA) two cells out;
     *   - m_curldB_* (E-staggered) holds curl(curl(dA)) one cell out, which is
     *     what the final curl reads.
     */
    amrex::MultiFab m_lapZ_x, m_lapZ_y, m_lapZ_z;
    amrex::MultiFab m_dB_x, m_dB_y, m_dB_z;
    amrex::MultiFab m_curldB_x, m_curldB_y, m_curldB_z;
    amrex::MultiFab m_Zscratch_x, m_Zscratch_y, m_Zscratch_z;
    amrex::MultiFab m_dA_x, m_dA_y, m_dA_z;
    amrex::MultiFab m_chidA_x, m_chidA_y, m_chidA_z;
};

#endif // WARPX_DARWIN_LINEAR_FIELD_OPERATOR_H_
