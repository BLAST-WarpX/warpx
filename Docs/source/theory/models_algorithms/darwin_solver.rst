.. _theory-darwin-solver:

Darwin Solver
=============

Many problems in plasma physics involve self-consistent magnetic fields and inductive electric fields,
but no electromagnetic radiation. Examples include Alfvén and whistler waves, magnetic reconnection,
and the self-fields of slowly moving particle beams. WarpX offers several models for such problems:

* **Electromagnetic PIC** (:ref:`theory-em-pic`) captures all of this physics, but it must also resolve
  light waves (e.g., :math:`c\Delta t \lessapprox \Delta x`), which is computationally restrictive.
* **Electrostatic PIC** (:ref:`theory-electrostatic-pic`) captures charge separation and fixed-potential
  electrodes, but not induction.
* **Hybrid PIC** (:ref:`theory-kinetic-fluid-hybrid-model`) removes light waves by neglecting displacement
  current. Electrons are treated as a massless fluid. This makes it the cheapest option for ion-scale physics,
  but it cannot describe charge separation (e.g., Langmuir waves or sheaths). Because it works with
  :math:`\boldsymbol{E}` rather than :math:`\phi`, it also cannot naturally represent biased electrodes.

The *Darwin model* :cite:p:`dw-Nielson1976` retains the magnetoinductive physics of electromagnetic PIC without
light waves, while keeping the full electrostatic field and fully kinetic electrons of electrostatic PIC.
It is therefore suited to non-relativistic plasmas where radiation is unimportant, but charge separation,
electron kinetics or biased electrodes matter. Whether electron time scales must be resolved depends on the
electrostatic solver used: with an explicit solver, the time step must resolve the electron plasma frequency
(:math:`\omega_{pe}\Delta t < 2`), while the semi-implicit
:ref:`effective potential <theory-electrostatic-pic-effective-potential>` solver removes this restriction.


The Darwin model removes light waves by
decomposing the electric field into an irrotational (curl-free) and a solenoidal (divergence-free) component,

.. math::

    \boldsymbol{E} = \boldsymbol{E}_{irr} + \boldsymbol{E}_{sol} \qquad \boldsymbol{E}_{irr} = -\boldsymbol{\nabla}\phi
    \qquad \boldsymbol{E}_{sol} = -\frac{\partial\boldsymbol{A}}{\partial t} \qquad \boldsymbol{B} = \boldsymbol{\nabla}\times\boldsymbol{A},

where the vector potential :math:`\boldsymbol{A}` is taken in the Coulomb gauge (:math:`\boldsymbol{\nabla}\cdot\boldsymbol{A} = 0`),
and by dropping the displacement current associated with the solenoidal component from the Maxwell-Ampere equation:

.. math::

    \boldsymbol{\nabla}\times\boldsymbol{B} = \mu_0\boldsymbol{j} + \frac{1}{c^2}\frac{\partial\boldsymbol{E}_{irr}}{\partial t}.

The other Maxwell equations are unchanged. In terms of the potentials, the fields are then obtained from:

.. math::

    \boldsymbol{\nabla}^2 \phi = - \rho/\epsilon_0 \qquad
    -\boldsymbol{\nabla}^2 \left(\boldsymbol{\nabla}\times\boldsymbol{A}\right) = \mu_0\boldsymbol{\nabla}\times\boldsymbol{j}

(where the second equation is the curl of the modified Maxwell-Ampere equation, which eliminates the :math:`\boldsymbol{E}_{irr}` term).
Because there is no longer a time derivative of :math:`\boldsymbol{E}_{sol}` in the field equations, light waves are
removed from the system and the time step is not constrained by the speed of light.
The Darwin model is accurate to first order in :math:`v^2/c^2`, and is therefore valid when the particles and the relevant
phase velocities are non-relativistic, and when radiation plays no significant role.

For details of the possible input parameters, see :pp:param:`algo.evolve_scheme` = ``semi_implicit_darwin``.

Algorithm details
-----------------

.. note::

    A verification test of the Darwin solver (the dispersion of Alfvén modes in a magnetized plasma) can be found in
    the :ref:`examples section <examples-magnetized-plasma-modes>`.

The Darwin solver in WarpX is *semi-implicit*: at each time step, the electrostatic field is computed explicitly or
semi-implicitly (depending on the electrostatic solver used, see :ref:`theory-electrostatic-pic`), while the inductive field is obtained
from a single *linear* implicit solve that includes the response of the plasma. Particle positions :math:`\boldsymbol{x}` and
the potential :math:`\phi` are defined at integer time steps, while particle momenta :math:`\boldsymbol{u}`,
the vector potential :math:`\boldsymbol{A}` and the magnetic field :math:`\boldsymbol{B}` are defined at half-integer time steps.

Magnetoinductive equation
^^^^^^^^^^^^^^^^^^^^^^^^^

To guarantee the Coulomb gauge by construction, the change of the vector potential over one time step is
written in terms of an auxiliary field :math:`\boldsymbol{Z}^n`:

.. math::

    \boldsymbol{A}^{n+1/2} - \boldsymbol{A}^{n-1/2} = \boldsymbol{\nabla}\times\boldsymbol{Z}^n
    \qquad \boldsymbol{E}_{sol}^n = -\frac{\boldsymbol{\nabla}\times\boldsymbol{Z}^n}{\Delta t}.

Evaluating the equation for :math:`\boldsymbol{A}` at time :math:`t_n` with :math:`\boldsymbol{A}^n = \boldsymbol{A}^{n-1/2} + \boldsymbol{\nabla}\times\boldsymbol{Z}^n/2`
then gives a fourth-order equation for :math:`\boldsymbol{Z}^n`:

.. math::

    \boldsymbol{\nabla}^4\boldsymbol{Z}^n = 2\mu_0\boldsymbol{\nabla}\times\boldsymbol{j}^n + 2\boldsymbol{\nabla}^2\boldsymbol{B}^{n-1/2}.

This equation is implicit, since the current :math:`\boldsymbol{j}^n` is deposited with the time-centered momenta
:math:`(\boldsymbol{u}^{n+1/2} + \boldsymbol{u}^{n-1/2})/2`, which themselves depend on :math:`\boldsymbol{E}_{sol}^n`
and therefore on :math:`\boldsymbol{Z}^n`.

Plasma response and mass matrices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The momentum update (with :math:`\boldsymbol{B}^{n-1/2}` held fixed) is linear in the electric field. The current :math:`\boldsymbol{j}^n`
can therefore be split exactly into a known part :math:`\hat{\boldsymbol{j}}^n`, deposited from momenta that were pushed with
:math:`\boldsymbol{E}_{irr}^n` only, and a part that is linear in the unknown :math:`\boldsymbol{E}_{sol}^n`.
The latter is expressed with the *mass matrices*, i.e., the linearized response of the deposited current to the electric field,
which are deposited from the particles together with :math:`\hat{\boldsymbol{j}}^n` (the same mass matrices are used by the
:ref:`implicit electromagnetic PIC <theory-implicit-em-pic>` solvers).
Substituting this into the equation above yields the linear magnetoinductive equation:

.. math::

    \boldsymbol{\nabla}^4\boldsymbol{Z}^n + \boldsymbol{\nabla}\times\left(\chi\,\boldsymbol{\nabla}\times\boldsymbol{Z}^n\right)
    = 2\mu_0\boldsymbol{\nabla}\times\hat{\boldsymbol{j}}^n + 2\boldsymbol{\nabla}^2\boldsymbol{B}^{n-1/2},

where :math:`\chi` denotes the mass matrices scaled by :math:`2\mu_0/\Delta t`.
This equation is solved with a matrix-free GMRES solver, optionally preconditioned by a multigrid (MLMG) solve of the approximate
operator :math:`\boldsymbol{\nabla}^2\left(\boldsymbol{\nabla}^2 + \chi\right)`, in which :math:`\chi` is replaced by a local, diagonal
approximation of the mass matrices.
Since the equation is linear in :math:`\boldsymbol{Z}^n`, a single linear solve per time step is sufficient, and no nonlinear
(Picard or Newton) iteration is required.

Time step
^^^^^^^^^

In summary, each time step performs the following operations:

   - The particle momenta are pushed from :math:`\boldsymbol{u}^{n-1/2}` with the electrostatic field :math:`\boldsymbol{E}_{irr}^n` only (predictor push).
   - The current :math:`\hat{\boldsymbol{j}}^n` and the mass matrices are deposited, using the time-centered momenta.
   - The magnetoinductive equation is solved for :math:`\boldsymbol{Z}^n`, and the inductive field :math:`\boldsymbol{E}_{sol}^n = -\boldsymbol{\nabla}\times\boldsymbol{Z}^n/\Delta t` is computed.
   - The momenta are corrected with the acceleration due to :math:`\boldsymbol{E}_{sol}^n` to obtain :math:`\boldsymbol{u}^{n+1/2}`, and the positions are pushed to :math:`\boldsymbol{x}^{n+1}`.
   - The magnetic field is advanced to :math:`\boldsymbol{B}^{n+1/2}` with :math:`\partial\boldsymbol{B}/\partial t = -\boldsymbol{\nabla}\times\boldsymbol{E}_{sol}`,
     which is equivalent to updating :math:`\boldsymbol{A}` and taking its curl, without storing :math:`\boldsymbol{A}`.
   - The electrostatic potential :math:`\phi^{n+1}` is computed from the charge density at the new positions.

Note that :math:`\boldsymbol{\nabla}^4\boldsymbol{Z}` equals :math:`-\boldsymbol{\nabla}^2\left(\boldsymbol{\nabla}\times\boldsymbol{\nabla}\times\boldsymbol{Z}\right)`
only if :math:`\boldsymbol{\nabla}\cdot\boldsymbol{Z} = 0`, which is not explicitly enforced. The update of :math:`\boldsymbol{A}` itself
remains divergence-free by construction.

.. _theory-darwin-pec:

Conducting (PEC) boundaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Only :math:`\boldsymbol{\nabla}\times\boldsymbol{Z}^n` enters the update of the fields, so the boundary conditions on
:math:`\boldsymbol{Z}^n` are not dictated by the physics: they are *chosen* such that the inductive field
:math:`\boldsymbol{E}_{sol}^n` satisfies the physical condition at a perfect electric conductor (PEC), namely that its
tangential component vanishes. For a wall normal to :math:`z`, we impose, at the wall,

.. math::

    Z_z = 0, \qquad \partial_z Z_x = 0, \qquad \partial_z Z_y = 0,

i.e., a Dirichlet condition on the normal component and a Neumann condition on the tangential components.
Since :math:`\boldsymbol{Z}` is stored with the staggering of :math:`\boldsymbol{B}`, this corresponds to the usual PEC image
symmetry of :math:`\boldsymbol{B}` (normal component odd and zero on the wall, tangential components even).

This choice gives the correct boundary condition for :math:`\boldsymbol{E}_{sol}`. Writing
:math:`\delta\boldsymbol{A}^n = \boldsymbol{A}^{n+1/2} - \boldsymbol{A}^{n-1/2} = \boldsymbol{\nabla}\times\boldsymbol{Z}^n`, at the wall

.. math::

    \delta A_x = \partial_y Z_z - \partial_z Z_y = 0, \qquad
    \delta A_y = \partial_z Z_x - \partial_x Z_z = 0,

because :math:`Z_z` vanishes everywhere on the wall (so its tangential derivatives vanish as well), and because of the
Neumann condition on :math:`Z_x` and :math:`Z_y`. Since :math:`\boldsymbol{E}_{sol}^n = -\delta\boldsymbol{A}^n/\Delta t`,
the tangential components :math:`E_{sol,x}` and :math:`E_{sol,y}` vanish on the wall.
The same holds for the discrete operators on the Yee grid: the tangential components of :math:`\boldsymbol{E}` are located on the wall plane
and the discrete curl of :math:`\boldsymbol{Z}` evaluated there vanishes exactly.

The condition on the magnetic field follows from the one on :math:`\boldsymbol{E}_{sol}`. Since
:math:`\boldsymbol{B}^{n+1/2} - \boldsymbol{B}^{n-1/2} = \boldsymbol{\nabla}\times\delta\boldsymbol{A}^n`, we have at the wall

.. math::

    \delta B_z = \partial_x \delta A_y - \partial_y \delta A_x = 0,

so the normal component of :math:`\boldsymbol{B}` on the wall does not change in time (it is zero if it is initially zero),
as expected for a PEC. The tangential components of :math:`\boldsymbol{B}` are not constrained, and evolve freely.

The same symmetries are applied to the other quantities of the solve: :math:`\delta\boldsymbol{A}` and :math:`\boldsymbol{E}_{sol}`
use the image symmetry of :math:`\boldsymbol{E}`, and the guard-cell contributions of the current and mass matrices deposited
by the particles are folded back into the domain consistently with the field gather.

.. _theory-darwin-eb:

Embedded boundaries
^^^^^^^^^^^^^^^^^^^

Conducting embedded boundaries (EB) are represented as a staircase on the Yee grid, as in the
:ref:`hybrid PIC <theory-kinetic-fluid-hybrid-model>` solver: an edge (where :math:`\boldsymbol{E}` lives) or a face
(where :math:`\boldsymbol{B}` lives) is *updated* only if all the cells that share it lie entirely outside the EB.
All other edges and faces are *masked*. Below, :math:`P_E` and :math:`P_B` denote the diagonal projections that set the
masked edges and faces to zero. On the staircase, every face that is masked has all its four edges masked as well.

The PEC conditions of the previous section cannot be imposed component by component on a wall that is not aligned with
the grid. Instead, the magnetoinductive equation is written directly in terms of the inductive field. Let :math:`C` be the
discrete curl from edges to faces (the one used to advance :math:`\boldsymbol{B}`), and :math:`C^T` the discrete curl from
faces to edges (on the Yee grid, the two are exact transposes of each other). The change of the vector potential is
restricted to the updated edges,

.. math::

    \delta\boldsymbol{A}^n = G\,\boldsymbol{Z}^n, \qquad G = P_E\,C^T,

so that :math:`\boldsymbol{E}_{sol}^n` vanishes inside the conductor and on the wall by construction. The Maxwell-Ampere
equation at time :math:`t_n`, written with :math:`\boldsymbol{B}^n = \boldsymbol{B}^{n-1/2} + C\,\delta\boldsymbol{A}^n/2`
and the plasma response, reads

.. math::

    \boldsymbol{r} \equiv C^T C\,\delta\boldsymbol{A}^n + \chi\,\delta\boldsymbol{A}^n - 2\mu_0\hat{\boldsymbol{j}}^n + 2\,C^T\boldsymbol{B}^{n-1/2} = 0

on the updated edges, up to an irrotational part. It is imposed in the Galerkin sense, by requiring the residual
:math:`\boldsymbol{r}` to be orthogonal to every admissible inductive field :math:`G\boldsymbol{Z}`, i.e., :math:`G^T\boldsymbol{r} = 0`:

.. math::

    C P_E \left( C^T C + \chi \right) P_E C^T \boldsymbol{Z}^n
    = C P_E \left( 2\mu_0\hat{\boldsymbol{j}}^n - 2\,C^T\boldsymbol{B}^{n-1/2} \right).

Without an EB (:math:`P_E = 1`), this is the same as the magnetoinductive equation above, since
:math:`C C^T C C^T\boldsymbol{Z} = \boldsymbol{\nabla}^4\boldsymbol{Z}` for a divergence-free :math:`\boldsymbol{Z}` and
:math:`C C^T\boldsymbol{B} = -\boldsymbol{\nabla}^2\boldsymbol{B}`. With an EB, the operator is applied as the product of the four
masked curls (no bilaplacian is formed), and the solution :math:`\boldsymbol{Z}^n` is kept only on the updated faces. The
operator is symmetric and positive semi-definite, and the source lies in its range. Its null space (e.g., values of
:math:`\boldsymbol{Z}` on faces whose edges are all masked) gives :math:`G\boldsymbol{Z} = 0`, and therefore does not affect
:math:`\boldsymbol{E}_{sol}^n`.

With this form, the energy exchanged between the magnetic field and the particles balances exactly. Taking the dot product of :math:`\boldsymbol{r}` with :math:`\delta\boldsymbol{A}^n` (which the
Galerkin condition sets to zero), and using :math:`\boldsymbol{B}^{n+1/2} - \boldsymbol{B}^{n-1/2} = C\,\delta\boldsymbol{A}^n`, gives

.. math::

    \frac{1}{2\mu_0}\left( \left|\boldsymbol{B}^{n+1/2}\right|^2 - \left|\boldsymbol{B}^{n-1/2}\right|^2 \right)
    = -\Delta t\; \boldsymbol{E}_{sol}^n\cdot\boldsymbol{j}^n,

where the sums run over the grid and :math:`\boldsymbol{j}^n = \hat{\boldsymbol{j}}^n - \chi\,\delta\boldsymbol{A}^n/(2\mu_0)` is the
current that the particles carry after the corrector push. The change of magnetic energy therefore equals the work done by
:math:`\boldsymbol{E}_{sol}` on the particles, as in the case without an EB. Since :math:`\delta\boldsymbol{A}^n` is zero on the masked
edges, the current and the mass matrices deposited there do not enter this balance.

The magnetic field on masked faces does not change in time: all their edges are masked, so
:math:`C\,\delta\boldsymbol{A}^n = 0` there. In particular, the normal component of :math:`\boldsymbol{B}` on the staircase wall is
constant, as expected for a perfect conductor. The magnetic field inside the conductor does not enter the linear system, but
particles in the cut cells next to the wall gather it, so the initial :math:`\boldsymbol{B}` is set inside the EB as well.

The multigrid preconditioner is not used with an EB, and EBs cannot be combined with PEC domain boundaries.

.. bibliography::
    :keyprefix: dw-
