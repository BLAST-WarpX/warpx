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

.. bibliography::
    :keyprefix: dw-
