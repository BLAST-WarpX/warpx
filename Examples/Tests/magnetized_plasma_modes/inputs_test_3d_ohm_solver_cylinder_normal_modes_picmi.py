#!/usr/bin/env python3
#
# Normal mode (Alfven / ion-cyclotron wave) of a plasma column in a
# perfectly conducting cylinder, in 3D Cartesian geometry, with the
# kinetic-fluid hybrid (Ohm's law) solver.
#
# A uniform, cold plasma fills a cylinder of radius R_w, bounded by a
# perfect conductor (an embedded boundary, EB) and magnetized along its
# axis (z). The box is periodic in all directions, with the EB cylinder
# inside it. The fields and the ion flow start in the analytic (m, n)
# eigenmode (radial index m, axial index n), and a resistivity is chosen
# so that the mode decays by a known rate. The analysis script checks the
# frequency and amplitude of the mode against the analytic values.

import dill
import numpy as np
from mpi4py import MPI as mpi
from scipy.special import jn_zeros

from pywarpx import picmi

constants = picmi.constants

comm = mpi.COMM_WORLD

simulation = picmi.Simulation(warpx_serialize_initial_conditions=True, verbose=1)


class CylindricalNormalModes(object):
    # applied magnetic field
    B0 = 1.0  # Tesla
    B_perturb_strength = 0.01  # mode amplitude, as a fraction of B0

    # Plasma species parameters
    m_ion = 1836.0  # Ion mass (electron masses)
    n_plasma = 2.6e20  # m^-3

    # mode numbers (radial m, axial n) and run length
    m = 1
    n = 1
    periods = 2.0  # mode periods

    # Grid size in cells (the cell size is DZ, so this sets the box size)
    # The staircase EB sets E to zero on every edge that touches a cut cell,
    # which moves the wall inward by about half a cell and raises the mode
    # frequency (about +3% with 24 cells, +8% with 16). Same grid as the
    # Darwin version of the test.
    Nx = Ny = 24
    Nz = 24

    # Numerical parameters
    NPPC = 16  # Number of particles per cell
    DZ = 1.0  # Cell size (ion skin depths)
    DT = 0.2  # Time step (1/w_ci)

    # Number of substeps used to update B
    substeps = 5

    # Embedded-boundary cylinder: distance between the wall and the edge of
    # the box, in cells
    WALL_BUFFER_CELLS = 2.5

    def __init__(self):
        self.get_plasma_parameters()

        # simulation extent
        self.dz = self.DZ * self.l_i
        self.Lz = self.Nz * self.dz
        self.Lr = self.Nx * self.dz / 2.0

        # The wall (embedded boundary) radius is less than the half-width of
        # the box, which leaves a few cells of buffer around the cylinder.
        self.R_w = self.Lr - self.WALL_BUFFER_CELLS * self.dz

        # analytic dispersion (omega is on the fast wave branch)
        self.k_z, self.nu_m, self.omega, _ = self.get_analytic_dispersion(
            self.m, self.n
        )

        # run for the given number of mode periods (LT is in 1/w_ci)
        self.LT = self.periods * 2.0 * np.pi / self.omega * self.w_ci

        # resistivity such that the mode decays by a factor 5 over the run
        self.eta = (
            np.log(5.0)
            / (self.LT / self.w_ci)
            * 2.0
            * constants.mu0
            * self.vA**2
            / self.omega**2
        )

        self.dt = self.DT / self.w_ci
        self.total_steps = int(self.LT / self.DT)
        self.reduced_diag_period = max(3, int(1 / (10 * self.DT)))

        # amplitudes of the eigenmode fields
        kappa = self.k_z * self.l_i
        self.E_theta = (self.B0 * self.B_perturb_strength) * (self.omega / self.nu_m)
        self.E_r = (
            self.E_theta
            * self.omega**3
            / self.w_ci**3
            / (self.omega**2 / self.w_ci**2 * (1 + kappa**2) - kappa**2)
        )

        # dump all the current attributes to a dill pickle file, for the
        # analysis script
        if comm.rank == 0:
            with open("sim_parameters.dpkl", "wb") as f:
                dill.dump(self, f)

        if comm.rank == 0:
            print(
                f"Initializing simulation with input parameters:\n"
                f"\tB0 = {self.B0:.2f} T\n"
                f"\tn_plasma = {self.n_plasma:.1e} m^-3\n"
                f"\tnpart/cell = {self.NPPC}\n"
                f"\tMode: m = {self.m} and n = {self.n} "
                f"with omega = {self.omega:.2e} rad/s\n"
                f"\t{self.B_perturb_strength * 100}% perturbation strength\n"
            )
            print(
                f"Plasma parameters:\n"
                f"\tl_i = {self.l_i:.1e} m\n"
                f"\tt_ci = {self.t_ci:.1e} s\n"
                f"\tvA = {self.vA:.1e} m/s\n"
                f"\teta = {self.eta:.1e} ohm m\n"
            )
            print(
                f"Numerical parameters:\n"
                f"\tdz = {self.dz:.1e} m\n"
                f"\tdt = {self.dt:.1e} s\n"
                f"\tt_ci/dt = {self.t_ci / self.dt:.3f}\n"
                f"\ttotal steps = {self.total_steps:d}\n"
            )

        self.setup_run()

    def get_plasma_parameters(self):
        """Calculate various plasma parameters for the present system."""
        # Ion mass (kg)
        self.M = self.m_ion * constants.m_e

        # Cyclotron angular frequency (rad/s) and period (s)
        self.w_ci = constants.q_e * abs(self.B0) / self.M
        self.t_ci = 2.0 * np.pi / self.w_ci

        # Ion plasma frequency (rad/s)
        self.w_p = np.sqrt(constants.q_e**2 * self.n_plasma / (self.M * constants.ep0))

        # Alfven speed (m/s)
        self.vA = abs(self.B0) / np.sqrt(constants.mu0 * self.n_plasma * self.M)

        # ion skin depth (m)
        self.l_i = constants.c / self.w_p

    def get_analytic_dispersion(self, m, n):
        """Return the wave numbers and the analytic dispersion frequencies
        (fast and slow branch) for the given mode numbers."""
        nu_m = jn_zeros(1, m)[-1] / self.R_w
        k = 2.0 * np.pi * n / self.Lz

        kappa = k * self.l_i

        R2 = 0.5 * (nu_m**2 * (1.0 + kappa**2) + k**2 * (kappa**2 + 2.0))
        P4 = k**2 * (nu_m**2 + k**2)

        omega_fast = self.vA * np.sqrt(R2 + np.sqrt(R2**2 - P4))
        omega_slow = self.vA * np.sqrt(R2 - np.sqrt(R2**2 - P4))

        return k, nu_m, omega_fast, omega_slow

    def setup_run(self):
        """Setup simulation components."""

        #######################################################################
        # Set geometry and boundary conditions                                #
        #######################################################################

        self.grid = picmi.Cartesian3DGrid(
            number_of_cells=[self.Nx, self.Ny, self.Nz],
            lower_bound=[-self.Lr, -self.Lr, -self.Lz / 2.0],
            upper_bound=[self.Lr, self.Lr, self.Lz / 2.0],
            lower_boundary_conditions=["periodic", "periodic", "periodic"],
            upper_boundary_conditions=["periodic", "periodic", "periodic"],
            warpx_blocking_factor=4,
            warpx_max_grid_size_x=self.Nx // 2,
            warpx_max_grid_size_y=self.Nx,
            warpx_max_grid_size=self.Nz // 2,
        )
        simulation.time_step_size = self.dt
        simulation.max_steps = self.total_steps
        simulation.current_deposition_algo = "direct"
        simulation.particle_shape = 1

        # perfectly conducting cylindrical wall; the plasma is inside
        # (implicit function < 0)
        simulation.embedded_boundary = picmi.EmbeddedBoundary(
            implicit_function="(x**2+y**2-R_w**2)", R_w=self.R_w
        )

        #######################################################################
        # Particle types setup                                                #
        #######################################################################

        # Particles fill the interior of the cylinder: the density expression
        # is zero outside of the wall radius.
        density = f"if(x**2+y**2<{self.R_w}**2, {self.n_plasma}, 0.0)"

        # cold plasma with a velocity profile that matches the eigenmode, such
        # that the starting current matches the eigenmode
        prefac = (
            constants.ep0 * self.w_p**2 * self.omega / (self.w_ci**2 - self.omega**2)
        ) / (constants.q_e * self.n_plasma)

        amp_r = prefac * (abs(self.E_r) - self.w_ci / self.omega * abs(self.E_theta))
        amp_t = prefac * (abs(self.E_theta) - self.w_ci / self.omega * abs(self.E_r))

        # r_s is regularized so the expressions are finite on the axis
        r_s = "sqrt(x**2+y**2+1e-30)"
        J1 = f"jn(1,{self.nu_m}*{r_s})"
        kz = self.k_z

        v_r = f"({amp_r}*sin({kz}*z)*{J1})"
        v_t = f"({amp_t}*cos({kz}*z)*{J1})"

        self.ions = picmi.Species(
            name="ions",
            charge="q_e",
            mass=self.M,
            initial_distribution=picmi.AnalyticDistribution(
                density_expression=density,
                momentum_expressions=[
                    f"({v_r}*x-{v_t}*y)/{r_s}",
                    f"({v_r}*y+{v_t}*x)/{r_s}",
                    "0.0",
                ],
                warpx_density_min=0.5 * self.n_plasma,
            ),
        )
        simulation.add_species(
            self.ions,
            layout=picmi.PseudoRandomLayout(
                grid=self.grid, n_macroparticles_per_cell=self.NPPC
            ),
        )

        #######################################################################
        # Field solver and initial fields                                     #
        #######################################################################

        # the reference electron temperature is set to zero to void the
        # electron pressure gradient term
        self.solver = picmi.HybridPICSolver(
            grid=self.grid,
            Te=0.0,
            n0=self.n_plasma,
            n_floor=0.05 * self.n_plasma,
            plasma_resistivity=self.eta,
            substeps=self.substeps,
        )
        simulation.solver = self.solver

        # fields of the eigenmode, on top of the uniform B0 along z
        Er = f"({abs(self.E_r)}*cos({kz}*z)*{J1})"
        Et = f"({-abs(self.E_theta)}*sin({kz}*z)*{J1})"
        Br = f"({abs(self.E_theta) * kz / self.omega}*sin({kz}*z)*{J1})"
        Bt = f"({abs(self.E_r) * kz / self.omega}*cos({kz}*z)*{J1})"

        init_fields = picmi.AnalyticInitialField(
            Ex_expression=f"({Er}*x-{Et}*y)/{r_s}",
            Ey_expression=f"({Er}*y+{Et}*x)/{r_s}",
            Ez_expression=0.0,
            Bx_expression=f"({Br}*x-{Bt}*y)/{r_s}",
            By_expression=f"({Br}*y+{Bt}*x)/{r_s}",
            Bz_expression=(
                f"{self.B0}"
                f"+{self.nu_m / self.omega * abs(self.E_theta)}"
                f"*cos({kz}*z)*jn(0,{self.nu_m}*{r_s})"
            ),
        )
        simulation.add_applied_field(init_fields)

        #######################################################################
        # Add diagnostics                                                     #
        #######################################################################

        # fields along a line parallel to z at the radius where J1, and so
        # the mode, is largest
        field_diag_z_line_peak = picmi.ReducedDiagnostic(
            diag_type="FieldProbe",
            probe_geometry="Line",
            x_probe=1.8413 / self.nu_m,
            y_probe=0,
            z_probe=-self.Lz / 2.0 + self.dz,
            x1_probe=1.8412 / self.nu_m,
            y1_probe=0,
            z1_probe=self.Lz / 2.0 - self.dz,
            resolution=self.Nz - 1,
            name="z_line_field_peak",
            period=self.reduced_diag_period,
            interp_order=simulation.particle_shape,
            path="diags/",
        )
        simulation.add_diagnostic(field_diag_z_line_peak)

        # field and particle output at the last step, for the checksum
        checksum_field_diag = picmi.FieldDiagnostic(
            name="diag1",
            grid=self.grid,
            period=self.total_steps,
            data_list=["B", "E"],
        )
        simulation.add_diagnostic(checksum_field_diag)

        checksum_part_diag = picmi.ParticleDiagnostic(
            name="diag1",
            period=self.total_steps,
            species=[self.ions],
            data_list=["ux", "uy", "uz", "weighting"],
        )
        simulation.add_diagnostic(checksum_part_diag)

        simulation.initialize_inputs()
        simulation.initialize_warpx()


run = CylindricalNormalModes()
simulation.step()
