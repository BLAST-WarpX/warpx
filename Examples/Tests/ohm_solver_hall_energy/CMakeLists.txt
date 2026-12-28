# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_rz_ohm_solver_hall_energy_multimode_picmi  # name
    RZ  # dims
    1  # nprocs
    "inputs_test_rz_ohm_solver_hall_energy_picmi.py --nmodes 4"  # inputs
    analysis.py  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_ohm_solver_hall_energy_picmi  # name
    RZ  # dims
    1  # nprocs
    inputs_test_rz_ohm_solver_hall_energy_picmi.py  # inputs
    analysis.py  # analysis
    OFF  # checksum
    OFF  # dependency
)
