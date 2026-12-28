# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_rz_ohm_solver_hyper_resistivity_picmi  # name
    RZ  # dims
    1  # nprocs
    inputs_test_rz_ohm_solver_hyper_resistivity_picmi.py  # inputs
    analysis.py  # analysis
    OFF  # checksum
    OFF  # dependency
)
