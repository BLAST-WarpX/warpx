# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_2d_number_density_diags  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_number_density_diags  # inputs
    "analysis.py diags/diag1000002"  # analysis
    "analysis_default_regression.py --path diags/diag1000002"  # checksum
    OFF  # dependency
)
