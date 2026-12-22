# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_3d_initial_distribution  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_initial_distribution  # inputs
    "analysis.py"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
    PREPARE test_3d_initial_distribution_prepare.py
)

add_warpx_test(
    test_rsphere_initial_distribution  # name
    RSPHERE  # dims
    1  # nprocs
    inputs_test_rsphere_initial_distribution  # inputs
    "analysis_rsphere.py"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
    PREPARE test_rsphere_initial_distribution_prepare.py
)

add_warpx_test(
    test_rsphere_initial_distribution_shell  # name
    RSPHERE  # dims
    1  # nprocs
    inputs_test_rsphere_initial_distribution_shell  # inputs
    "analysis_rsphere_shell.py"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)
