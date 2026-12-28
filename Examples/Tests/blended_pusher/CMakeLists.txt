# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_3d_blended_pusher_drift  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_drift  # inputs
    "analysis_drift.py"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_blended_pusher_mirror  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_blended_pusher_mirror  # inputs
    "analysis_mirror.py"  # analysis
    OFF  # checksum
    OFF  # dependency
)
