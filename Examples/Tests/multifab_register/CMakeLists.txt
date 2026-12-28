# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_3d_multifab_register_picmi  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_multifab_register_picmi.py  # inputs
    OFF  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_multifab_register_picmi_restart  # name
    3  # dims
    2  # nprocs
    "inputs_test_3d_multifab_register_picmi.py amr.restart='../test_3d_multifab_register_picmi/diags/chk000010'"  # inputs
    OFF  # analysis
    OFF  # checksum
    test_3d_multifab_register_picmi  # dependency
)
