# Add tests (alphabetical order) ##############################################
#

if(WarpX_EB)
    add_warpx_test(
        test_2d_conducting_cylinder_dielectric_shell_eb  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_conducting_cylinder_dielectric_shell_eb  # inputs
        "analysis.py diags/diag1000001"  # analysis
        "analysis_default_regression.py --path diags/diag1000001 --skip-particles"  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_3d_conducting_sphere_dielectric_shell_stl_picmi  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_conducting_sphere_dielectric_shell_stl_picmi.py  # inputs
        "analysis.py diags/diag1000001"  # analysis
        OFF  # checksum
        OFF  # dependency
    )
endif()
