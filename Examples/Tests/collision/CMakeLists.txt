# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_1d_collision_z  # name
    1  # dims
    2  # nprocs
    inputs_test_1d_collision_z  # inputs
    "analysis_collision_1d.py diags/diag1000600"  # analysis
    "analysis_default_regression.py --path diags/diag1000600"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_1d_collision_z_modulus_shuffle  # name
    1  # dims
    2  # nprocs
    inputs_test_1d_collision_z_modulus_shuffle  # inputs
    "analysis_collision_1d.py diags/diag1000600"  # analysis
    "analysis_default_regression.py --path diags/diag1000600"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_1d_collision_z_correct_conservation  # name
    1  # dims
    2  # nprocs
    inputs_test_1d_collision_z_correct_conservation  # inputs
    "analysis_collision_1d_correct_conservation.py diags/diag1000000 diags/diag1000010"  # analysis
    "analysis_default_regression.py --path diags/diag1000010"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collision_xz  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collision_xz  # inputs
    "analysis_collision_2d.py diags/diag1000150"  # analysis
    "analysis_default_regression.py --path diags/diag1000150"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collision_xz_global_debye  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collision_xz_global_debye  # inputs
    "analysis_collision_2d.py diags/diag1000150"  # analysis
    "analysis_default_regression.py --path diags/diag1000150"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collision_xz_picmi  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collision_xz_picmi.py  # inputs
    "analysis_collision_2d.py diags/diag1000150"  # analysis
    "analysis_default_regression.py --path diags/diag1000150"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_pulsed_decay  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_collision_pulsed_decay  # inputs
    "analysis_collision_3d_pulsed_decay.py diags/"  # analysis
    "analysis_default_regression.py --path diags/diag1025000"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_iso  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_collision_iso  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_iso_mixed_bins  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_collision_iso_mixed_bins  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_iso_modulus_shuffle  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_collision_iso_modulus_shuffle  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_iso_subcycle  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_collision_iso_subcycle  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000010"  # analysis
    "analysis_default_regression.py --path diags/diag1000010"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_iso_supercell  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_collision_iso_supercell  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_collision_xyz  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_collision_xyz  # inputs
    "analysis_collision_3d.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_collision  # name
    RZ  # dims
    1  # nprocs
    inputs_test_rz_collision  # inputs
    "analysis_collision_rz.py diags/diag1000150"  # analysis
    "analysis_default_regression.py --path diags/diag1000150 --skip-particles"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_collision_iso_subcell  # name
    RZ  # dims
    2  # nprocs
    inputs_test_rz_collision_iso_subcell  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_collision_iso_supercell  # name
    RZ  # dims
    2  # nprocs
    inputs_test_rz_collision_iso_supercell  # inputs
    "analysis_collision_3d_isotropization.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_1d_collision_z_Bremsstrahlung  # name
    1  # dims
    1  # nprocs
    inputs_test_1d_collision_z_Bremsstrahlung  # inputs
    "analysis_collision_1d_Bremsstrahlung.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_1d_collision_z_Bremsstrahlung_picmi  # name
    1  # dims
    1  # nprocs
    inputs_test_1d_collision_z_Bremsstrahlung_picmi.py  # inputs
    "analysis_collision_1d_Bremsstrahlung.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_1d_collision_z_inverse_Bremsstrahlung  # name
    1  # dims
    1  # nprocs
    inputs_test_1d_collision_z_inverse_Bremsstrahlung  # inputs
    "analysis_collision_1d_Bremsstrahlung.py diags/diag1000100"  # analysis
    "analysis_default_regression.py --path diags/diag1000100"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_charge_exchange_dsmc  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_charge_exchange_dsmc  # inputs
    "analysis_test_2d_collisions_split_momentum_push.py --path diags/reducedfiles/"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collisions_split_momentum_push_electrostatic  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collisions_split_momentum_push_electrostatic  # inputs
    "analysis_test_2d_collisions_split_momentum_push.py --path diags/reducedfiles/"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collisions_split_momentum_push_electromagnetic  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collisions_split_momentum_push_electromagnetic  # inputs
    "analysis_test_2d_collisions_split_momentum_push.py --path diags/reducedfiles/"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_collisions_split_momentum_push_electromagnetic_vay  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_collisions_split_momentum_push_electromagnetic_vay  # inputs
    "analysis_test_2d_collisions_split_momentum_push.py --path diags/reducedfiles/"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)
