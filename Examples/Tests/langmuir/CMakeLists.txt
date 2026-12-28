# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_1d_langmuir_multi  # name
    1  # dims
    2  # nprocs
    inputs_test_1d_langmuir_multi  # inputs
    "analysis_1d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr_dive_cleaning  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_dive_cleaning  # inputs
    OFF  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr_dive_cleaning_shared_mem  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_dive_cleaning_shared_mem  # inputs
    "analysis_compare_shared_mem.py diags/diag1000040 ../test_2d_langmuir_multi_mr_dive_cleaning/diags/diag1000040"  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    test_2d_langmuir_multi_mr_dive_cleaning  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr_direct  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_direct  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

# The shared-memory current deposition is only available on GPU
if(WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP)
    add_warpx_test(
        test_2d_langmuir_multi_mr_direct_shared_mem  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_mr_direct_shared_mem  # inputs
        "analysis_compare_shared_mem.py diags/diag1000080 ../test_2d_langmuir_multi_mr_direct/diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        test_2d_langmuir_multi_mr_direct  # dependency
    )
endif()

add_warpx_test(
    test_2d_langmuir_multi_mr_maxlevel2  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_maxlevel2  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr_anisotropic  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_anisotropic  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_mr_momentum_conserving  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_mr_momentum_conserving  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_mr_psatd  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_mr_psatd  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

add_warpx_test(
    test_2d_langmuir_multi_nodal  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_nodal  # inputs
    "analysis_2d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_langmuir_multi_picmi  # name
    2  # dims
    2  # nprocs
    inputs_test_2d_langmuir_multi_picmi.py  # inputs
    OFF  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_psatd  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_current_correction  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_current_correction  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_current_correction_nodal  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_current_correction_nodal  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_momentum_conserving  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_psatd_momentum_conserving  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_JRhom_LL2  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_psatd_JRhom_LL2  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_JRhom_LL2_nodal  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_psatd_JRhom_LL2_nodal  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_nodal  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_psatd_nodal  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_vay_deposition  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_vay_deposition  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

# Shared memory deposition is only available on CUDA and HIP
if(WarpX_FFT AND (WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP))
    add_warpx_test(
        test_2d_langmuir_multi_psatd_vay_deposition_shared_mem  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_vay_deposition_shared_mem  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_vay_deposition_nodal  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_vay_deposition_nodal  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_2d_langmuir_multi_psatd_vay_deposition_particle_shape_4  # name
        2  # dims
        1  # nprocs
        inputs_test_2d_langmuir_multi_psatd_vay_deposition_particle_shape_4  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

# Shared memory deposition is only available on CUDA and HIP
if(WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP)
    add_warpx_test(
        test_2d_langmuir_multi_shared_mem_direct  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_shared_mem_direct  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_2d_langmuir_multi_shared_mem_esirkepov  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_shared_mem_esirkepov  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_2d_langmuir_multi_shared_mem_villasenor  # name
        2  # dims
        2  # nprocs
        inputs_test_2d_langmuir_multi_shared_mem_villasenor  # inputs
        "analysis_2d.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

add_warpx_test(
    test_3d_langmuir_multi  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_langmuir_multi  # inputs
    "analysis_3d.py diags/diag1000040"  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_langmuir_multi_jspecies  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_langmuir_multi_jspecies  # inputs
    "analysis_jspecies.py diags/diag1000010 diags/diag1000011"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_langmuir_multi_nodal  # name
    3  # dims
    2  # nprocs
    inputs_test_3d_langmuir_multi_nodal  # inputs
    "analysis_3d.py diags/diag1000040"  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_3d_langmuir_multi_picmi  # name
    3  # dims
    1  # nprocs
    inputs_test_3d_langmuir_multi_picmi.py  # inputs
    OFF  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_current_correction  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_langmuir_multi_psatd_current_correction  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_current_correction_nodal  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_langmuir_multi_psatd_current_correction_nodal  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_div_cleaning  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_div_cleaning  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_momentum_conserving  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_momentum_conserving  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_JRhom_LL2  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_JRhom_LL2  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_JRhom_LL2_picmi  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_JRhom_LL2_picmi.py  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_JRhom_LL2_nodal  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_JRhom_LL2_nodal  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_nodal  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_psatd_nodal  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_vay_deposition  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_langmuir_multi_psatd_vay_deposition  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

# Shared memory deposition is only available on CUDA and HIP
if(WarpX_FFT AND (WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP))
    add_warpx_test(
        test_3d_langmuir_multi_psatd_vay_deposition_shared_mem  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_langmuir_multi_psatd_vay_deposition_shared_mem  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_3d_langmuir_multi_psatd_vay_deposition_nodal  # name
        3  # dims
        1  # nprocs
        inputs_test_3d_langmuir_multi_psatd_vay_deposition_nodal  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
    label_warpx_test(test_3d_langmuir_multi_psatd_vay_deposition_nodal slow)
endif()

# Shared memory deposition is only available on CUDA and HIP
if(WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP)
    add_warpx_test(
        test_3d_langmuir_multi_shared_mem_direct  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_shared_mem_direct  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_3d_langmuir_multi_shared_mem_esirkepov  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_shared_mem_esirkepov  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_3d_langmuir_multi_shared_mem_villasenor  # name
        3  # dims
        2  # nprocs
        inputs_test_3d_langmuir_multi_shared_mem_villasenor  # inputs
        "analysis_3d.py diags/diag1000040"  # analysis
        "analysis_default_regression.py --path diags/diag1000040"  # checksum
        OFF  # dependency
    )
endif()

add_warpx_test(
    test_rz_langmuir_multi  # name
    RZ  # dims
    2  # nprocs
    inputs_test_rz_langmuir_multi  # inputs
    "analysis_rz.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

# The shared-memory current deposition is only available on GPU
if(WarpX_COMPUTE STREQUAL CUDA OR WarpX_COMPUTE STREQUAL HIP)
    add_warpx_test(
        test_rz_langmuir_multi_direct  # name
        RZ  # dims
        2  # nprocs
        inputs_test_rz_langmuir_multi_direct  # inputs
        "analysis_rz.py diags/diag1000080"  # analysis
        OFF  # checksum
        OFF  # dependency
    )

    add_warpx_test(
        test_rz_langmuir_multi_direct_shared_mem  # name
        RZ  # dims
        2  # nprocs
        inputs_test_rz_langmuir_multi_direct_shared_mem  # inputs
        "analysis_compare_shared_mem.py diags/diag1000080 ../test_rz_langmuir_multi_direct/diags/diag1000080"  # analysis
        OFF  # checksum
        test_rz_langmuir_multi_direct  # dependency
    )
endif()

add_warpx_test(
    test_rz_langmuir_multi_jspecies  # name
    RZ  # dims
    2  # nprocs
    inputs_test_rz_langmuir_multi_jspecies  # inputs
    "analysis_jspecies.py diags/diag1000010 diags/diag1000011"  # analysis
    OFF  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rz_langmuir_multi_picmi  # name
    RZ  # dims
    2  # nprocs
    inputs_test_rz_langmuir_multi_picmi.py  # inputs
    OFF  # analysis
    "analysis_default_regression.py --path diags/diag1000040"  # checksum
    OFF  # dependency
)

if(WarpX_FFT)
    add_warpx_test(
        test_rz_langmuir_multi_psatd  # name
        RZ  # dims
        2  # nprocs
        inputs_test_rz_langmuir_multi_psatd  # inputs
        "analysis_rz.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_rz_langmuir_multi_psatd_current_correction  # name
        RZ  # dims
        1  # nprocs
        inputs_test_rz_langmuir_multi_psatd_current_correction  # inputs
        "analysis_rz.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

if(WarpX_FFT)
    add_warpx_test(
        test_rz_langmuir_multi_psatd_JRhom_LL4  # name
        RZ  # dims
        2  # nprocs
        inputs_test_rz_langmuir_multi_psatd_JRhom_LL4  # inputs
        "analysis_rz.py diags/diag1000080"  # analysis
        "analysis_default_regression.py --path diags/diag1000080"  # checksum
        OFF  # dependency
    )
endif()

add_warpx_test(
    test_rcylinder_langmuir_multi  # name
    RCYLINDER  # dims
    2  # nprocs
    inputs_test_rcylinder_langmuir_multi  # inputs
    "analysis_r1d.py diags/diag1000080" # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_rsphere_langmuir_multi  # name
    RSPHERE  # dims
    2  # nprocs
    inputs_test_rsphere_langmuir_multi  # inputs
    "analysis_r1d.py diags/diag1000080"  # analysis
    "analysis_default_regression.py --path diags/diag1000080"  # checksum
    OFF  # dependency
)
