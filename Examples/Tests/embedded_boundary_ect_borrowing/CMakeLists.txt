# Donor-budget validity is checked directly by ComputeFaceExtensions in release builds.
# The wedge reaches both one-way and multi-donor eight-way conflict rejection.
if(WarpX_EB)
    add_warpx_test(
        test_2d_embedded_boundary_ect_borrowing_init  # name
        2  # dims
        1  # nprocs
        "inputs_base_2d_ect_borrowing max_step=0"  # inputs
        "analysis.py --steps 0"  # analysis
        OFF  # checksum
        OFF  # dependency
    )
    foreach(nprocs IN ITEMS 1 2)
        add_warpx_test(
            test_2d_embedded_boundary_ect_borrowing_${nprocs}  # name
            2  # dims
            ${nprocs}  # nprocs
            inputs_base_2d_ect_borrowing  # inputs
            "analysis.py --steps 4000"  # analysis
            OFF  # checksum
            OFF  # dependency
        )
        # Separate the competing borrowers into different fabs so that local
        # reservation order cannot hide the eight-way conflict on a GPU. With
        # two ranks, round-robin mapping also separates borrowers from their donor.
        add_warpx_test(
            test_2d_embedded_boundary_ect_borrowing_eight_way_${nprocs}  # name
            2  # dims
            ${nprocs}  # nprocs
            "inputs_base_2d_ect_borrowing max_step=0 amr.max_grid_size=1 amr.blocking_factor=1 DistributionMapping.strategy=ROUNDROBIN"  # inputs
            "analysis.py --steps 0"  # analysis
            OFF  # checksum
            OFF  # dependency
        )
    endforeach()
    foreach(axis IN ITEMS 0 1 2)
        add_warpx_test(
            test_3d_embedded_boundary_ect_borrowing_${axis}  # name
            3  # dims
            2  # nprocs
            inputs_base_3d_ect_borrowing_${axis}  # inputs
            "analysis.py --steps 64"  # analysis
            OFF  # checksum
            OFF  # dependency
        )
    endforeach()
endif()
