# Donor-budget validity is checked directly by ComputeFaceExtensions in release builds.
# The wedge reaches both one-way and multi-donor eight-way conflict rejection.
if(WarpX_EB)
    add_warpx_test(
        test_2d_embedded_boundary_ect_borrowing_init 2 1
        "inputs_2d max_step=0"
        "analysis.py --steps 0" OFF OFF
    )
    foreach(nprocs IN ITEMS 1 2)
        add_warpx_test(
            test_2d_embedded_boundary_ect_borrowing_${nprocs} 2 ${nprocs}
            inputs_2d "analysis.py --steps 4000" OFF OFF
        )
        # Separate the competing borrowers into different fabs so that local
        # reservation order cannot hide the eight-way conflict on a GPU. With
        # two ranks, round-robin mapping also separates borrowers from their donor.
        add_warpx_test(
            test_2d_embedded_boundary_ect_borrowing_eight_way_${nprocs} 2 ${nprocs}
            "inputs_2d max_step=0 amr.max_grid_size=1 amr.blocking_factor=1 DistributionMapping.strategy=ROUNDROBIN"
            "analysis.py --steps 0" OFF OFF
        )
    endforeach()
    foreach(axis IN ITEMS 0 1 2)
        add_warpx_test(
            test_3d_embedded_boundary_ect_borrowing_${axis} 3 2
            inputs_3d_${axis} "analysis.py --steps 64" OFF OFF
        )
    endforeach()
endif()
