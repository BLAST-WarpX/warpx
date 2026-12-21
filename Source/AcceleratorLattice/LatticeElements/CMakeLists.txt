foreach(D IN LISTS WarpX_DIMS)
    warpx_set_suffix_dims(SD ${D})
    target_sources(lib_${SD}
      PRIVATE
        LatticeElementBase.cpp
        HardEdgedQuadrupole.cpp
        HardEdgedPlasmaLens.cpp
        Sol.cpp
    )
endforeach()
