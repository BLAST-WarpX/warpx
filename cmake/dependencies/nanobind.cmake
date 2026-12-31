function(find_nanobind)
    if(COMMAND nanobind_add_module)
        message(STATUS "nanobind CMake helpers already imported")
    elseif(WarpX_nanobind_src)
        message(STATUS "Compiling local nanobind ...")
        message(STATUS "nanobind source path: ${WarpX_nanobind_src}")
        if(NOT IS_DIRECTORY ${WarpX_nanobind_src})
            message(FATAL_ERROR "Specified directory WarpX_nanobind_src='${WarpX_nanobind_src}' does not exist!")
        endif()
    elseif(WarpX_nanobind_internal)
        message(STATUS "Downloading nanobind ...")
        message(STATUS "nanobind repository: ${WarpX_nanobind_repo} (${WarpX_nanobind_branch})")
        include(FetchContent)
    endif()

    if(COMMAND nanobind_add_module)
        # The helpers were provided by a parent project.
    elseif(WarpX_nanobind_internal OR WarpX_nanobind_src)
        set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
        if(WarpX_nanobind_src)
            add_subdirectory(${WarpX_nanobind_src} _deps/localnanobind-build/)
        else()
            FetchContent_Declare(fetchednanobind
                GIT_REPOSITORY ${WarpX_nanobind_repo}
                GIT_TAG        ${WarpX_nanobind_branch}
                GIT_SUBMODULES_RECURSE TRUE
                BUILD_IN_SOURCE 0
            )
            FetchContent_MakeAvailable(fetchednanobind)

            mark_as_advanced(FETCHCONTENT_BASE_DIR)
            mark_as_advanced(FETCHCONTENT_FULLY_DISCONNECTED)
            mark_as_advanced(FETCHCONTENT_QUIET)
            mark_as_advanced(FETCHCONTENT_SOURCE_DIR_FETCHEDnanobind)
            mark_as_advanced(FETCHCONTENT_UPDATES_DISCONNECTED)
            mark_as_advanced(FETCHCONTENT_UPDATES_DISCONNECTED_FETCHEDnanobind)
        endif()
    else()
        find_package(nanobind ${nanobind_version_min} CONFIG REQUIRED)
        message(STATUS "nanobind: Found version '${nanobind_VERSION}'")
    endif()
endfunction()

set(WarpX_nanobind_src ""
    CACHE PATH
    "Local path to nanobind source directory (preferred if set)")

option(WarpX_nanobind_internal "Download & build nanobind" ON)
set(WarpX_nanobind_repo "https://github.com/wjakob/nanobind.git"
    CACHE STRING
    "Repository URI to pull and build nanobind from if(WarpX_nanobind_internal)")

file(READ "${WarpX_SOURCE_DIR}/dependencies.json" dependencies_data)
string(JSON nanobind_version_min GET "${dependencies_data}" version_nanobind_min)
string(JSON nanobind_commit GET "${dependencies_data}" commit_nanobind)
string(REGEX REPLACE "^v" "" nanobind_version_min "${nanobind_version_min}")

set(WarpX_nanobind_branch ${nanobind_commit}
    CACHE STRING
    "Repository branch for WarpX_nanobind_repo if(WarpX_nanobind_internal)")

find_nanobind()
