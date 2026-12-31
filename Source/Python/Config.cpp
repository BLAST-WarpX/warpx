/* Copyright 2026 The WarpX Community
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#include "pyWarpX.H"

#include <WarpX.H>

#include <AMReX.H>
#include <AMReX_SIMD.H>

#ifdef WARPX_USE_OPENPMD
#   include <openPMD/version.hpp>
#endif

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>


namespace
{
    using ConfigValue = std::variant<
        bool,
        int,
        std::string,
        std::map<std::string, bool>,
        std::optional<std::string>
    >;
    struct ConfigEntry
    {
        ConfigValue value;
        char const * doc;
    };
    using ConfigMap = std::map<std::string, ConfigEntry>;

    std::string config_repr (std::string const & module_name, ConfigMap const & config)
    {
        std::size_t name_width = 0;
        for (auto const & entry : config)
        {
            if (entry.first.size() > name_width)
            {
                name_width = entry.first.size();
            }
        }

        std::string repr = module_name + ".Config:";
        for (auto const & [name, entry] : config)
        {
            repr += "\n    " + name;
            repr.append(name_width - name.size(), ' ');
            repr += " = ";
            if (name == "openpmd_backends")
            {
                // show only the enabled backends
                nb::list enabled_backends;
                auto const & backends = std::get<std::map<std::string, bool>>(entry.value);
                for (auto const & [backend, enabled] : backends)
                {
                    if (enabled)
                    {
                        enabled_backends.append(backend);
                    }
                }
                repr += nb::repr(enabled_backends).c_str();
            }
            else
            {
                repr += nb::repr(nb::cast(entry.value)).c_str();
            }
        }
        return repr;
    }
}

void init_Config (nb::module_& m)
{
    std::optional<std::string> gpu_backend;
#ifdef AMREX_USE_CUDA
    gpu_backend = "CUDA";
#elif defined(AMREX_USE_HIP)
    gpu_backend = "HIP";
#elif defined(AMREX_USE_DPCPP)
    gpu_backend = "SYCL";
#endif

    std::shared_ptr<ConfigMap const> const config = std::make_shared<ConfigMap>(
        ConfigMap{
            {"gpu_backend", {
                gpu_backend,
                "GPU backend ('CUDA', 'HIP' or 'SYCL'), None without GPU support"}},

            {"have_fft", {
#ifdef WARPX_USE_FFT
                true,
#else
                false,
#endif
                "Build supports FFT-based (spectral) solvers and features"}},

            {"have_gpu", {
#ifdef AMREX_USE_GPU
                true,
#else
                false,
#endif
                "Build supports GPUs"}},

            {"have_mpi", {
#ifdef AMREX_USE_MPI
                true,
#else
                false,
#endif
                "Build supports MPI"}},

            {"have_omp", {
#ifdef AMREX_USE_OMP
                true,
#else
                false,
#endif
                "Build supports OpenMP"}},

            {"have_openpmd", {
#ifdef WARPX_USE_OPENPMD
                true,
#else
                false,
#endif
                "Build supports openPMD I/O"}},

            {"have_simd", {
#ifdef AMREX_USE_SIMD
                true,
#else
                false,
#endif
                "Build supports explicit SIMD vectorization"}},

            {"openpmd_backends", {
#ifdef WARPX_USE_OPENPMD
                openPMD::getVariants(),
#else
                std::map<std::string, bool>{},
#endif
                "Available openPMD-api backends and if they are enabled"}},

            {"precision", {
#ifdef AMREX_USE_FLOAT
                std::string{"SINGLE"},
#else
                std::string{"DOUBLE"},
#endif
                "Floating point precision of amrex::Real ('SINGLE' or 'DOUBLE')"}},

            {"precision_particles", {
#ifdef AMREX_SINGLE_PRECISION_PARTICLES
                std::string{"SINGLE"},
#else
                std::string{"DOUBLE"},
#endif
                "Floating point precision of amrex::ParticleReal ('SINGLE' or 'DOUBLE')"}},

            {"simd_size", {
                static_cast<int>(amrex::simd::native_simd_size_particlereal),
                "Number of amrex::ParticleReal elements in a native SIMD vector"}},
        }
    );

    // Printing the class itself (repr(Config)) shows the build configuration in
    // interactive use. This needs a custom metaclass, but nanobind's metaclass
    // cannot be derived from. Thus, Config is a regular Python class and the
    // properties of its metaclass act as read-only static properties.
    nb::object const builtins = nb::module_::import_("builtins");
    nb::object const py_type = builtins.attr("type");
    nb::object const py_property = builtins.attr("property");

    nb::dict metaclass_namespace;
    metaclass_namespace["__module__"] = m.attr("__name__");
    metaclass_namespace["__repr__"] = nb::cpp_function(
        [config, module_name = nb::cast<std::string>(m.attr("__name__"))]() {
            return config_repr(module_name, *config);
        },
        nb::name("__repr__")
    );

    nb::dict config_namespace;
    config_namespace["__module__"] = m.attr("__name__");
    config_namespace["__doc__"] = "Build configuration of WarpX";
    config_namespace["to_dict"] = builtins.attr("staticmethod")(nb::cpp_function(
        [config]() {
            nb::dict d;
            for (auto const & [name, entry] : *config)
            {
                d[name.c_str()] = entry.value;
            }
            return d;
        },
        nb::name("to_dict"),
        "Return the WarpX build configuration as a dictionary."
    ));

    for (auto const & kv : *config)
    {
        char const * const name = kv.first.c_str();
        ConfigEntry const & entry = kv.second;
        metaclass_namespace[name] = py_property(
            nb::cpp_function(
                [value = entry.value](nb::handle) { return value; },
                nb::name(name)
            ),
            nb::arg("doc") = entry.doc
        );
        // shadowed by the metaclass property above; documents the attribute
        // for stubs, Sphinx and tab completion
        config_namespace[name] = entry.value;
    }

    nb::object const config_metaclass = py_type(
        "ConfigMeta", nb::make_tuple(py_type), metaclass_namespace
    );
    m.attr("Config") = config_metaclass(
        "Config", nb::make_tuple(), config_namespace
    );
}
