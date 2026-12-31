/* Copyright 2021-2022 The WarpX Community
 *
 * This header is used to centrally define classes that shall not violate the
 * C++ one-definition-rule (ODR) for various Python translation units.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_PYWARPX_H_
#define WARPX_PYWARPX_H_

#include <cstdio>  // nanobind 3.1.0 misses this include

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <string>
#include <type_traits>

namespace nb = nanobind;
//using namespace warpx;


/** Function argument that accepts everything that NumPy can convert to an array
 *
 * The data is contiguous (C order) on the host. It is only copied if the type
 * or memory layout of the argument differ.
 */
template<typename T>
struct ArrayLike
{
    nb::ndarray<T const, nb::numpy, nb::c_contig> array;

    [[nodiscard]] T const * data () const { return array.data(); }
};

namespace nanobind::detail
{
    template<typename T>
    struct type_caster<ArrayLike<T>>
    {
        NB_TYPE_CASTER(ArrayLike<T>, const_name("numpy.typing.ArrayLike"))

        bool from_python (handle src, uint32_t /* flags */, cleanup_list * /* cleanup */) noexcept
        {
            static_assert(std::is_floating_point_v<T> || (std::is_integral_v<T> && std::is_signed_v<T>));
            std::string const dtype = (std::is_floating_point_v<T> ? "f" : "i") + std::to_string(sizeof(T));
            try
            {
                object const arr = module_::import_("numpy").attr("ascontiguousarray")(src, dtype.c_str());
                return try_cast(arr, value.array);
            }
            catch (python_error const &)  // not convertible: try other overloads
            {
                return false;
            }
        }
    };
}

#endif  // WARPX_PYWARPX_H_
