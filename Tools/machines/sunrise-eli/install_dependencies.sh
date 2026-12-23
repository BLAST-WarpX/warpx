#!/bin/bash
#
# Invoked by build_warpx.sbatch on a compute node.
# Sources must have been downloaded by prepare_sources.sh on the login node.

set -eo pipefail

if [ -z "${SLURM_JOB_ID:-}" ] || [ -z "${SLURM_CPUS_PER_TASK:-}" ]; then
    echo "Run this script in a Slurm job via build_warpx.sbatch." >&2
    exit 1
fi

: "${WARPX_SW_DIR:?Source sunrise_warpx.profile first}"
: "${FFTW_SINGLE_ROOT:?Source sunrise_warpx.profile first}"
: "${LINALG_ROOT:?Source sunrise_warpx.profile first}"

SRC="$WARPX_SW_DIR/src"
BUILD="$WARPX_SW_DIR/build"
JOBS="$SLURM_CPUS_PER_TASK"

# FFTW single precision: required by AMReX 26.12 even with double-precision WarpX.
FFTW_ARCHIVE="$SRC/fftw-3.3.10.tar.gz"
FFTW_BUILD="$BUILD/fftw-3.3.10-single_$SLURM_JOB_ID"

echo "56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467  $FFTW_ARCHIVE" | sha256sum -c
mkdir -p "$FFTW_BUILD" "$FFTW_SINGLE_ROOT" "$LINALG_ROOT"

(
    cd "$FFTW_BUILD"
    tar -xzf "$FFTW_ARCHIVE" --strip-components=1
    CC=gcc MPICC=mpicc CFLAGS="-O3" ./configure \
        --prefix="$FFTW_SINGLE_ROOT" \
        --libdir="$FFTW_SINGLE_ROOT/lib" \
        --enable-float \
        --enable-openmp \
        --enable-threads \
        --enable-mpi \
        --enable-shared \
        --enable-sse2 \
        --disable-fortran
    make -j "$JOBS"
    make install
)

test -f "$FFTW_SINGLE_ROOT/lib/pkgconfig/fftw3f.pc"
test -e "$FFTW_SINGLE_ROOT/lib/libfftw3f.so"
test -e "$FFTW_SINGLE_ROOT/lib/libfftw3f_omp.so"

# BLAS++ and LAPACK++ for PSATD in RZ geometry, using the system OpenBLAS.
cmake -S "$SRC/blaspp-2025.05.28" \
      -B "$BUILD/blaspp-2025.05.28-cpu" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$LINALG_ROOT" \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -Dbuild_tests=OFF \
      -Dgpu_backend=none \
      -Duse_openmp=OFF \
      -Duse_cmake_find_blas=ON \
      -DBLA_VENDOR=OpenBLAS \
      -DBLA_SIZEOF_INTEGER=4
cmake --build "$BUILD/blaspp-2025.05.28-cpu" -j "$JOBS"
cmake --install "$BUILD/blaspp-2025.05.28-cpu"

cmake -S "$SRC/lapackpp-2025.05.28" \
      -B "$BUILD/lapackpp-2025.05.28-cpu" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$LINALG_ROOT" \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -Dbuild_tests=OFF \
      -Dgpu_backend=none \
      -Duse_cmake_find_lapack=ON \
      -DBLA_VENDOR=OpenBLAS \
      -DBLA_SIZEOF_INTEGER=4
cmake --build "$BUILD/lapackpp-2025.05.28-cpu" -j "$JOBS"
cmake --install "$BUILD/lapackpp-2025.05.28-cpu"
