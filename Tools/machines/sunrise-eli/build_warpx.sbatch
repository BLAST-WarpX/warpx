#!/bin/bash
#SBATCH --job-name=build_warpx
#SBATCH --partition=T48H
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# Submit with sbatch --account=<your_account> build_warpx.sbatch <machine_dir>.
set -eo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: sbatch --account=<your_account> build_warpx.sbatch <machine_dir>" >&2
    exit 1
fi
MACHINE_DIR="$1"

source "$HOME/sunrise_warpx.profile"
SRC="$WARPX_SW_DIR/src"
BUILD="$WARPX_SW_DIR/build"
WARPX_NAME=26.12-gcc12-openmpi413-rz-fft
WARPX_BUILD="$BUILD/warpx-$WARPX_NAME"
WARPX_INSTALL="$WARPX_SW_DIR/packages/warpx/$WARPX_NAME"

test -f "$SRC/source_manifest.txt"
# Refuse to build from a different or modified checkout.
while read -r REPO EXPECTED; do
    test "$(git -C "$SRC/$REPO" rev-parse HEAD)" = "$EXPECTED"
    test -z "$(git -C "$SRC/$REPO" status --porcelain --untracked-files=no)"
done < "$SRC/source_manifest.txt"

bash "$MACHINE_DIR/install_dependencies.sh"

pkg-config --modversion fftw3 fftw3f
pkg-config --variable=prefix fftw3
pkg-config --variable=prefix fftw3f

# Use local sources for all fetched dependencies; no network access is needed
# on the compute node.
cmake -S "$SRC/warpx-26.12" \
      -B "$WARPX_BUILD" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$WARPX_INSTALL" \
      -DCMAKE_C_COMPILER=mpicc \
      -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" \
      -DBUILD_TESTING=OFF \
      -DWarpX_DIMS=RZ \
      -DWarpX_COMPUTE=OMP \
      -DWarpX_MPI=ON \
      -DWarpX_OPENPMD=ON \
      -DWarpX_FFT=ON \
      -DWarpX_QED=ON \
      -DWarpX_QED_TABLE_GEN=OFF \
      -DWarpX_QED_TOOLS=OFF \
      -DWarpX_EB=OFF \
      -DWarpX_PETSC=OFF \
      -DWarpX_ASCENT=OFF \
      -DWarpX_CATALYST=OFF \
      -DWarpX_SENSEI=OFF \
      -DWarpX_IPO=OFF \
      -DWarpX_PYTHON=OFF \
      -DWarpX_FASTMATH=OFF \
      -DWarpX_PRECISION=DOUBLE \
      -DWarpX_PARTICLE_PRECISION=DOUBLE \
      -DHDF5_ROOT="$HDF5_ROOT" \
      -DHDF5_USE_STATIC_LIBRARIES=OFF \
      -DopenPMD_USE_HDF5=ON \
      -DWarpX_amrex_src="$SRC/amrex-26.12" \
      -DWarpX_picsar_src="$SRC/picsar-26.10" \
      -DWarpX_openpmd_src="$SRC/openpmd-api-0.17.1" \
      -DopenPMD_json_src="$SRC/json-3.12.0" \
      -DopenPMD_toml11_src="$SRC/toml11-openpmd-0.17.1" \
      -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
      -DopenPMD_USE_ADIOS2=OFF

cmake --build "$WARPX_BUILD" -j "$SLURM_CPUS_PER_TASK"
cmake --install "$WARPX_BUILD"

cp "$SRC/source_manifest.txt" "$WARPX_BUILD/source_manifest.txt"
EXE="$WARPX_INSTALL/bin/warpx.rz.MPI.OMP.DP.PDP.OPMD.FFT.QED"
test -x "$EXE"
sha256sum "$EXE"
ldd "$EXE"
