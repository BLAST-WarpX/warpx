#!/bin/bash
#
# Download all sources on the login node before compiling in batch.

set -eo pipefail

source "$HOME/sunrise_warpx.profile"

SRC="$WARPX_SW_DIR/src"
PACKAGES="$WARPX_SW_DIR/packages"
mkdir -p "$SRC" "$PACKAGES/cmake"

# The system CMake/3.24.3 is too old for WarpX 26.12.
# The Kitware binary package below was tested on SUNRISE.
CMAKE_VERSION=3.31.12
CMAKE_NAME="cmake-$CMAKE_VERSION-linux-x86_64"
CMAKE_URL="https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION"

if [ ! -x "$PACKAGES/cmake/$CMAKE_NAME/bin/cmake" ]; then
    (
        TMP=$(mktemp -d)
        trap 'rm -rf -- "$TMP"' EXIT
        cd "$TMP"
        curl -fL --retry 2 -O "$CMAKE_URL/$CMAKE_NAME.tar.gz"
        curl -fL --retry 2 -O "$CMAKE_URL/cmake-$CMAKE_VERSION-SHA-256.txt"
        grep -F "$CMAKE_NAME.tar.gz" "cmake-$CMAKE_VERSION-SHA-256.txt" > checksum.txt
        sha256sum -c checksum.txt
        tar -xzf "$CMAKE_NAME.tar.gz" -C "$PACKAGES/cmake"
    )
fi
"$PACKAGES/cmake/$CMAKE_NAME/bin/cmake" --version

# FFTW source: needed for single-precision libraries in addition to the module.
if [ ! -f "$SRC/fftw-3.3.10.tar.gz" ]; then
    curl -fL --retry 2 https://www.fftw.org/fftw-3.3.10.tar.gz -o "$SRC/fftw-3.3.10.tar.gz"
fi
echo "56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467  $SRC/fftw-3.3.10.tar.gz" | sha256sum -c

# Pin the source versions of the validated WarpX 26.12 stack.
# Do not overwrite or switch an existing checkout.
verify_source() {
    local name="$1" expected="$2" actual
    actual=$(git -C "$SRC/$name" rev-parse HEAD)
    if [ "$actual" != "$expected" ] || [ -n "$(git -C "$SRC/$name" status --porcelain --untracked-files=no)" ]; then
        echo "Unexpected commit or tracked changes in $SRC/$name; use a clean checkout." >&2
        exit 1
    fi
}

clone_tag() {
    local name="$1" url="$2" tag="$3" commit="$4"
    if [ ! -e "$SRC/$name" ]; then
        git clone --branch "$tag" --depth 1 "$url" "$SRC/$name"
    fi
    verify_source "$name" "$commit"
}

clone_tag warpx-26.12 https://github.com/BLAST-WarpX/warpx.git 26.12 a95aa2044002130552cda6fe6be7f71c28b9d2b9
clone_tag amrex-26.12 https://github.com/AMReX-Codes/amrex.git 26.12 db5d6cd20249c0a559d10361e5b5c05d45b3e9eb
clone_tag picsar-26.10 https://github.com/ECP-WarpX/picsar.git 26.10 9eea6a765436e49d8334592126ddbee5ace3627f
clone_tag openpmd-api-0.17.1 https://github.com/openPMD/openPMD-api.git 0.17.1 f0033b4deee00ec2b76cafcdd765e960b4906e31
clone_tag json-3.12.0 https://github.com/nlohmann/json.git v3.12.0 55f93686c01528224f448c19128836e7df245f72
clone_tag blaspp-2025.05.28 https://github.com/icl-utk-edu/blaspp.git v2025.05.28 37b744ed72997d190a9cff651c464a71330aeec0
clone_tag lapackpp-2025.05.28 https://github.com/icl-utk-edu/lapackpp.git v2025.05.28 b7991ec3cf3e404083d9ac09f146a5ac86397cc8

TOML_COMMIT=b32a2fff0d27e1f7522f26a125101500ddb47156
TOML_DIR="$SRC/toml11-openpmd-0.17.1"
if [ ! -e "$TOML_DIR" ]; then
    git init "$TOML_DIR"
    git -C "$TOML_DIR" remote add origin https://github.com/ToruNiina/toml11.git
    git -C "$TOML_DIR" fetch --depth 1 origin "$TOML_COMMIT"
    git -C "$TOML_DIR" checkout --detach FETCH_HEAD
fi
verify_source toml11-openpmd-0.17.1 "$TOML_COMMIT"

# Record the exact source revisions for the batch build.
for REPO in warpx-26.12 amrex-26.12 picsar-26.10 openpmd-api-0.17.1 \
    json-3.12.0 toml11-openpmd-0.17.1 blaspp-2025.05.28 lapackpp-2025.05.28
do
    printf '%-28s %s\n' "$REPO" "$(git -C "$SRC/$REPO" rev-parse HEAD)"
done | tee "$SRC/source_manifest.txt"
