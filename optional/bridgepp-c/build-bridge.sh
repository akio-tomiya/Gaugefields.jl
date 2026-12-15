#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir=${BRIDGE_SOURCE:?Set BRIDGE_SOURCE to the Bridge++ source directory}
source_dir=$(cd "$source_dir" && pwd -P)
for file in VERSION Makefile_target.inc src/Makefile; do
    [[ -f "$source_dir/$file" ]] || { echo "Missing $source_dir/$file" >&2; exit 2; }
done
echo "Building Bridge++ $(cat "$source_dir/VERSION") from unmodified sources"
backend=${1:-cpu}
case "$backend" in
  cpu) options=(target=PC_GNU use_alternative=no use_alt_qxs=no use_alt_accel=no)
       flags="-O3 -std=gnu++11 -fopenmp" ;;
  qxs) options=(target=PC_GNU use_alternative=yes use_alt_qxs=yes use_alt_accel=no use_qxs_arch=general)
       flags="-O3 -std=gnu++14 -fopenmp" ;;
  qxs-acle) options=(target=Fugaku_CLANG use_alternative=yes use_alt_qxs=yes use_alt_accel=no use_qxs_arch=acle)
            flags="-Nclang -O3 -std=c++14 -fopenmp" ;;
  gpu) export OMPI_CXX=nvc++
       options=(target=PC_NVIDIA use_alternative=yes use_alt_accel=yes use_alt_qxs=no
                use_accel_impl=openacc use_device_arch=hopper)
       flags="-O3 -std=c++14 -mp -acc -gpu=${GPU_ARCH:-cc90}" ;;
  *) echo "Expected cpu, qxs, qxs-acle or gpu" >&2; exit 2 ;;
esac
# Set these on the upstream Make invocation so make.inc records the same
# compiler and flags for both wrappers, including later wrapper-only builds.
if [[ -n ${BRIDGE_CXX:-} ]]; then options+=("CXX=$BRIDGE_CXX"); fi
flags=${BRIDGE_CXXFLAGS:-$flags}
if [[ " $flags " != *" -fPIC "* ]]; then flags+=" -fPIC"; fi
options+=("CXXFLAGS=$flags")
stage=${2:-build/$backend/upstream}
case "$(realpath -m "$stage")/" in
  "$source_dir/"*) echo "Choose a BUILD_ROOT outside the Bridge++ source directory" >&2; exit 2 ;;
esac
# A fresh tree prevents stale objects and preserves the supplied installation.
mkdir -p "$(dirname "$stage")"
mkdir "$stage" || { echo "Choose a fresh BUILD_ROOT for a new Bridge++ build" >&2; exit 2; }
mkdir "$stage/extra"
cp -RH "$source_dir"/{Makefile_target.inc,VERSION,src} "$stage/"
if [[ -f "$source_dir/Makefile" ]]; then
    cp "$source_dir/Makefile" "$stage/"
else
    cp "$source_dir/Makefile.in" "$stage/"
    (cd "$stage" && sh "$source_dir/makeconfig.sh" </dev/null)
    test -s "$stage/Makefile"
fi
# Upstream creates these symlinks during link-inline. Avoid nesting them on rebuild.
for link in "$stage/src/lib_alt_QXS/inline" "$stage/src/lib_alt_Accel/BridgeACC"; do
    if [[ -L "$link" ]]; then unlink "$link"; fi
done
make -C "$stage" -j"${JOBS:-12}" lib build_dir=./build use_mpi=yes use_thread=omp use_opt_code=yes \
    use_gauge_group=su3 use_static=no use_complex=std use_cpp11=yes "${options[@]}"
