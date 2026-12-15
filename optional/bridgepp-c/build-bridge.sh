#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source_dir=${BRIDGE_SOURCE:?Set BRIDGE_SOURCE to the Bridge++ 2.1.3 source directory}
for file in VERSION Makefile Makefile_target.inc src/Makefile; do
    if [[ ! -f "$source_dir/$file" ]]; then
        echo "Missing $source_dir/$file. Provide a configured Bridge++ 2.1.3 source tree." >&2
        exit 2
    fi
done
if [[ $(cat "$source_dir/VERSION") != 2.1.3 ]]; then
    echo "The bundled patch targets Bridge++ 2.1.3. Check BRIDGE_SOURCE." >&2
    exit 2
fi
backend=${1:-cpu}
case "$backend" in
  cpu) options=(target=PC_GNU use_alternative=no use_alt_qxs=no use_alt_accel=no
                CXXFLAGS="-O3 -std=gnu++11 -fopenmp -fPIC") ;;
  qxs) options=(target=PC_GNU use_alternative=yes use_alt_qxs=yes use_alt_accel=no use_qxs_arch=general
                CXXFLAGS="-O3 -std=gnu++14 -fopenmp -fPIC") ;;
  qxs-acle) options=(target=Fugaku_CLANG use_alternative=yes use_alt_qxs=yes use_alt_accel=no use_qxs_arch=acle
                     CXXFLAGS="-Nclang -O3 -std=c++14 -fopenmp -fPIC") ;;
  gpu) export OMPI_CXX=nvc++
       options=(target=PC_NVIDIA use_alternative=yes use_alt_accel=yes use_alt_qxs=no
                use_accel_impl=openacc use_device_arch=hopper
                CXXFLAGS="-O3 -std=c++14 -mp -acc -gpu=${GPU_ARCH:-cc90} -fPIC") ;;
  *) echo "Expected cpu, qxs, qxs-acle or gpu" >&2; exit 2 ;;
esac
stage=${2:-build/$backend/bridge}
mkdir -p "$stage/extra"
cp -R "$source_dir"/{Makefile,Makefile_target.inc,VERSION,src} "$stage/"
# Upstream creates these symlinks during link-inline. Avoid nesting them on rebuild.
for link in "$stage/src/lib_alt_QXS/inline" "$stage/src/lib_alt_Accel/BridgeACC"; do
    if [[ -L "$link" ]]; then unlink "$link"; fi
done
patch --batch --forward -d "$stage" -p1 < bridge-2.1.3.patch
make -C "$stage" -j"${JOBS:-12}" lib use_mpi=yes use_thread=omp use_opt_code=yes \
    use_gauge_group=su3 use_static=no use_complex=std use_cpp11=yes "${options[@]}"
