#!/bin/bash
# Build, from source, the GPU software stack of the large-scale GP runs on Perlmutter GPU nodes: the H2 and
# HODLR GPs (ButterflyPACK), the Wendland and INLA GPs (SuperLU_DIST), both called through george.
#
#   OpenBLAS (sequential) -> ScaLAPACK -> MAGMA -> ButterflyPACK (H2 GPU backend, Python interface)
#   ParMETIS -> SuperLU_DIST (CUDA, Python bridge pdbridge)
#   mpi4py and GPTune's Python requirements -> george -> GPTune's C library (lib_gptuneclcm)
#
# Only the Cray programming environment (compilers, cray-mpich, cray-libsci for SuperLU_DIST and GPTune) and
# the CUDA toolkit are taken from the system. nvCOMP, which NVIDIA distributes only as a binary archive, is
# downloaded. The versions are those of the paper runs (November 2026):
#   OpenBLAS v0.3.30, ScaLAPACK v2.2.0, MAGMA 2.10.0, nvCOMP 5.3.0.16 (CUDA 13), ParMETIS 4.0.3,
#   ButterflyPACK 1d3d6d1 (branch H2_optimization), george 6fdac96 (github.com/gptune/george),
#   except SuperLU_DIST, which is the latest commit of its master branch (github.com/xiaoyeli/superlu_dist).
#   Its Python bridge refactors with a reused sparsity pattern, in 2D and 3D, since cbe6fa10 (29 Nov 2026).
#
# Nothing is deleted or overwritten. A component whose directory already exists is left as it is and not
# rebuilt; the Python packages and george are skipped if george is already installed in GP_PYTHONUSERBASE.
# Each finished step leaves a marker in $PREFIX/.done, so a rerun resumes after the last finished step.
#
# Usage, on a login node (about 1-2 hours with NJOBS=16; the MAGMA library takes the longest):
#   bash example_scripts/config_perlmutter_gp_gpu.sh
#   source $PREFIX/gp_gpu_env.sh      # the environment of the build, written by the last step
#
# Settings (environment variables, all optional):
#   PREFIX             third-party libraries and their sources (default $GPTUNEROOT/gp_gpu_deps)
#   BPACK_DIR          ButterflyPACK checkout, built in $BPACK_DIR/build_gpu (default
#                      examples/ButterflyPACK/ButterflyPACK, where examples/GPTune-Demo/test_GP_h2_unstructured.sh
#                      looks for it; that launcher also reads BPACK_DIR)
#   SUPERLU_DIR        SuperLU_DIST checkout, built in $SUPERLU_DIR/build (default
#                      examples/SuperLU_DIST/superlu_dist_gpu, where examples/GPTune-Demo/superlu_gpu_env.sh
#                      looks for it)
#   SUPERLU_COMMIT     SuperLU_DIST commit to build (default: the latest commit of master)
#   GP_PYTHONUSERBASE  user site for mpi4py, george and GPTune's Python requirements (default the one that
#                      run_env.sh uses, $HOME/.local/perlmutter/python-3.13/26.8.1)
#   GPTUNE_BUILD_DIR   build directory of lib_gptuneclcm (default $GPTUNEROOT/build, where GPTune/lcm.py looks)
#   PY_ENV             Python installation (default NERSC's conda environment 26.8.1, Python 3.13)
#   USE_NVCOMP=0       build ButterflyPACK without nvCOMP (then H2_compress_factors is unavailable)
#   NJOBS              parallel build jobs (default 16)

set -eo pipefail

if [[ $NERSC_HOST != "perlmutter" ]]; then
	echo "This script can only be used on Perlmutter"
	exit 1
fi

GPTUNEROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX=${PREFIX:-$GPTUNEROOT/gp_gpu_deps}
BPACK_DIR=${BPACK_DIR:-$GPTUNEROOT/examples/ButterflyPACK/ButterflyPACK}
SUPERLU_DIR=${SUPERLU_DIR:-$GPTUNEROOT/examples/SuperLU_DIST/superlu_dist_gpu}
GP_PYTHONUSERBASE=${GP_PYTHONUSERBASE:-$HOME/.local/perlmutter/python-3.13/26.8.1}
GPTUNE_BUILD_DIR=${GPTUNE_BUILD_DIR:-$GPTUNEROOT/build}
PY_ENV=${PY_ENV:-/global/common/software/nersc/pe/conda-envs/26.8.1/python-3.13/nersc-python}
PY_VERSION=3.13
USE_NVCOMP=${USE_NVCOMP:-1}
NJOBS=${NJOBS:-16}

OPENBLAS_TAG=v0.3.30
SCALAPACK_TAG=v2.2.0
MAGMA_VERSION=2.10.0
NVCOMP_ARCHIVE=nvcomp-linux-x86_64-5.3.0.16_cuda13-archive
PARMETIS_VERSION=4.0.3
SUPERLU_COMMIT=${SUPERLU_COMMIT:-}
BPACK_COMMIT=${BPACK_COMMIT:-1d3d6d1afe8ea3a05de2b2365bc2640d221442db}
GEORGE_COMMIT=${GEORGE_COMMIT:-6fdac9628968c82406597c3468a66e839ecc1157}

OPENBLAS_LIB=$PREFIX/openblas/lib/libopenblas.so
SCALAPACK_LIB=$PREFIX/scalapack/lib/libscalapack.so
MAGMA_DIR=$PREFIX/magma-$MAGMA_VERSION
NVCOMP_DIR=$PREFIX/$NVCOMP_ARCHIVE
PARMETIS_DIR=$PREFIX/parmetis

# the programming environment of the runs (run_env.sh, perlmutter-gpu-craympich-gnu)
module load PrgEnv-gnu
module load gcc-native/14
module load cray-libsci/26.03.0
module load cray-mpich/9.1.0
module load cudatoolkit/13.2
export CRAYPE_LINK_TYPE=dynamic
export PYTHONUSERBASE=$GP_PYTHONUSERBASE
export PATH=$PYTHONUSERBASE/bin:$PY_ENV/bin:$PATH
unset PYTHONPATH

mkdir -p $PREFIX/src $PREFIX/.done
echo "GPTUNEROOT=$GPTUNEROOT"
echo "PREFIX=$PREFIX  BPACK_DIR=$BPACK_DIR  SUPERLU_DIR=$SUPERLU_DIR"
echo "PYTHONUSERBASE=$PYTHONUSERBASE  python=$(which python)  NJOBS=$NJOBS"

# step NAME COMMAND...: run COMMAND once (a marker in $PREFIX/.done records that it finished)
step() {
	if [ -e $PREFIX/.done/$1 ]; then
		echo "== $1: finished in an earlier run"
		return
	fi
	echo "== $1 ($(date))"
	"${@:2}"
	touch $PREFIX/.done/$1
}

# the CPU libraries and ButterflyPACK link OpenBLAS, so cray-libsci must not be added by the compiler wrappers;
# the GPU builds link the Cray GTL library, as in the runs
without_libsci() ( module unload cray-libsci; "$@" )
with_gpu() ( module load craype-accel-nvidia80; "$@" )
with_gpu_without_libsci() ( module unload cray-libsci; module load craype-accel-nvidia80; "$@" )

openblas() {
	cd $PREFIX/src
	[ -d OpenBLAS ] || git clone --depth 1 --branch $OPENBLAS_TAG https://github.com/OpenMathLib/OpenBLAS.git
	cmake -S OpenBLAS -B OpenBLAS/build \
		-DCMAKE_BUILD_TYPE=Release \
		-DBUILD_SHARED_LIBS=ON \
		-DCMAKE_C_COMPILER=cc \
		-DCMAKE_Fortran_COMPILER=ftn \
		-DUSE_OPENMP=0 \
		-DUSE_THREAD=0 \
		-DNO_AFFINITY=ON \
		-DDYNAMIC_ARCH=OFF \
		-DTARGET=ZEN \
		-DBUILD_TESTING=OFF \
		-DCMAKE_INSTALL_PREFIX=$PREFIX/openblas \
		-DCMAKE_INSTALL_LIBDIR=lib
	cmake --build OpenBLAS/build -j $NJOBS
	cmake --install OpenBLAS/build
}

scalapack() {
	cd $PREFIX/src
	[ -d scalapack ] || git clone --depth 1 --branch $SCALAPACK_TAG https://github.com/Reference-ScaLAPACK/scalapack.git
	cmake -S scalapack -B scalapack/build \
		-DCMAKE_BUILD_TYPE=Release \
		-DBUILD_SHARED_LIBS=ON \
		-DCMAKE_C_COMPILER=cc \
		-DCMAKE_Fortran_COMPILER=ftn \
		-DCMAKE_C_FLAGS="-std=gnu89 -Ofast" \
		-DCMAKE_Fortran_FLAGS="-Ofast -fallow-argument-mismatch" \
		-DBLAS_LIBRARIES=$OPENBLAS_LIB \
		-DLAPACK_LIBRARIES=$OPENBLAS_LIB \
		-DSCALAPACK_BUILD_TESTS=OFF \
		-DCMAKE_INSTALL_PREFIX=$PREFIX/scalapack \
		-DCMAKE_INSTALL_LIBDIR=lib \
		-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
	cmake --build scalapack/build -j $NJOBS
	cmake --install scalapack/build
}

magma() {
	cd $PREFIX
	if [ ! -d magma-$MAGMA_VERSION ]; then
		curl -fsSL -o src/magma-$MAGMA_VERSION.tar.gz https://icl.utk.edu/projectsfiles/magma/downloads/magma-$MAGMA_VERSION.tar.gz
		tar -xzf src/magma-$MAGMA_VERSION.tar.gz
	fi
	cd magma-$MAGMA_VERSION
	# CUDA backend for the A100 (Ampere), LAPACK and BLAS from the sequential OpenBLAS
	cat > make.inc <<'EOF'
BACKEND     = cuda
CUDADIR     = $(CUDA_HOME)
CC          = cc
CXX         = CC
FORT        = ftn
NVCC        = nvcc
DEVCC       = $(NVCC)
ARCH        = ar
ARCHFLAGS   = cr
RANLIB      = ranlib
GPU_TARGET  = Ampere
FPIC        = -fPIC
CFLAGS      = -O3 $(FPIC) -DNDEBUG -DADD_ -Wall -fopenmp -std=c99
CXXFLAGS    = -O3 $(FPIC) -DNDEBUG -DADD_ -Wall -fopenmp -std=c++17
FFLAGS      = -O3 $(FPIC) -DNDEBUG -DADD_ -Wall -Wno-unused-dummy-argument
F90FLAGS    = -O3 $(FPIC) -DNDEBUG -DADD_ -Wall -Wno-unused-dummy-argument -x f95-cpp-input
LDFLAGS     =     $(FPIC)                       -fopenmp
DEVCCFLAGS  = -O3         -DNDEBUG -DADD_
LIBDIR     += $(CRAY_CUDATOOLKIT_POST_LINK_OPTS)
INC        += $(CRAY_CUDATOOLKIT_INCLUDE_OPTS)
-include make.check-cuda
DEVCCFLAGS += -Xcompiler "$(FPIC)" -std=c++17
INC        += -I$(CUDADIR)/include
LIBDIR     += -L$(CUDADIR)/lib64
LIB        += -lcublas -lcusparse -lcudart -lcudadevrt
LIB        += -L@OPENBLAS_LIBDIR@ -lopenblas
LIBDIR     += -Wl,-rpath,@OPENBLAS_LIBDIR@
EOF
	sed -i "s|@OPENBLAS_LIBDIR@|$PREFIX/openblas/lib|g" make.inc
	make -j $NJOBS lib
}

nvcomp() {
	cd $PREFIX
	if [ ! -d $NVCOMP_ARCHIVE ]; then
		curl -fsSL -o src/$NVCOMP_ARCHIVE.tar.xz \
			https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-x86_64/$NVCOMP_ARCHIVE.tar.xz
		tar -xJf src/$NVCOMP_ARCHIVE.tar.xz
	fi
	ls $NVCOMP_DIR/lib/libnvcomp.so $NVCOMP_DIR/include > /dev/null
}

parmetis() {
	cd $PREFIX/src
	if [ ! -d parmetis-$PARMETIS_VERSION ]; then
		curl -fsSL -o parmetis_$PARMETIS_VERSION.orig.tar.gz \
			https://launchpad.net/ubuntu/+archive/primary/+sourcefiles/parmetis/$PARMETIS_VERSION-4/parmetis_$PARMETIS_VERSION.orig.tar.gz
		tar -xzf parmetis_$PARMETIS_VERSION.orig.tar.gz
	fi
	cd parmetis-$PARMETIS_VERSION
	cp $GPTUNEROOT/patches/parmetis/CMakeLists.txt .
	make config shared=1 cc=cc cxx=CC prefix=$PARMETIS_DIR
	make install -j $NJOBS
	cp build/Linux-x86_64/libmetis/libmetis.so $PARMETIS_DIR/lib/
	cp metis/include/metis.h $PARMETIS_DIR/include/
}

superlu() {
	if [ -e $SUPERLU_DIR ]; then
		echo "$SUPERLU_DIR exists: left as it is, not rebuilt"
		return
	fi
	git clone https://github.com/xiaoyeli/superlu_dist.git $SUPERLU_DIR
	cd $SUPERLU_DIR
	[ -n "$SUPERLU_COMMIT" ] && git checkout -q $SUPERLU_COMMIT
	echo "SuperLU_DIST $(git log -1 --format='%h %ad %s' --date=short)"
	mkdir build
	cd build
	# the CUDA triangular solve needs SLU_HAVE_LAPACK (TPL_ENABLE_LAPACKLIB)
	LIBSCI=${CRAY_LIBSCI_PREFIX_DIR}/lib/libsci_gnu_mpi_mp.so
	cmake .. \
		-DCMAKE_CXX_FLAGS="-Ofast -std=c++11 -DAdd_ -DRELEASE" \
		-DCMAKE_C_FLAGS="-std=c11 -DPRNTlevel=0 -DPROFlevel=0 -DDEBUGlevel=0" \
		-DBUILD_SHARED_LIBS=ON \
		-DCMAKE_CXX_COMPILER=CC \
		-DCMAKE_C_COMPILER=cc \
		-DCMAKE_Fortran_COMPILER=ftn \
		-DCMAKE_CUDA_FLAGS="-I${MPICH_DIR}/include" \
		-DTPL_ENABLE_CUDALIB=TRUE \
		-DCMAKE_CUDA_ARCHITECTURES=80 \
		-DCMAKE_INSTALL_PREFIX=$PWD \
		-DCMAKE_INSTALL_LIBDIR=./lib \
		-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
		-DCMAKE_BUILD_TYPE=Release \
		-DTPL_BLAS_LIBRARIES="$LIBSCI" \
		-DTPL_ENABLE_LAPACKLIB=ON \
		-DTPL_LAPACK_LIBRARIES="$LIBSCI" \
		-DTPL_PARMETIS_INCLUDE_DIRS="$PARMETIS_DIR/include" \
		-DTPL_PARMETIS_LIBRARIES="$PARMETIS_DIR/lib/libparmetis.so;$PARMETIS_DIR/lib/libmetis.so" \
		-Denable_tests=OFF
	make -j $NJOBS superlu_dist python
	make install
}

python_packages() {
	if ls -d $PYTHONUSERBASE/lib/python$PY_VERSION/site-packages/george-*.dist-info > /dev/null 2>&1; then
		echo "george is installed in $PYTHONUSERBASE: the Python packages are left as they are"
		return
	fi
	# mpi4py built from source against cray-mpich into the user site, even though the conda environment has
	# its own; GPTune's requirements without george (built below) and mpi4py
	env MPICC=cc python -m pip install --user --ignore-installed --no-deps --no-cache-dir --no-binary=mpi4py 'mpi4py==4.1.2'
	grep -v -E '^(george|mpi4py|--no-binary)' $GPTUNEROOT/requirements_perlmutter.txt > $PREFIX/requirements_gp_gpu.txt
	env CC=cc CXX=CC python -m pip install --user -r $PREFIX/requirements_gp_gpu.txt
}

butterflypack() {
	if [ -e $BPACK_DIR ]; then
		echo "$BPACK_DIR exists: left as it is, not rebuilt"
		return
	fi
	git clone https://github.com/liuyangzhuan/ButterflyPACK.git $BPACK_DIR
	cd $BPACK_DIR
	git checkout -q $BPACK_COMMIT
	NVCOMP_ARGS=()
	if [ "$USE_NVCOMP" = 1 ]; then
		NVCOMP_ARGS=(-DTPL_H2_NVCOMP_INCLUDE_DIRS=$NVCOMP_DIR/include -DTPL_H2_NVCOMP_LIBRARIES=$NVCOMP_DIR/lib/libnvcomp.so)
	fi
	cmake -S . -B build_gpu \
		-DCMAKE_Fortran_FLAGS="-DMPIMODULE -fallow-argument-mismatch" \
		-DBUILD_SHARED_LIBS=ON \
		-DCMAKE_C_COMPILER=cc \
		-DCMAKE_CXX_COMPILER=CC \
		-DCMAKE_Fortran_COMPILER=ftn \
		-DCMAKE_CUDA_ARCHITECTURES=80 \
		-Denable_h2_gpu=ON \
		-Denable_python=ON \
		-Denable_openmp=ON \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_INSTALL_PREFIX=$BPACK_DIR/build_gpu \
		-DCMAKE_INSTALL_LIBDIR=./lib \
		-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
		-DTPL_BLAS_LIBRARIES=$OPENBLAS_LIB \
		-DTPL_LAPACK_LIBRARIES=$OPENBLAS_LIB \
		-DTPL_SCALAPACK_LIBRARIES=$SCALAPACK_LIB \
		-DTPL_H2_MAGMA_INCLUDE_DIRS=$MAGMA_DIR/include \
		-DTPL_H2_MAGMA_LIBRARIES=$MAGMA_DIR/lib/libmagma.so \
		"${NVCOMP_ARGS[@]}"
	cmake --build build_gpu -j $NJOBS
	cmake --install build_gpu
}

george() {
	if ls -d $PYTHONUSERBASE/lib/python$PY_VERSION/site-packages/george-*.dist-info > /dev/null 2>&1; then
		echo "george is installed in $PYTHONUSERBASE: left as it is"
		return
	fi
	cd $PREFIX/src
	[ -d george ] || git clone https://github.com/gptune/george.git
	cd george
	git checkout -q $GEORGE_COMMIT
	git submodule update --init --recursive
	# never run generate_kernels.py: the generated kernel files carry hand edits (see george commit 6fdac96)
	env CC=cc CXX=CC python -m pip install --user .
}

gptune_lib() {
	if [ -e $GPTUNE_BUILD_DIR/lib_gptuneclcm.so ]; then
		echo "$GPTUNE_BUILD_DIR/lib_gptuneclcm.so exists: left as it is"
		return
	fi
	LIBSCI=${CRAY_LIBSCI_PREFIX_DIR}/lib/libsci_gnu_mpi_mp.so
	cmake -S $GPTUNEROOT -B $GPTUNE_BUILD_DIR \
		-DCMAKE_CXX_FLAGS="-fopenmp" \
		-DCMAKE_C_FLAGS="-fopenmp" \
		-DCMAKE_Fortran_FLAGS="-fopenmp -fallow-argument-mismatch" \
		-DBUILD_SHARED_LIBS=ON \
		-DCMAKE_CXX_COMPILER=CC \
		-DCMAKE_C_COMPILER=cc \
		-DCMAKE_Fortran_COMPILER=ftn \
		-DCMAKE_BUILD_TYPE=Release \
		-DTPL_BLAS_LIBRARIES="$LIBSCI" \
		-DTPL_LAPACK_LIBRARIES="$LIBSCI" \
		-DTPL_SCALAPACK_LIBRARIES="$LIBSCI" \
		-DGPTUNE_INSTALL_PATH="$PYTHONUSERBASE/lib/python$PY_VERSION/site-packages"
	cmake --build $GPTUNE_BUILD_DIR -j $NJOBS
}

environment() {
	cat > $PREFIX/gp_gpu_env.sh <<EOF
# The environment of the GPU GP stack built by example_scripts/config_perlmutter_gp_gpu.sh ($(date +%F)).
module load PrgEnv-gnu
module load gcc-native/14
module load cray-libsci/26.03.0
module load cray-mpich/9.1.0
module load cudatoolkit/13.2
export CRAYPE_LINK_TYPE=dynamic
export PYTHONUSERBASE=$PYTHONUSERBASE
export PATH=$PYTHONUSERBASE/bin:$PY_ENV/bin:\$PATH
export LD_LIBRARY_PATH=$PREFIX/openblas/lib:$PREFIX/scalapack/lib:$MAGMA_DIR/lib:$NVCOMP_DIR/lib:$PARMETIS_DIR/lib:\$LD_LIBRARY_PATH
export BPACK_DIR=$BPACK_DIR
export BPACK_PYTHON_LIB_PATH=$BPACK_DIR/build_gpu/lib/
export SUPERLU_PYTHON_LIB_PATH=$SUPERLU_DIR/build/lib/PYTHON/
export PYTHONPATH=$BPACK_DIR/build_gpu/lib/:$SUPERLU_DIR/build/lib/PYTHON/:$GPTUNEROOT:$PYTHONUSERBASE/lib/python$PY_VERSION/site-packages
EOF
	# import check (no MPI initialization on a login node)
	( source $PREFIX/gp_gpu_env.sh
	  MPI4PY_RC_INITIALIZE=false python -c "
import mpi4py, dPy_BPACK_wrapper, pdbridge, george
from george import kernels
print('mpi4py', mpi4py.__version__, '| george', george.__version__, george.__file__)
print('ButterflyPACK', dPy_BPACK_wrapper.__file__)
print('pdbridge', pdbridge.__file__)
print('Matern1Kernel', kernels.Matern1Kernel(1.0, ndim=2) is not None)" )
	echo "Environment written to $PREFIX/gp_gpu_env.sh"
}

step openblas without_libsci openblas
step scalapack without_libsci scalapack
step magma with_gpu_without_libsci magma
[ "$USE_NVCOMP" = 1 ] && step nvcomp nvcomp
step parmetis parmetis
step superlu with_gpu superlu
step python_packages python_packages
step butterflypack with_gpu_without_libsci butterflypack
step george george
step gptune_lib gptune_lib
environment

cat <<EOF

Done. To use this build:
  source $PREFIX/gp_gpu_env.sh
A smoke test of this build, an H2 and a Wendland GP on one GPU node: example_scripts/run_perlmutter_gp_gpu_smoke.sh
(GP_ENV=$PREFIX/gp_gpu_env.sh). The launchers in examples/GPTune-Demo source run_env.sh, which sets
PYTHONUSERBASE=\$HOME/.local/perlmutter/python-3.13/26.8.1 and PYTHONPATH from it; with the defaults of this script
(GP_PYTHONUSERBASE, BPACK_DIR, SUPERLU_DIR) they use this build, except that test_GP_h2_unstructured.sh puts its own
MAGMA and nvCOMP on LD_LIBRARY_PATH. It takes another ButterflyPACK through BPACK_DIR.
EOF
