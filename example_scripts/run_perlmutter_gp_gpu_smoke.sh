#!/bin/bash
# Smoke test of the GPU GP stack built by example_scripts/config_perlmutter_gp_gpu.sh, on one Perlmutter GPU node.
# Both tests fit the GP hyperparameters with gradient L-BFGS on 2D data:
#   h2        H2 GP, ButterflyPACK on the 4 GPUs (4 MPI ranks), objective 2, N = 10240, anisotropic RBF kernel
#             on points scaled by the length scales (model_comparison_updated_bpack.py with the settings of
#             examples/GPTune-Demo/test_GP_h2_unstructured.sh aniso_scaled and USE_GPU=1)
#   wendland  Wendland GP, SuperLU_DIST on the 4 GPUs (2x2 process grid), objective 4, N = 10000
#             (model_comparison_updated_superlu.py with the settings of examples/GPTune-Demo/superlu_gpu_env.sh)
# Each test takes 1 to 3 minutes. The drivers talk to the MPI workers through files (CONTROL_FILE, DATA_FILE,
# RESULT_FILE), so the driver must run on the node of worker rank 0.
#
# Usage, from the GPTune directory. salloc runs its command on the login node, so the script is started in an
# interactive step on the GPU node; its own srun calls then start the workers:
#   salloc -A <account> -q interactive -C gpu -N 1 --gpus-per-node=4 -t 00:30:00 \
#       srun --interactive --preserve-env -N 1 -n 1 bash example_scripts/run_perlmutter_gp_gpu_smoke.sh
#
# Settings (environment variables, all optional):
#   GP_ENV    environment of the build (default $GPTUNEROOT/gp_gpu_deps/gp_gpu_env.sh, written by the build script)
#   RUN_DIR   directory of the logs and results (default $SCRATCH/gp_gpu_smoke/<job id>)
#   TESTS     tests to run (default "h2 wendland")
#
# Results of the build of 29 Nov 2026 (job 62234892), the same as those of the stack of the paper runs:
#   h2        -loglikelihood -6.69080815e+04, RMSE 4.498828e-04, 63 iterations
#   wendland  -loglikelihood -2.01773018e+04, RMSE 5.916144e-03, 18 iterations

GPTUNEROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEMO=$GPTUNEROOT/examples/GPTune-Demo
GP_ENV=${GP_ENV:-$GPTUNEROOT/gp_gpu_deps/gp_gpu_env.sh}
RUN_DIR=${RUN_DIR:-$SCRATCH/gp_gpu_smoke/${SLURM_JOB_ID:-$$}}
TESTS=${TESTS:-"h2 wendland"}

if [ ! -r "$GP_ENV" ]; then
    echo "Missing $GP_ENV: build the stack with example_scripts/config_perlmutter_gp_gpu.sh or set GP_ENV" >&2
    exit 1
fi
. $GP_ENV
module load craype-accel-nvidia80 >/dev/null 2>&1
# sequential OpenBLAS of the build, preloaded in the ButterflyPACK workers (OpenMP-threaded H2 code)
OPENBLAS_SEQ=$(dirname $GP_ENV)/openblas/lib/libopenblas.so.0
echo "job ${SLURM_JOB_ID:-none} on $(hostname), tests: $TESTS, results in $RUN_DIR"
echo "environment $GP_ENV, python $(which python)"

# wait for the driver; stop it if the workers exit first, or after 20 minutes; return the driver's exit status
watch_driver () {  # driver_pid worker_pid
    local t=0
    while kill -0 $1 2>/dev/null; do
        if ! kill -0 $2 2>/dev/null; then echo "  the workers exited before the driver"; kill $1; break; fi
        if [ $t -ge 1200 ]; then echo "  the driver did not finish in 20 minutes"; kill $1; break; fi
        sleep 5; t=$((t + 5))
    done
    wait $1
    local status=$?
    echo "  driver exit status $status"
    return $status
}

run_h2 () {
    local dir=$RUN_DIR/h2; mkdir -p $dir; cd $dir
    echo "== h2 $(date +%T)"
    # node-local files for the driver and worker rank 0
    local shm=/dev/shm/gp_smoke_${SLURM_JOB_ID:-$$}_h2; mkdir -p $shm
    export CONTROL_FILE=$shm/control.txt DATA_FILE=$shm/data.bin RESULT_FILE=$shm/result.bin MAX_ID_FILE=10
    export OMP_NUM_THREADS=16
    # one rank per GPU; CUDA-aware MPI in the workers only (the Cray GTL library is preloaded, since mpi4py
    # initializes MPI before ButterflyPACK is loaded)
    srun -N 1 -n 4 -c 32 --cpu_bind=cores --ntasks-per-node=4 --gpus-per-node=4 \
        env LD_PRELOAD=$CRAY_MPICH_ROOTDIR/gtl/lib/libmpi_gtl_cuda.so:$OPENBLAS_SEQ OPENBLAS_NUM_THREADS=1 \
        MPICH_GPU_SUPPORT_ENABLED=1 MPICH_ASYNC_PROGRESS=1 \
        bash -c 'export CUDA_VISIBLE_DEVICES=$((SLURM_LOCALID % ${SLURM_GPUS_ON_NODE:-4})); exec "$@"' h2 \
        python -u $BPACK_PYTHON_LIB_PATH/dPy_BPACK_worker.py -option --xyzsort 0 --format 7 --sym 1 \
        --reduction_threshold 4 --tol_comp 1e-10 --h2_id_proxy 2 --baca_batch 32 --h2_id_radius 2 --nmin_leaf 64 \
        --errsol 0 --verbosity 0 --h2_unstructured 1 --H2_XRR_factor 1 --h2_lazy_schur 2 --h2_use_sketch 2 \
        --H2_use_gpu 1 > worker.log 2>&1 &
    local wpid=$!
    python -u $DEMO/model_comparison_updated_bpack.py -format 7 -objtype 2 -NS 10241 -isotropic 0 \
        -bpack_scaled_geometry 1 -optimizer gradient > driver.log 2>&1 &
    watch_driver $! $wpid
    local status=$?
    python -c "from dPy_BPACK_wrapper import *; bpack_terminate()" 2>/dev/null
    sleep 2; kill $wpid 2>/dev/null; wait $wpid
    rm -rf $shm
    return $status
}

run_wendland () {
    local dir=$RUN_DIR/wendland; mkdir -p $dir; cd $dir
    echo "== wendland $(date +%T)"
    export SUPERLU_LBS=GD SUPERLU_ACC_OFFLOAD=1 GPU3DVERSION=0 SUPERLU_ACC_SOLVE=0 SUPERLU_BIND_MPI_GPU=1 \
        SUPERLU_MAXSUP=256 SUPERLU_RELAX=64 SUPERLU_MAX_BUFFER_SIZE=100000000 SUPERLU_NUM_LOOKAHEADS=2 \
        SUPERLU_NUM_GPU_STREAMS=1 SUPERLU_N_GEMM=6000 SUPERLU_MPI_PROCESS_PER_GPU=1 SUPERLU_REUSE_PATTERN=1
    # SuperLU_DIST communicates host buffers only
    export MPICH_GPU_SUPPORT_ENABLED=0
    export CONTROL_FILE=$dir/control.txt DATA_FILE=$dir/data.bin RESULT_FILE=$dir/result.bin
    OMP_NUM_THREADS=1 srun -N 1 -n 4 --ntasks-per-node=4 -c 32 --cpu-bind=cores --gpus-per-task=1 \
        python -u $SUPERLU_PYTHON_LIB_PATH/pddrive_worker.py -c 2 -r 2 -d 1 -s 0 -q 4 -m 1 -p 1 -i 0 -b 0 -t 0 -n 0 \
        > worker.log 2>&1 &
    local wpid=$!
    # objective 4, read from stdin; the driver assembles K and its derivatives with OpenMP
    printf "4\n" | OMP_NUM_THREADS=32 GP_NS=10000 GP_OPTIMIZERS=gradient GP_REPLAY_POINTS=2 \
        python -u $DEMO/model_comparison_updated_superlu.py > driver.log 2>&1 &
    watch_driver $! $wpid
    local status=$?
    # a worker in the middle of an operation overwrites the command when it finishes, so repeat the terminate
    for ((i = 0; i < 60; ++i)); do
        kill -0 $wpid 2>/dev/null || break
        python -c "from pdbridge import *; superlu_terminate()" 2>/dev/null; sleep 5
    done
    kill $wpid 2>/dev/null; wait $wpid
    return $status
}

failed=0
for t in $TESTS; do
    case $t in
        h2) ( run_h2 ) || failed=1 ;;
        wendland) ( run_wendland ) || failed=1 ;;
        *) echo "unknown test $t" >&2; failed=1; continue ;;
    esac
    # the fit at the end of the training
    echo "  $(grep 'test metrics at history entry' $RUN_DIR/$t/driver.log | tail -1)"
    echo "  $(grep -E 'Modeling Iterations George .*Gradient: +\[[0-9]' $RUN_DIR/$t/driver.log)"
done
echo "done $(date +%T): $([ $failed = 0 ] && echo 'all tests finished' || echo 'some tests failed, see the logs')"
exit $failed
