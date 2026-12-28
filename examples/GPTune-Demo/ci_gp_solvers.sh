#!/bin/bash
# Small trainings of the single-task Gaussian process models of george
# (model_class 'Model_George') with their external solvers, checked for
# accuracy.  Run by ../../.ci_tests.sh; by hand, from this directory:
#
#   bash ci_gp_solvers.sh <case> [optimizer]
#
# case       wendland     Wendland-tapered kernel: sparse covariance matrix,
#                         factored by SuperLU_DIST
#            inla         INLA/SPDE model: sparse precision matrix, factored
#                         by SuperLU_DIST
#            inla-checks  test_inla_lattice.py -superlu 1: log-determinant,
#                         likelihood, predictions, gradient and Fisher
#                         information of the INLA model next to their dense
#                         references (printed; only a crash fails this case)
#            hodlr        dense kernel compressed as HODLR by ButterflyPACK
#            h2           dense kernel compressed as H2 by ButterflyPACK
# optimizer  gradient (the default), "finite difference", mcmc or mala
#
# Each case starts the MPI workers of its solver in the background, runs the
# driver (model_comparison_updated_superlu.py or model_comparison_updated_bpack.py,
# which talk to the workers through the files CONTROL_FILE, DATA_FILE and
# RESULT_FILE), stops the workers, and passes if the driver exits with status 0
# and the RMSE of the trained model on the 1000 held-out points of the driver
# is at most the bound of the case.
#
# Environment:
#   SUPERLU_PYTHON_LIB_PATH  directory of pdbridge.py and pddrive_worker.py
#   BPACK_PYTHON_LIB_PATH    directory of dPy_BPACK_wrapper.py and dPy_BPACK_worker.py
#   CI_MPIRUN                MPI launcher (default "mpirun --oversubscribe --allow-run-as-root")
#   CI_PYTHON                Python interpreter (default python3)
#   CI_GP_N                  training points (default 2000)
#   CI_GP_RMSE_MAX           bound on the RMSE, replacing the one of the case
#   CI_GP_BPACK_RANGES       options of model_comparison_updated_bpack.py replacing the
#                            length-scale and noise-variance ranges of hodlr and h2
#   CI_GP_DIR                directory of the logs and results
#                            (default ./ci_gp/<case>_<optimizer>)

CASE=${1:?usage: ci_gp_solvers.sh wendland|inla|inla-checks|hodlr|h2 [optimizer]}
OPTIMIZER=${2:-gradient}
DEMO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${CI_PYTHON:-python3}
MPIRUN=${CI_MPIRUN:-mpirun --oversubscribe --allow-run-as-root}
N=${CI_GP_N:-2000}
DIR=${CI_GP_DIR:-$DEMO/ci_gp/${CASE}_${OPTIMIZER// /_}}

export PYTHONPATH=$SUPERLU_PYTHON_LIB_PATH:$BPACK_PYTHON_LIB_PATH:$PYTHONPATH
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
# one thread per process: the workers already oversubscribe a CI runner
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p "$DIR/.gptune" && cd "$DIR" || exit 1
# the drivers read the machine from .gptune/meta.json of the directory they run in
cp "$DEMO/.gptune/meta.json" .gptune/
export CONTROL_FILE=$DIR/control.txt DATA_FILE=$DIR/data.bin RESULT_FILE=$DIR/result.bin MAX_ID_FILE=10
rm -f "$CONTROL_FILE"* "$DATA_FILE"* "$RESULT_FILE"*

WORKER_PID=
stop_workers() {  # <python statement that tells the workers to exit>
    [ -n "$WORKER_PID" ] || return
    local i
    # a worker in the middle of an operation overwrites the command when it
    # finishes, so repeat it
    for ((i = 0; i < 10; i++)); do
        kill -0 "$WORKER_PID" 2> /dev/null || break
        "$PYTHON" -c "$1" > /dev/null 2>&1
        sleep 2
    done
    kill "$WORKER_PID" 2> /dev/null
    wait "$WORKER_PID" 2> /dev/null
    WORKER_PID=
}

# run_driver <command ...>: run the driver, with its output in driver.log; stop it
# if the workers exit first (it would wait for their answer forever)
run_driver() {
    "$@" > driver.log 2>&1 &
    local pid=$!
    while kill -0 $pid 2> /dev/null; do
        if ! kill -0 "$WORKER_PID" 2> /dev/null; then
            echo "the workers exited before the driver" >> driver.log
            kill $pid 2> /dev/null
            break
        fi
        sleep 2
    done
    wait $pid
}

superlu_workers() {
    : "${SUPERLU_PYTHON_LIB_PATH:?set SUPERLU_PYTHON_LIB_PATH}"
    # CPU factorization and solve, 2 x 2 process grid, METIS ordering
    export SUPERLU_LBS=GD SUPERLU_ACC_OFFLOAD=0 SUPERLU_ACC_SOLVE=0 GPU3DVERSION=0
    $MPIRUN -n 4 "$PYTHON" -u "$SUPERLU_PYTHON_LIB_PATH/pddrive_worker.py" \
        -c 2 -r 2 -d 1 -s 0 -q 4 -m 1 -p 1 -i 0 -b 0 -t 0 -n 0 > worker.log 2>&1 &
    WORKER_PID=$!
}

bpack_workers() {  # <processes> <worker options>
    : "${BPACK_PYTHON_LIB_PATH:?set BPACK_PYTHON_LIB_PATH}"
    local np=$1; shift
    $MPIRUN -n $np "$PYTHON" -u "$BPACK_PYTHON_LIB_PATH/dPy_BPACK_worker.py" -option "$@" > worker.log 2>&1 &
    WORKER_PID=$!
}

SUPERLU_STOP="from pdbridge import *; superlu_terminate()"
BPACK_STOP="from dPy_BPACK_wrapper import *; bpack_terminate()"

case "$CASE" in
    wendland|inla)
        # objective 4 of this driver (the 2D Schwefel function, scaled), read
        # from the standard input
        RMSE_MAX=${CI_GP_RMSE_MAX:-0.05}
        superlu_workers
        if [ "$CASE" = inla ]; then export GP_KERNEL=INLA GP_INLA_SHAPE=${CI_GP_INLA_SHAPE:-48}; fi
        export GP_NS=$N GP_OPTIMIZERS="$OPTIMIZER" GP_REPLAY_POINTS=2 GP_OUTPUT_DIR=$DIR
        run_driver bash -c "printf '4\n' | '$PYTHON' -u '$DEMO/model_comparison_updated_superlu.py'"
        STATUS=$?
        stop_workers "$SUPERLU_STOP"
        ;;
    inla-checks)
        RMSE_MAX=
        superlu_workers
        run_driver "$PYTHON" -u "$DEMO/test_inla_lattice.py" -superlu 1
        STATUS=$?
        stop_workers "$SUPERLU_STOP"
        ;;
    hodlr|h2)
        # objective 4 of this driver (sin(10 pi x1) + 4 x2^2), one length scale
        # per dimension
        RMSE_MAX=${CI_GP_RMSE_MAX:-0.01}
        # [minimum, maximum, initial] length scale and noise variance.  With the
        # GPTune defaults (initial length scale 1, noise variance down to 3e-7)
        # L-BFGS ends at a poor fit of this function (test RMSE above 1).
        # The floor of the noise variance keeps the kernel matrix numerically
        # positive definite: with 1e-6 the compressed factorization can report a
        # negative determinant and a wrong likelihood.
        BPACK_RANGES=${CI_GP_BPACK_RANGES:--lengthscale 0.01 2.7 0.1 -noisevariance 1e-5 1e-2 1e-4}
        if [ "$CASE" = hodlr ]; then
            FORMAT=1
            bpack_workers 2 --xyzsort 1 --format 1 --sym 1 --IR_HODLR 10 --tol_comp 1e-10 --jitter_factor 0 \
                --lrlevel 0 --reclr_leaf 5 --baca_batch 16 --nmin_leaf 128 --errsol 0 --verbosity 0 --knn 20
        else
            # the H2 cluster tree of 2D points needs 4^k processes
            FORMAT=7
            bpack_workers 4 --xyzsort 0 --format 7 --sym 1 --reduction_threshold 4 --tol_comp 1e-10 --h2_id_proxy 0 \
                --baca_batch 32 --h2_id_radius 2 --nmin_leaf 64 --errsol 0 --verbosity 0 --h2_unstructured 0
        fi
        run_driver "$PYTHON" -u "$DEMO/model_comparison_updated_bpack.py" -format $FORMAT -objtype 4 -NS $((N + 1)) \
            -isotropic 0 -bpack_scaled_geometry 0 -optimizer "$OPTIMIZER" $BPACK_RANGES
        STATUS=$?
        stop_workers "$BPACK_STOP"
        ;;
    *)
        echo "unknown case '$CASE'" >&2; exit 2 ;;
esac

if [ $STATUS -ne 0 ]; then
    echo "$CASE: the driver exited with status $STATUS; the end of $DIR/driver.log and worker.log:"
    tail -n 40 driver.log
    echo "--- worker.log"
    tail -n 20 worker.log
    exit 1
fi
if [ -z "$RMSE_MAX" ]; then
    grep -E '^check|relative|difference' driver.log | tail -n 40
    echo "$CASE: PASS"
    exit 0
fi

# the fit at the end of the training
LAST=$(grep 'test metrics at history entry' driver.log | tail -n 1)
echo "$LAST"
RMSE=$(echo "$LAST" | sed -n 's/.*RMSE \([0-9.eE+-]*\),.*/\1/p')
if [ -z "$RMSE" ]; then
    echo "$CASE: no test metrics in $DIR/driver.log"
    tail -n 30 driver.log
    exit 1
fi
if "$PYTHON" -c "import sys; sys.exit(0 if float('$RMSE') <= float('$RMSE_MAX') else 1)"; then
    echo "$CASE ($OPTIMIZER, N=$N): RMSE $RMSE <= $RMSE_MAX: PASS"
else
    echo "$CASE ($OPTIMIZER, N=$N): RMSE $RMSE > $RMSE_MAX: FAIL"
    exit 1
fi
