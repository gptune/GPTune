#!/bin/bash
# Tests of GPTune, run by .github/workflows/test.yml.  They also run by hand
# from the top directory of an installed GPTune:
#
#   ./.ci_tests.sh                 run every test, print a summary
#   ./.ci_tests.sh list            list the tests with their numbers and groups
#   ./.ci_tests.sh 7               run test 7           (also: TEST_NUMBER=7)
#   ./.ci_tests.sh "3 10-12"       run a selection
#   ./.ci_tests.sh "demo rci"      run groups (./.ci_tests.sh list shows them)
#
# A test is a command run in an example directory.  It passes when the command
# exits with status 0 within CI_TIMEOUT seconds and its output contains the
# pattern of the test.  A test that needs something this installation does not
# have (MPI, SuperLU_DIST, ButterflyPACK) reports SKIP.  The output of test N is
# kept in ci_logs/N.log, and the end of it is printed when the test fails.  The
# exit status is 0 only if no test failed.
#
# Each test starts from an empty history database and a .gptune/meta.json that
# describes this machine as one node with CI_CORES cores.  The meta.json and
# the gptune.db/*.json files of the example directory are set aside during the
# test and put back after it.
#
# Environment:
#   GPTUNE_LITE_MODE  if set, GPTune runs without MPI and the tests that spawn
#                     MPI processes are skipped
#   CI_MPIRUN         MPI launcher (default "mpirun --oversubscribe
#                     --allow-run-as-root")
#   CI_CORES          cores of the machine written to the .gptune/meta.json of
#                     each example (default 4, a GitHub runner)
#   CI_TIMEOUT        seconds allowed per test (default 1800)
#   CI_PYTHON         Python interpreter (default python3)

export ROOT_DIR="$PWD"
. "$ROOT_DIR/.ci_common.sh"

# One OpenMP thread per process: the tests oversubscribe the runner with MPI
# processes, and BLAS threads on top of them only slow the runs down.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

DEMO=examples/GPTune-Demo
MO=examples/GPTune-Demo-MO
QR=examples/Scalapack-PDGEQRF
QR_RCI=examples/Scalapack-PDGEQRF_RCI

# $PY runs a tuning driver: plain Python in the lite mode, and one MPI process
# (which spawns the workers of the modeling and search phases) otherwise.

# ---------------------------------------------------------------------------
# Tuning of the analytical demo function.  Every driver prints the best
# parameters and objective found ("Oopt").
# (The tuner cGP is not run: with NumPy 2 it assigns a sequence to an array
# element.)
# ---------------------------------------------------------------------------
ci_group demo
add_test -   $DEMO "Oopt" $PY demo.py -optimization GPTune -ntask 2 -nrun 10
add_test -   $DEMO "Oopt" $PY demo.py -optimization opentuner -ntask 1 -nrun 10
add_test -   $DEMO "Oopt" $PY demo.py -optimization hpbandster -ntask 1 -nrun 10
# a coarse performance model as an extra feature of the surrogate
add_test -   $DEMO "Oopt" $PY demo_perf_model.py -ntask 1 -nrun 10 -perfmodel 1 -plot 0
# Wasserstein GP kernel
add_test -   $DEMO "Oopt" $PY demo_wgp.py -optimization GPTune -ntask 1 -nrun 10

# ---------------------------------------------------------------------------
# Multi-fidelity tuning with GPTuneBand (multi-armed bandit with the LCM model).
# ---------------------------------------------------------------------------
ci_group band
add_test mpi $DEMO "Oopt" $PY demo_MB.py -ntask 1 -Nloop 1 -optimization GPTuneBand -restart 1 -plot 0 -expid 0

# ---------------------------------------------------------------------------
# Distributed-memory parallel modeling and search: lcm.py and search.py are
# spawned with MPI.
# ---------------------------------------------------------------------------
ci_group parallel
add_test mpi $DEMO "time_model" $PY demo_parallelperformance.py -ntask 2 -nrun 10 -distparallel 1

# ---------------------------------------------------------------------------
# Multi-objective tuning with PyGMO in the search phase: NSGA-II on the
# expected improvements, without and with constraints on the parameters and on
# the outputs, and PSO on the hypervolume improvement (UCB-HVI).
# ---------------------------------------------------------------------------
ci_group mo
add_test mpi,pygmo $MO "Oopts" $PY BNH_MO.py -nrun 12 -npilot 6
add_test mpi,pygmo $MO "Oopts" $PY OSY_MO.py -nrun 12 -npilot 6
add_test mpi,pygmo $MO "Oopts" $PY TNK_MO_constraint.py -nrun 12 -npilot 6
add_test mpi,pygmo $MO "Oopts" $PY OSY_MO_constraint.py -nrun 12 -npilot 6 -constraint_mode 5

# ---------------------------------------------------------------------------
# Tuning of ScaLAPACK's PDGEQRF: the driver pdqrdriver is spawned with MPI by
# GPTune (scalapack), or launched by a shell script that asks GPTune for the
# next sample through the history database, the reverse communication
# interface (rci).
# ---------------------------------------------------------------------------
ci_group scalapack
add_test mpi $QR "Oopt" $PY scalapack_MLA.py -mmax 1000 -nmax 1000 -nprocmin_pernode 1 -ntask 2 -nrun 10 -jobid 0 -tla_I 0 -tla_II 0
ci_group rci
add_test mpi $QR_RCI "Oopt" ModuleEnv=ci-x86_64-openmpi-gnu bash scalapack_MLA_RCI.sh -a 10 -b 2 -c 1000 -d 1000 -e 2

# ---------------------------------------------------------------------------
# Single-task GP models of george with external solvers, trained on 2000
# points of a 2D function and checked on held-out points (ci_gp_solvers.sh).
# The solvers run as MPI workers that the driver talks to through files.
# (george imports the Python interface of ButterflyPACK when it is loaded, so
# the SuperLU_DIST cases need it too.)
# ---------------------------------------------------------------------------
# sparse matrices factored by SuperLU_DIST: Wendland-tapered kernel (sparse
# covariance matrix) and the INLA/SPDE model (sparse precision matrix), with
# L-BFGS on analytic and finite-difference gradients, MCMC and MALA
ci_group sparse
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh wendland gradient
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh wendland "'finite difference'"
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh wendland mala
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh inla gradient
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh inla mcmc
add_test mpi,superlu,bpack $DEMO "PASS" bash ci_gp_solvers.sh inla-checks
# dense kernels compressed by ButterflyPACK: HODLR and H2
ci_group hmat
add_test mpi,bpack $DEMO "PASS" bash ci_gp_solvers.sh hodlr gradient
add_test mpi,bpack $DEMO "PASS" bash ci_gp_solvers.sh h2 gradient

ci_main "${1:-${TEST_NUMBER:-all}}"
