# Helpers of .ci_tests.sh (sourced, not run): the test table, the selection of
# tests by number or group, and the runner.
#
# A test is declared by
#
#   add_test <needs> <directory> <pattern> <command ...>
#
#   needs      what the test requires besides GPTune itself, as a
#              comma-separated list, or "-" for nothing:
#                mpi      an MPI launcher and no GPTUNE_LITE_MODE
#                pygmo    the Python module pygmo
#                superlu  the Python interface of SuperLU_DIST (pdbridge), in
#                         the directory SUPERLU_PYTHON_LIB_PATH
#                bpack    the Python interface of ButterflyPACK, in the
#                         directory BPACK_PYTHON_LIB_PATH
#              A test whose needs are not met reports SKIP.
#   directory  where the command runs, relative to the top directory.  Its
#              .gptune/meta.json is written for this machine and its
#              gptune.db/*.json files (results of earlier runs) are set aside
#              during the test, so that every test starts without a history
#              database, and both are put back after it.
#   pattern    an extended regular expression the output must contain ("" for
#              none), on top of the exit status 0.
#   command    the command line.  $PY and $MPIRUN are set below.
#
# ci_group <name> starts a group: the tests declared after it belong to it.

CI_PYTHON="${CI_PYTHON:-python3}"
CI_MPIRUN="${CI_MPIRUN:-mpirun --oversubscribe --allow-run-as-root}"
CI_CORES="${CI_CORES:-4}"
CI_TIMEOUT="${CI_TIMEOUT:-1800}"
CI_LOG_DIR="${CI_LOG_DIR:-$ROOT_DIR/ci_logs}"

export PYTHONWARNINGS=ignore
export PYTHONUNBUFFERED=1             # a log shows how far a test got
export MPLBACKEND=Agg                 # no display on a CI runner
export CI_PYTHON CI_MPIRUN            # read by examples/GPTune-Demo/ci_gp_solvers.sh
# Open MPI in a container: the single-copy mechanism of its shared-memory
# transport is not permitted there.
export OMPI_MCA_btl_vader_single_copy_mechanism=none
# The tuner and the processes it spawns talk through Open MPI's TCP transport.
# The tests run on one node: keep it on the loopback interface, as with the
# other interfaces of a CI runner or a workstation (docker0, ...) the
# processes may not reach each other and the tuner hangs.
if [ -z "${OMPI_MCA_btl_tcp_if_include:-}" ] && [ -z "${OMPI_MCA_btl_tcp_if_exclude:-}" ]; then
    export OMPI_MCA_btl_tcp_if_include=lo
fi

MPIRUN="$CI_MPIRUN"
if [ -n "$GPTUNE_LITE_MODE" ]; then
    PY="$CI_PYTHON"
else
    PY="$CI_MPIRUN -n 1 $CI_PYTHON"
fi

T_GROUP=(); T_NEEDS=(); T_DIR=(); T_PAT=(); T_CMD=()
_ci_group=none

ci_group() { _ci_group="$1"; }

add_test() {
    T_GROUP+=("$_ci_group"); T_NEEDS+=("$1"); T_DIR+=("$2"); T_PAT+=("$3")
    shift 3
    T_CMD+=("$*")
}

# ci_have <need>: 0 if this installation has it.  The answers are cached.
declare -A _ci_have
ci_have() {
    local need="$1" ok=1
    if [ -z "${_ci_have[$need]}" ]; then
        case "$need" in
            mpi)     [ -z "$GPTUNE_LITE_MODE" ] && command -v "${CI_MPIRUN%% *}" > /dev/null 2>&1 && ok=0 ;;
            pygmo)   "$CI_PYTHON" -c "import pygmo" > /dev/null 2>&1 && ok=0 ;;
            superlu) [ -r "$SUPERLU_PYTHON_LIB_PATH/pdbridge.py" ] && ok=0 ;;
            bpack)   [ -r "$BPACK_PYTHON_LIB_PATH/dPy_BPACK_wrapper.py" ] && ok=0 ;;
            *)       echo "ci_have: unknown need '$need'" >&2 ;;
        esac
        _ci_have[$need]=$ok
    fi
    return "${_ci_have[$need]}"
}

# ci_missing <needs>: prints the first need that is not met (nothing if all are)
ci_missing() {
    local need
    [ "$1" = "-" ] && return
    for need in ${1//,/ }; do
        if ! ci_have "$need"; then echo "$need"; return; fi
    done
}

# ci_meta <directory>: describe this machine in <directory>/.gptune/meta.json,
# keeping the name of the tuning problem, and start from an empty history
# database.  The meta.json and the database files that were there are set aside
# in <directory>/.gptune/ci_saved; ci_restore puts them back after the test.
ci_meta() {
    local f
    ci_restore "$1"                       # left by an interrupted run
    mkdir -p "$1/.gptune/ci_saved" || return 1
    if [ -f "$1/.gptune/meta.json" ]; then
        cp -p "$1/.gptune/meta.json" "$1/.gptune/ci_saved/meta.json" || return 1
    fi
    for f in "$1"/gptune.db/*.json; do
        if [ -f "$f" ]; then mv "$f" "$1/.gptune/ci_saved/db.$(basename "$f")" || return 1; fi
    done
    "$CI_PYTHON" - "$1" "$CI_CORES" <<'EOF'
import json, os, sys
directory, cores = sys.argv[1], int(sys.argv[2])
path = os.path.join(directory, '.gptune', 'meta.json')
name = os.path.basename(os.path.abspath(directory))
if os.path.exists(path):
    try:
        name = json.load(open(path)).get('tuning_problem_name', name)
    except ValueError:
        pass
machine = {'ci': {'x86_64': {'nodes': 1, 'cores': cores}}}
meta = {
    'tuning_problem_name': name,
    'machine_configuration': {'machine_name': 'ci', 'x86_64': {'nodes': 1, 'cores': cores}},
    'software_configuration': {},
    'loadable_machine_configurations': machine,
    'loadable_software_configurations': {},
}
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(meta, open(path, 'w'), indent=2)
EOF
}

# ci_restore <directory>: remove the meta.json and the history database of the
# test, and put back what ci_meta set aside.
ci_restore() {
    local saved="$1/.gptune/ci_saved" f b
    [ -d "$saved" ] || return 0
    rm -f "$1"/gptune.db/*.json "$1/.gptune/meta.json"
    for f in "$saved"/db.*.json; do
        if [ -f "$f" ]; then
            b=$(basename "$f")
            mkdir -p "$1/gptune.db" && mv "$f" "$1/gptune.db/${b#db.}"
        fi
    done
    if [ -f "$saved/meta.json" ]; then mv "$saved/meta.json" "$1/.gptune/meta.json"; fi
    rmdir "$saved"
}

# ci_select <words>: the numbers (from 1) of the tests named by the words:
# "all", a number, a range "a-b" or a group name.
ci_select() {
    local word i n=${#T_CMD[@]} found
    for word in $1; do
        case "$word" in
            all) seq 1 "$n" ;;
            *[!0-9-]*|-*|*-|"")
                found=0
                for ((i = 0; i < n; i++)); do
                    if [ "${T_GROUP[$i]}" = "$word" ]; then echo $((i + 1)); found=1; fi
                done
                [ $found = 1 ] || { echo "No test group '$word' (./.ci_tests.sh list)" >&2; return 1; } ;;
            *-*) seq "${word%-*}" "${word#*-}" ;;
            *)   echo "$word" ;;
        esac
    done
}

ci_list() {
    local i
    for ((i = 0; i < ${#T_CMD[@]}; i++)); do
        printf '%3d  %-10s %-14s %s: %s\n' $((i + 1)) "${T_GROUP[$i]}" "needs ${T_NEEDS[$i]}" "${T_DIR[$i]}" "${T_CMD[$i]}"
    done
}

# The process ids of the descendants of a process.
ci_descendants() {
    local p
    for p in $(pgrep -P "$1" 2>/dev/null); do
        echo "$p"
        ci_descendants "$p"
    done
}

# ci_run_limited <seconds> <command line>: runs the command line and returns
# its exit status.  At the time limit every Python process of the test prints
# the stack of each of its threads, which shows where a tuner or one of its
# MPI workers hangs; then the processes of the test are killed and the status
# is 124.  (The stacks are printed on SIGUSR1 by Python's faulthandler, which
# the sitecustomize module written by ci_main registers in every process.)
ci_run_limited() {
    local limit=$1 cmd=$2 pid p procs t0=$SECONDS
    PYTHONPATH="$CI_LOG_DIR/site${PYTHONPATH:+:$PYTHONPATH}" bash -c "$cmd" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if [ $((SECONDS - t0)) -ge "$limit" ]; then
            procs="$pid $(ci_descendants "$pid")"
            echo "ci: time limit of $limit s reached; the Python processes of the test and their stacks:"
            for p in $procs; do
                case "$(ps -o comm= -p "$p" 2>/dev/null)" in
                    *python*)
                        echo "ci: process $(ps -o pid=,args= -p "$p" 2>/dev/null)"
                        kill -USR1 "$p" 2>/dev/null
                        sleep 1 ;;
                esac
            done
            for p in $procs; do kill -KILL "$p" 2>/dev/null; done
            wait "$pid" 2>/dev/null
            return 124
        fi
        sleep 1
    done
    wait "$pid"
}

ci_main() {
    local numbers k i log status missing t0 dt npass=0 nfail=0 nskip=0 failed=""
    if [ "$1" = "list" ]; then ci_list; return 0; fi
    numbers=$(ci_select "$1") || exit 2
    mkdir -p "$CI_LOG_DIR/site"
    printf 'import faulthandler, signal\nfaulthandler.register(signal.SIGUSR1, all_threads=True)\n' > "$CI_LOG_DIR/site/sitecustomize.py"
    for k in $numbers; do
        i=$((k - 1))
        if [ "$i" -lt 0 ] || [ "$i" -ge ${#T_CMD[@]} ]; then
            echo "No test $k (there are ${#T_CMD[@]})" >&2; exit 2
        fi
        log="$CI_LOG_DIR/$k.log"
        missing=$(ci_missing "${T_NEEDS[$i]}")
        if [ -n "$missing" ]; then
            printf 'SKIP %3d  %-10s (needs %s)  %s\n' "$k" "${T_GROUP[$i]}" "$missing" "${T_CMD[$i]}"
            nskip=$((nskip + 1))
            continue
        fi
        printf 'RUN  %3d  %-10s %s: %s\n' "$k" "${T_GROUP[$i]}" "${T_DIR[$i]}" "${T_CMD[$i]}"
        t0=$SECONDS
        (
            cd "$ROOT_DIR/${T_DIR[$i]}" || exit 97
            ci_meta . || exit 98
            ci_run_limited "$CI_TIMEOUT" "${T_CMD[$i]}"
        ) > "$log" 2>&1
        status=$?
        ci_restore "$ROOT_DIR/${T_DIR[$i]}"
        dt=$((SECONDS - t0))
        if [ $status -eq 0 ] && [ -n "${T_PAT[$i]}" ] && ! grep -Eq -- "${T_PAT[$i]}" "$log"; then
            status=96
            echo "ci: the output does not contain the pattern '${T_PAT[$i]}'" >> "$log"
        fi
        if [ $status -eq 0 ]; then
            printf 'PASS %3d  (%d s)\n' "$k" "$dt"
            npass=$((npass + 1))
        else
            [ $status -eq 124 ] && echo "ci: timed out after $CI_TIMEOUT s" >> "$log"
            printf 'FAIL %3d  (%d s, exit status %d): the end of %s follows\n' "$k" "$dt" "$status" "$log"
            tail -n 60 "$log" | sed 's/^/    | /'
            nfail=$((nfail + 1))
            failed="$failed $k"
        fi
    done
    echo "----------------------------------------------------------------"
    echo "passed $npass, failed $nfail, skipped $nskip"
    [ $nfail -eq 0 ] || { echo "failed tests:$failed"; return 1; }
    return 0
}
