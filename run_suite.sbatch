#!/bin/bash
#SBATCH --job-name=jfa_suite
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the jfa_final_project directory}"
module load cuda/10.1
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

SUITE="${SUITE:-validate}"
CSV="results/${SUITE}_${SLURM_JOB_ID}.csv"
mkdir -p results images logs
printf '%s\n' 'suite,backend,N,sites,seed,threads,block,passes,compute_ms,total_ms,reference_ms,mismatches,invalid,hash' > "$CSV"

if [[ ! -x ./jfa_cuda || ! -x ./jfa_cpu ]]; then
    echo 'Executables missing. Run bash build.sh before submitting.' >&2
    exit 2
fi

echo "BEGIN_SUITE $SUITE JOB_ID=$SLURM_JOB_ID"
echo "Date=$(date -Is) Hostname=$(hostname)"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unknown}"
echo "Cpus_allowed_list=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
echo '--- gpu ---'
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo '--- cpu ---'
lscpu | grep -E 'Architecture:|Model name:|CPU\(s\):|Thread\(s\) per core:|Core\(s\) per socket:' || true
echo '--- tools ---'
nvcc --version | tail -4
g++ --version | head -1
echo '--- source fingerprints ---'
sha256sum jfa_cuda.cu jfa_cpu.cpp jfa_common.hpp

echo '--- warm-up: GPU and CPU ---'
./jfa_cuda 128 16 --seed 99 --block 256 --verify 0 >/dev/null
./jfa_cpu 128 16 --seed 99 --threads 1 --verify 0 >/dev/null

LAST_HASH=''
LAST_INVALID=''
LAST_MISMATCH=''
LAST_RECORD=''

record_run() {
    local suite_name="$1"; shift
    local output record tag backend n k seed threads block passes compute total exact mismatch invalid hash
    if ! output=$("$@" 2>&1); then
        printf '%s\n' "$output" >&2
        echo "FAILED_COMMAND: $*" >&2
        exit 3
    fi
    record=$(printf '%s\n' "$output" | grep '^RESULT,' | tail -1 || true)
    if [[ -z "$record" ]]; then
        echo "RESULT line missing from: $*" >&2
        printf '%s\n' "$output" >&2
        exit 3
    fi
    IFS=, read -r tag backend n k seed threads block passes compute total exact mismatch invalid hash <<< "$record"
    if [[ "$tag" != RESULT || -z "$hash" || "$invalid" != 0 ]]; then
        echo "Invalid output or missing labels: $record" >&2
        exit 3
    fi
    LAST_HASH="$hash"
    LAST_INVALID="$invalid"
    LAST_MISMATCH="$mismatch"
    LAST_RECORD="$record"
    printf '%s\n' "${suite_name},${record#RESULT,}" >> "$CSV"
    printf '%s\n' "${suite_name}: ${backend} N=${n} K=${k} seed=${seed} threads=${threads} block=${block} compute_ms=${compute} total_ms=${total} mismatch=${mismatch}"
}

run_cpu() {
    local case_name="$1" n="$2" k="$3" seed="$4" threads="$5" verify="$6"
    record_run "$case_name" ./jfa_cpu "$n" "$k" --seed "$seed" --threads "$threads" --verify "$verify"
}

run_gpu() {
    local case_name="$1" n="$2" k="$3" seed="$4" block="$5" verify="$6"
    record_run "$case_name" ./jfa_cuda "$n" "$k" --seed "$seed" --block "$block" --verify "$verify"
}

run_pair() {
    local case_name="$1" n="$2" k="$3" seed="$4" verify="$5"
    local cpu_hash cpu_mismatch
    run_cpu "$case_name" "$n" "$k" "$seed" 1 "$verify"
    cpu_hash="$LAST_HASH"; cpu_mismatch="$LAST_MISMATCH"
    run_gpu "$case_name" "$n" "$k" "$seed" 256 "$verify"
    if [[ "$cpu_hash" != "$LAST_HASH" || "$cpu_mismatch" != "$LAST_MISMATCH" ]]; then
        echo "CPU/GPU JFA outputs differ: N=$n K=$k seed=$seed" >&2
        exit 4
    fi
}

case "$SUITE" in
    validate)
        # Tiny, non-power-of-two, single-site, all-sites and boundary cases.
        while read -r n k seed; do
            [[ -z "$n" ]] && continue
            run_pair validate "$n" "$k" "$seed" 1
        done <<'CASES'
16 1 42
16 8 42
16 256 42
31 11 42
32 16 43
63 18 42
64 32 43
127 20 42
128 20 43
129 40 42
256 20 42
CASES
        record_run validate_image ./jfa_cuda 512 50 --seed 42 --block 256 --verify 1 --output images/voronoi_512_50_seed42.ppm
        if ./jfa_cpu 1 2 >/dev/null 2>&1; then echo 'Bad input accepted' >&2; exit 4; fi
        if ./jfa_cuda 32 0 >/dev/null 2>&1; then echo 'Bad input accepted' >&2; exit 4; fi
        ;;
    grid)
        for n in 256 512 1024 2048; do
            for seed in 42 43 44 45 46; do
                run_pair grid "$n" 128 "$seed" 0
            done
        done
        ;;
    sites)
        for k in 1 8 32 128 512; do
            for seed in 42 43 44 45 46; do
                run_pair sites 1024 "$k" "$seed" 0
            done
        done
        ;;
    blocks)
        for seed in 42 43 44 45 46; do
            baseline=''
            for block in 64 128 256 512; do
                run_gpu blocks 1024 128 "$seed" "$block" 0
                if [[ -z "$baseline" ]]; then baseline="$LAST_HASH";
                elif [[ "$baseline" != "$LAST_HASH" ]]; then
                    echo "GPU block-size correctness mismatch" >&2; exit 4
                fi
            done
        done
        ;;
    scaling)
        available="${SLURM_CPUS_PER_TASK:-1}"
        for n in 1024 2048; do
            for seed in 42 43 44 45 46; do
                baseline=''
                for threads in 1 2 4; do
                    if (( threads > available )); then continue; fi
                    run_cpu scaling "$n" 128 "$seed" "$threads" 0
                    if [[ -z "$baseline" ]]; then baseline="$LAST_HASH";
                    elif [[ "$baseline" != "$LAST_HASH" ]]; then
                        echo "OpenMP thread-count correctness mismatch" >&2; exit 4
                    fi
                done
            done
        done
        if (( available < 2 )); then
            echo "WARNING: scaling measured only one thread; request >=2 CPUs" >&2
        fi
        ;;
    accuracy)
        for spec in '256 20' '512 50' '1024 100' '2048 200'; do
            read -r n k <<< "$spec"
            for seed in 42 43 44 45 46 47 48 49 50 51; do
                run_pair accuracy "$n" "$k" "$seed" 1
            done
        done
        ;;
    repeat)
        for repetition in 1 2 3 4 5 6 7 8 9 10; do
            run_pair repeat 1024 128 42 0
        done
        ;;
    *) echo "Unknown SUITE=$SUITE" >&2; exit 2;;
esac

echo "SUITE_OK $SUITE ROWS=$(( $(wc -l < "$CSV")-1 )) FILE=$CSV"
