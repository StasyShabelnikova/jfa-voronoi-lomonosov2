#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results images
command -v sbatch >/dev/null || { echo 'Load slurm module first: module load slurm'; exit 2; }
[[ -x ./jfa_cuda && -x ./jfa_cpu ]] || { echo 'First run: bash build.sh'; exit 2; }

previous=''
for suite in validate grid sites blocks scaling accuracy repeat; do
    args=( --parsable "--job-name=jfa_${suite}" "--export=ALL,SUITE=${suite}" )
    if [[ -n "$previous" ]]; then
        args+=( "--dependency=afterok:${previous}" )
    fi
    response=$(sbatch "${args[@]}" run_suite.sbatch)
    job_id="${response%%;*}"
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "Unexpected sbatch response: $response" >&2
        exit 3
    fi
    printf '%-12s job %s\n' "$suite" "$job_id"
    previous="$job_id"
done
printf '\nAll suites submitted sequentially (afterok dependencies).\n'
printf 'Track them with: squeue -u "$USER"\n'
printf 'After completion: grep -h "SUITE_OK" logs/jfa_*.out\n'
