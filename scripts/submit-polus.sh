#!/usr/bin/env bash
set -euo pipefail
mode=${1:-smoke}
case "$mode" in
    smoke) slots=6 ;;
    qa) slots=6 ;;
    *) printf '%s\n' 'Usage: bash scripts/submit-polus.sh smoke|qa' >&2; exit 2 ;;
esac
root=$(pwd -P)
qa_python=${WAVE_QA_PYTHON:-/polusfs/modules/anaconda/anaconda-3/bin/python3}
if [[ ! -f "$root/src/main.cpp" || ! -f "$root/scripts/polus-job.sh" ]]; then
    printf '%s\n' 'Run from the project root on Polus.' >&2
    exit 2
fi
if ! command -v bsub >/dev/null 2>&1; then
    printf '%s\n' 'bsub is unavailable; no job submitted.' >&2
    exit 2
fi
mkdir -p "$root/logs"
stamp=$(date +%Y%m%d-%H%M%S)-$$
printf 'Submitting %s: slots=%s walltime=00:10 resource=rusage[mem=1024] span=1 host\n' "$mode" "$slots"
bsub -q short -J "wave-$mode" -W 00:10 -n "$slots" \
    -R 'span[hosts=1] rusage[mem=1024]' \
    -oo "$root/logs/$mode-$stamp.%J.out" \
    -eo "$root/logs/$mode-$stamp.%J.err" \
    bash -l "$root/scripts/polus-job.sh" "$mode" "$root" "$qa_python"
