#!/usr/bin/env bash
# The same profile and output root must be used on all four EP64 hosts.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
profile=${1:?select baseline, frame, decode, weights, direct, get, compact, priority, overlap, tail, all or suite}
out=${2:?supply a new output root}; shift 2
if [[ "${NNODES:-4}" != 4 ]]; then echo "These gateway A/B profiles require four hosts" >&2;exit 2; fi
: "${NODE_RANK:?0..3}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
export NNODES=4
run_profile(){
    local name=$1;shift
    export G64_WEIGHT_FRAME=0 G64_SPLIT_DECODE=0 G64_DIRECT_RETURN=0 G64_INPUT_MODE=dense G64_RETURN_OVERLAP=0
    case "$name" in
        baseline) ;;
        frame) export G64_WEIGHT_FRAME=1 ;;
        decode) export G64_SPLIT_DECODE=1 ;;
        weights) export G64_WEIGHT_FRAME=1 G64_SPLIT_DECODE=1 ;;
        direct) export G64_DIRECT_RETURN=1 ;;
        get|compact|priority|overlap) export G64_INPUT_MODE="$name" ;;
        tail) export G64_RETURN_OVERLAP=1 ;;
        all) export G64_WEIGHT_FRAME=1 G64_SPLIT_DECODE=1 G64_DIRECT_RETURN=1 G64_INPUT_MODE=overlap G64_RETURN_OVERLAP=1 ;;
        *) echo "Unknown profile: $name" >&2;return 2 ;;
    esac
    bash "$d/run_all.sh" "$out/$name" --ab "$@"
}
if [[ "$profile" == suite ]]; then
    for p in baseline frame decode weights direct get compact priority overlap tail all; do run_profile "$p" "$@"; done
else
    run_profile "$profile" "$@"
fi

