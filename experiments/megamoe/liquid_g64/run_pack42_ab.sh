#!/usr/bin/env bash
# The same profile and output root must be used on all four EP64 hosts.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
profile=${1:?select baseline, frame, decode, weights, direct, get, compact, priority, overlap, tail, all, flow-safe, flow-early-dispatch, flow-net, flow-math, flow-full, send-immediate, send-deferred, send-suite, flow-suite or suite}
out=${2:?supply a new output root}; shift 2
if [[ "${NNODES:-4}" != 4 ]]; then echo "These gateway A/B profiles require four hosts" >&2;exit 2; fi
: "${NODE_RANK:?0..3}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}"
export NNODES=4
requested_defer=${G64_DEFER_SEND:-1}
run_profile(){
    local name=$1;shift
    export G64_WEIGHT_FRAME=0 G64_SPLIT_DECODE=0 G64_DIRECT_RETURN=0 G64_INPUT_MODE=dense G64_RETURN_OVERLAP=0 G64_PIPELINE=base
    export G64_DEFER_SEND=0 # historical profiles retain their original completion policy
    case "$name" in
        baseline) ;;
        frame) export G64_WEIGHT_FRAME=1 ;;
        decode) export G64_SPLIT_DECODE=1 ;;
        weights) export G64_WEIGHT_FRAME=1 G64_SPLIT_DECODE=1 ;;
        direct) export G64_DIRECT_RETURN=1 ;;
        get|compact|priority|overlap) export G64_INPUT_MODE="$name" ;;
        tail) export G64_RETURN_OVERLAP=1 ;;
        all|flow-net|flow-math|flow-early-dispatch|flow-full|flow-safe|send-immediate|send-deferred)
            export G64_WEIGHT_FRAME=1 G64_SPLIT_DECODE=1 G64_DIRECT_RETURN=1 G64_INPUT_MODE=overlap G64_RETURN_OVERLAP=1 G64_DEFER_SEND="$requested_defer"
            if [[ $name == flow-safe ]]; then
                export G64_PIPELINE=early-dispatch G64_NO_FLOW_MATH=1
            elif [[ $name == send-immediate || $name == send-deferred ]]; then
                export G64_PIPELINE=full
                if [[ $name == send-immediate ]]; then export G64_DEFER_SEND=0;else export G64_DEFER_SEND=1;fi
            elif [[ $name != all ]]; then export G64_PIPELINE=${name#flow-}; fi ;;
        *) echo "Unknown profile: $name" >&2;return 2 ;;
    esac
    bash "$d/run_all.sh" "$out/$name" --ab "$@"
}
if [[ "$profile" == send-suite ]]; then
    for p in send-immediate send-deferred; do run_profile "$p" "$@"; done
elif [[ "$profile" == flow-suite ]]; then
    for p in all flow-net flow-math flow-full; do run_profile "$p" "$@"; done
    if [[ $NODE_RANK == 0 ]]; then
        PYTHONPATH="$d${PYTHONPATH:+:$PYTHONPATH}" python3.11 -c \
            'import sys;from pathlib import Path;from optimization import write_flow_ab;write_flow_ab(Path(sys.argv[1]))' "$out"
    fi
elif [[ "$profile" == suite ]]; then
    for p in baseline frame decode weights direct get compact priority overlap tail all; do run_profile "$p" "$@"; done
else
    run_profile "$profile" "$@"
fi

