#!/usr/bin/env bash
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd)
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
sdk_lib=${SHMEM_ROOT:+$SHMEM_ROOT/lib}
if [[ -z $sdk_lib ]]; then
    sdk_lib=$(python3.11 -c 'import sysconfig;from pathlib import Path;print(Path(sysconfig.get_path("purelib"))/"deep_ep/.libs")')
fi
export LD_LIBRARY_PATH="$sdk_lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-47300-47399}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-47500-47599}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
out=${1:?supply a new result directory}; shift; mkdir -p "$out"
if [[ -e "$out/results.json" ]]; then echo "Result directory already used: $out" >&2; exit 2; fi
if [[ ${NNODES:-1} == 4 ]]; then
    # Independent snapshots, taken outside device timing. Keep output even if SMI is unavailable.
    snapshot(){ npu-smi info >"$out/npu-${NODE_RANK:?}-$1.log" 2>&1 || true; }
    snapshot before
    trap 'snapshot after' EXIT
fi
# Build on each host; do not race on a shared filesystem.
build="$out/build-${NODE_RANK:-0}"; bash "$d/build.sh" "$build" >"$out/build-${NODE_RANK:-0}.log" 2>&1
launch=(--standalone --nproc-per-node=16)
if [[ ${NNODES:-1} != 1 ]]; then
    launch=(--nnodes="$NNODES" --node-rank="${NODE_RANK:?}" --nproc-per-node=16 --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:?}")
fi
torchrun "${launch[@]}" "$d/run.py" --library "$build/libliquid_g64.so" --out "$out" "$@" 2>&1 | tee "$out/console-${NODE_RANK:-0}.log"
