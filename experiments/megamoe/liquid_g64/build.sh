#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
o=${1:?provide an absolute output directory}; mkdir -p "$o"
a=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
cc="$a/tools/bisheng_compiler/bin/bisheng"
inc="$a/$(uname -m)-linux/asc/include"
flags=(-O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false --cce-auto-sync=off -ffp-contract=off -I"$inc" -I"$a/include" -I"$a/pkg_inc" -I"$a/include/experiment/runtime" -I"$a/pkg_inc/runtime" -I"$a/compiler/tikcpp/tikcfw" -I"$a/compiler/tikcpp/tikcfw/impl" -I"$a/compiler/tikcpp/tikcfw/interface" -DASCENDC_API_VERSION=2100)
pkg=$(python3.11 -c 'import sysconfig;from pathlib import Path;print(Path(sysconfig.get_path("purelib"))/"deep_ep")')
sdk=${SHMEM_ROOT:-$pkg/_kernel_src/shmem}
libs=${SHMEM_ROOT:+$SHMEM_ROOT/lib}; libs=${libs:-$pkg/.libs}
shflags=(-I"$sdk/include" -I"$sdk/src" -I"$sdk/src/device" -I"$sdk/src/device_simt" -DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1)
g++ -std=c++17 -O2 "$d/test_gateway.cpp" -o "$o/test_gateway"
"$o/test_gateway"
if [[ -f "$sdk/deepep-sdk.json" ]]; then
    python3.11 -c 'import json,sys; b=json.load(open(sys.argv[1]))["build"];sys.exit(0 if b["rdma_backend"]=="HNS_1825" else "SHMEM_ROOT requires HNS_1825")' "$sdk/deepep-sdk.json"
    pi=$(python3.11 -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["build"]["hns_1825_pi_on_chip"]))' "$sdk/deepep-sdk.json")
    shflags+=("-DACLSHMEMI_HNS_1825_PI_ON_CHIP=$pi")
fi
if [[ ${G64_RETURN_OVERLAP:-0} == 1 ]]; then flags+=(-DG64_RETURN_OVERLAP=1); fi
src="$d/kernel.cpp"
if [[ ${2:-} == --early-dispatch-replay ]]; then src="$d/early_dispatch_sim.cpp"; flags+=(-DG64_HARDWARE_REPLAY); fi
if [[ ${2:-} == --get-plan-replay ]]; then src="$d/get_plan_replay.cpp"; fi
if [[ ${2:-} == --activation-replay ]]; then src="$d/activation_replay.cpp"; fi
if [[ ${2:-} == --combine-replay ]]; then src="$d/combine_replay.cpp"; fi
if [[ ${2:-} == --fold-replay ]]; then src="$d/fold_replay.cpp"; fi
extra=()
if [[ ${2:-} == --get-udma-replay || ${2:-} == --intra-replay || ${2:-} == --tail-replay || ${2:-} == --send-replay ]]; then
    src="$d/intra_replay.cpp"
    if [[ ${2:-} == --get-udma-replay ]]; then src="$d/get_udma_replay.cpp"; fi
    if [[ ${2:-} == --send-replay ]]; then src="$d/send_replay.cpp"; fi
    if [[ ${2:-} == --tail-replay ]]; then src="$d/tail_replay.cpp"; fi
    g++ -std=c++17 -O2 -fPIC -I"$a/include" -I"$sdk/include" -I"$sdk/src" -c "$d/intra_replay_host.cpp" -o "$o/intra_host.o"
    extra+=("$o/intra_host.o")
fi
"$cc" "${flags[@]}" "${shflags[@]}" -c "$src" -o "$o/kernel.o"
"$cc" "${flags[@]}" "${shflags[@]}" -c "$d/acceptance_kernels.cpp" -o "$o/cache.o"
g++ -std=c++17 -O2 -fPIC -I"$a/include" -c "$d/clock_mailbox.cpp" -o "$o/window.o"
g++ -std=c++17 -O2 -fPIC -I"$a/include" -I"$sdk/include" -I"$sdk/src" -c "$d/gateway_host.cpp" -o "$o/gateway.o"
"$cc" -shared --cce-fatobj-link "$o/kernel.o" "$o/cache.o" "$o/window.o" "$o/gateway.o" "${extra[@]}" -L"$libs" -Wl,-rpath,"$libs" -lshmem -L"$a/lib64" -lruntime -lascendcl -lhccl -lstdc++ -o "$o/libliquid_g64.so"
