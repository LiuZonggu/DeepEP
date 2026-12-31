#!/usr/bin/env bash
# Builds and runs on the CANN instruction simulator only; the executable checks runtime identity.
set -eo pipefail
d=$(cd "$(dirname "$0")" && pwd); o=${1:?supply an output directory}; mkdir -p "$o"
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/set_env.sh"
src=pack42_sim.cpp; options=()
case ${2:-} in --metadata-wqe) src=metadata_wqe_sim.cpp ;; --early-dispatch) src=early_dispatch_sim.cpp ;; --send-owner) src=send_owner_sim.cpp ;; --return-segments) src=return_segment_sim.cpp ;; --handoff) src=flow_sim.cpp;options=(--handoff) ;; --flow) src=flow_sim.cpp ;; "") ;; *) echo "expected --metadata-wqe, --early-dispatch, --flow, --handoff, --send-owner, --return-segments or no option" >&2;exit 2 ;; esac
a=$ASCEND_HOME_PATH; cc="$a/tools/bisheng_compiler/bin/bisheng"; model="$a/tools/simulator/dav_3510/lib"
pkg=$(python3.11 -c 'import sysconfig;print(sysconfig.get_path("purelib")+"/deep_ep")')
sdk=${SHMEM_ROOT:-$pkg/_kernel_src/shmem}
pi=()
if [[ -f "$sdk/deepep-sdk.json" ]]; then
    onchip=$(python3.11 -c 'import json,sys;print(int(json.load(open(sys.argv[1]))["build"]["hns_1825_pi_on_chip"]))' "$sdk/deepep-sdk.json")
    pi+=("-DACLSHMEMI_HNS_1825_PI_ON_CHIP=$onchip")
fi
o=$(cd "$o" && pwd); cd "$o"
"$cc" -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false --cce-auto-sync=off -ffp-contract=off \
    -I"$a/$(uname -m)-linux/asc/include" -I"$a/include" -I"$a/pkg_inc" -I"$a/compiler/tikcpp/tikcfw" -I"$a/compiler/tikcpp/tikcfw/impl" \
    -I"$a/compiler/tikcpp/tikcfw/interface" -I"$a/include/experiment/runtime" -I"$a/pkg_inc/runtime" -DASCENDC_API_VERSION=2100 \
    -I"$sdk/include" -I"$sdk/src" -I"$sdk/src/device" -I"$sdk/src/device_simt" -DACLSHMEMI_RDMA_K_BACKEND_HNS_1825=1 \
    "${pi[@]}" -c "$d/$src" -o verify.o
"$cc" --cce-fatobj-link verify.o -Wl,--no-as-needed -L"$model" -lruntime_camodel -lnpu_drv_camodel \
    -L"$a/lib64" -lascendcl -lruntime -lstdc++ -ldl -o verify
LD_LIBRARY_PATH="$model:$a/lib64:${LD_LIBRARY_PATH:-}" ./verify "${options[@]}"
