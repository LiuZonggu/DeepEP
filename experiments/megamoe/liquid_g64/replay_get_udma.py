"""Replay two real UDMA input waves for each 16-rank slice of saved EP64 routes."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from reference_clock import snap_cycles_per_us
from routes import P, physical_ids
from runtime import H, Shape


def run(args):
    me = dist.get_rank()
    if dist.get_world_size() != 16 or int(os.environ["LOCAL_RANK"]) != me:
        raise ValueError("Requires 16 local peers")
    torch.npu.set_device(me)
    dev = torch.device("npu", me)
    st = torch.npu.current_stream().npu_stream
    lib = C.CDLL(str(args.library.resolve(strict=True)))
    u, p = C.c_uint32, C.c_void_p
    lib.local_qp_open.argtypes = [u, p, C.c_uint64, C.POINTER(C.c_uint64), C.POINTER(C.c_int)]
    lib.g64_uid.argtypes = [p]
    lib.g64_gateway_close.argtypes = [C.c_uint64]
    lib.g64_local_get_replay.argtypes = [p] * 5 + [Shape, C.c_bool]
    lib.g64_local_get_replay.restype = None
    lib.spot_clock_sleep_until.argtypes = [C.c_uint64] * 4
    acl = C.CDLL("libascendcl.so")
    acl.aclrtMemcpy.argtypes = [p, C.c_size_t, p, C.c_size_t, C.c_int]
    acl.aclrtMemset.argtypes = [p, C.c_size_t, C.c_int, C.c_size_t]

    def check(rc):
        if rc:
            raise RuntimeError(f"rank {me}: ACL/SHMEM error {rc}")

    cap = 512
    # Geometry of just the registered input window, ending before the return region.
    fields = (C.c_uint64 * 3)()
    lib.g64_get_window.argtypes = [Shape, C.POINTER(C.c_uint64)]
    lib.g64_get_window.restype = None
    lib.g64_get_window(Shape(64, me, cap, cap, 28, 15, 1, 4, 27), fields)
    publish, host_inputs, inputs = fields
    stride = host_inputs - publish
    size = inputs + 64 * stride
    uid = C.create_string_buffer(lib.g64_uid_bytes())
    if me == 0:
        check(lib.g64_uid(uid))
    obj = [uid.raw if me == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    uid.raw = obj[0]
    base = C.c_uint64()
    layers = (C.c_int * 16)()
    check(lib.local_qp_open(me, uid, size, C.byref(base), layers))
    try:
        tmp = torch.empty(64 * cap * 4 + 512 + 64 * 2 * (cap // 32) * 4, dtype=torch.uint8, device=dev)
        stamps = torch.empty((56, 4), dtype=torch.int64, device=dev)
        clock = torch.empty(2, dtype=torch.int64, device=dev)

        def tick():
            check(lib.spot_clock_sleep_until(0, clock.data_ptr(), 0, st))
            return int(clock.cpu()[1])

        tick()
        c0 = tick()
        t0 = time.monotonic_ns()
        time.sleep(0.025)
        t1 = time.monotonic_ns()
        hz = snap_cycles_per_us((tick() - c0) / ((t1 - t0) / 1000))
        if hz not in (50, 1000):
            raise ValueError(f"Unsupported device clock {hz}")
        labels = np.arange(cap, dtype=np.uint32)[:, None] << 10 | np.arange(H // 4, dtype=np.uint32)[None, :]
        fetched = np.empty((cap, H // 4), np.uint32)
        results = []
        for bs in (448, 512):
            for load in ("balanced", "p99"):
                ids = physical_ids(np.load(args.routes / f"bs{bs}-{load}" / "routes.npy", allow_pickle=False))
                ids_device = torch.from_numpy(ids).to(dev)
                owners = ids // P
                for host in args.hosts:
                    rank = 16 * host + me
                    shape = Shape(64, rank, bs, cap, 28, 15, 1, 4, 27)
                    for h in range(4):
                        source = 16 * h + me
                        src_rows = labels[:bs] | (np.uint32(source) << 20)
                        if h == host:
                            data = src_rows
                            offset = publish
                        else:
                            hit = owners[source] // 16 == host
                            early = (hit & (ids[source] % P == 0)).any(1)
                            live = hit.any(1)
                            order = np.r_[np.flatnonzero(early), np.flatnonzero(live & ~early)]
                            data = src_rows[order]
                            offset = host_inputs + h * stride
                        if data.size:
                            check(
                                acl.aclrtMemcpy(
                                    base.value + offset, data.nbytes, data.ctypes.data, data.nbytes, 1
                                )
                            )
                    torch.npu.synchronize()
                    dist.barrier()
                    samples = {"scan": [], "masks": []}
                    for rep in range(args.pairs + 1):
                        for mode in (rep % 2, 1 - rep % 2):
                            if not rep:
                                check(acl.aclrtMemset(base.value + inputs, 64 * stride, 165, 64 * stride))
                            dist.barrier()
                            lib.g64_local_get_replay(
                                st,
                                base.value,
                                tmp.data_ptr(),
                                ids_device.data_ptr(),
                                stamps.data_ptr(),
                                shape,
                                bool(mode),
                            )
                            torch.npu.synchronize()
                            marks = stamps.cpu().numpy()
                            active = [v for v in range(16) if v != me]
                            elapsed = float(marks[active, 2].max() - marks[:, 0].min()) / hz
                            if not rep:
                                for source in range(64):
                                    slot = source % 16 * 4 + source // 16
                                    view = fetched[:bs]
                                    check(
                                        acl.aclrtMemcpy(
                                            view.ctypes.data,
                                            view.nbytes,
                                            base.value + inputs + slot * stride,
                                            view.nbytes,
                                            2,
                                        )
                                    )
                                    live = (owners[source] == rank).any(axis=1) & (source % 16 != me)
                                    words = labels[:bs] | (np.uint32(source) << 20)
                                    if not np.array_equal(view[live], words[live]) or np.any(
                                        view[~live] != 0xA5A5A5A5
                                    ):
                                        raise ValueError(
                                            f"Incorrect payload: {bs} {load} host={host} rank={rank} source={source} masks={mode}"
                                        )
                            else:
                                samples[("scan", "masks")[mode]].append(elapsed)
                    per = [None] * 16
                    dist.all_gather_object(per, samples)
                    if me == 0:
                        row = dict(
                            bs=bs,
                            load=load,
                            host=host,
                            rank_samples_us=per,
                            max_rank_us={k: np.max([p[k] for p in per], axis=0).tolist() for k in samples},
                        )
                        results.append(row)
                        (args.out / "results.json").write_text(json.dumps(results, indent=2))
                        print(
                            bs,
                            load,
                            host,
                            {k: np.median(v) for k, v in row["max_rank_us"].items()},
                            flush=True,
                        )
    finally:
        dist.barrier()
        check(lib.g64_gateway_close(base.value))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hosts", type=int, nargs="+", choices=range(4), default=list(range(4)))
    p.add_argument("--pairs", type=int, default=6)
    a = p.parse_args()
    if a.pairs < 1:
        p.error("--pairs must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("gloo")
    try:
        run(a)
    finally:
        dist.destroy_process_group()
