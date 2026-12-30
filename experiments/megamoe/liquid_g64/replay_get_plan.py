"""Check and time both EP64 input GET planners against saved routes on one NPU."""

import argparse
import ctypes as C
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

from reference_clock import snap_cycles_per_us
from routes import P, physical_ids
from runtime import Shape


CAP = 512
EMPTY = 0xA5A5A5A5


def expected_requests(physical, receiver):
    owner = physical // P
    host = receiver // 16
    in_host = owner // 16 == host
    early = ((physical % P == 0) & in_host).any(2)
    mine = (owner == receiver).any(2)
    live = in_host.any(2)
    out = np.full((64, 2, CAP + 1), EMPTY, np.uint32)
    for source in range(64):
        if source % 16 == receiver % 16:
            continue
        total_head = int(early[source].sum())
        for wave in (0, 1):
            selected = (live[source] & ~early[source]) if wave else early[source]
            tok = np.flatnonzero(mine[source] & selected)
            cuts = np.flatnonzero(np.diff(tok) != 1) + 1
            runs = np.split(tok, cuts) if len(tok) else []
            out[source, wave, 0] = len(runs)
            packet_row = np.cumsum(selected) - selected + (total_head if wave else 0)
            for i, run in enumerate(runs, 1):
                first = int(run[0])
                pos = first if source // 16 == host else int(packet_row[first])
                out[source, wave, i] = (len(run) << 20) | (pos << 10) | first
    return out


def run(args):
    torch.npu.set_device(args.device)
    dev = torch.device("npu", args.device)
    lib = C.CDLL(str(args.library.resolve(strict=True)))
    launch = lib.g64_get_plan_replay
    launch.argtypes = [C.c_void_p] * 5 + [Shape, C.c_bool]
    launch.restype = None
    st = torch.npu.current_stream().npu_stream
    tmp = torch.empty(64 * CAP * 4 + 512 + 64 * 2 * (CAP // 32) * 4, device=dev, dtype=torch.uint8)
    commands = torch.empty((64, 2, CAP + 1), device=dev, dtype=torch.int32)
    stamps = torch.empty((56, 4), device=dev, dtype=torch.int64)
    clk = torch.empty(2, device=dev, dtype=torch.int64)
    lib.spot_clock_sleep_until.argtypes = [C.c_uint64] * 4

    def tick():
        rc = lib.spot_clock_sleep_until(0, clk.data_ptr(), 0, st)
        if rc:
            raise RuntimeError(f"Clock sampling failed: {rc}")
        return int(clk.cpu()[1])

    tick()
    t0 = tick()
    begin = time.monotonic_ns()
    time.sleep(0.03)
    end = time.monotonic_ns()
    hz = snap_cycles_per_us((tick() - t0) / ((end - begin) / 1000))
    if hz not in (50, 1000):
        raise ValueError(f"Unsupported device clock: {hz}")
    evict = torch.ones(256 << 20, dtype=torch.uint8, device=dev)
    sink = torch.empty((), dtype=torch.uint8, device=dev)
    rows = []
    for bs in (448, 512):
        for load in ("balanced", "p99"):
            physical = physical_ids(
                np.load(args.routes / f"bs{bs}-{load}" / "routes.npy", allow_pickle=False)
            )
            ids = torch.from_numpy(physical).to(dev)
            for rank in range(64):
                ref = expected_requests(physical, rank)
                shape = Shape(64, rank, bs, CAP, 28, 15, 1, 4, 27)

                def call(masks):
                    launch(
                        st,
                        ids.data_ptr(),
                        tmp.data_ptr(),
                        commands.data_ptr(),
                        stamps.data_ptr(),
                        shape,
                        masks,
                    )
                    torch.npu.synchronize()

                for masks in (False, True):
                    commands.fill_(-1515870811)
                    torch.npu.synchronize()
                    call(masks)
                    actual = commands.cpu().numpy().view(np.uint32)
                    if not np.array_equal(actual, ref):
                        i = tuple(np.argwhere(actual != ref)[0])
                        raise ValueError((bs, load, rank, masks, i, int(actual[i]), int(ref[i])))
                metrics = {}
                if rank in args.bench_ranks:
                    for rep in range(args.pairs):
                        for mode in (rep % 2, 1 - rep % 2):
                            torch.amax(evict, dim=0, out=sink)
                            torch.npu.synchronize()
                            call(bool(mode))
                            cycles = stamps.cpu().numpy()
                            end_plan = cycles[:, 1].max()
                            active = [x for x in range(16) if x != rank % 16]
                            totals = [
                                (end_plan - cycles[:, 0].min()) / hz,
                                (cycles[active, 2] - cycles[active, 1]).max() / hz,
                                (cycles[active, 2].max() - cycles[:, 0].min()) / hz,
                            ]
                            metrics.setdefault(("scan", "masks")[mode], []).append(totals)
                rows.append(
                    dict(
                        bs=bs,
                        load=load,
                        rank=rank,
                        segments=int(np.sum(ref[:, :, 0][ref[:, :, 0] != EMPTY])),
                        different=0,
                        samples_us=metrics,
                    )
                )
            print(f"BS{bs} {load}: checked 64 source directories for each of 64 receivers", flush=True)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument(
        "--routes", type=Path, required=True, help="Root containing bs448-balanced/routes.npy, etc."
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--bench-ranks", type=int, nargs="+", default=[0, 1, 7, 10, 33, 38, 49, 56])
    args = p.parse_args()
    if args.pairs < 1 or any(r not in range(64) for r in args.bench_ranks):
        p.error("Requires a positive pair count and ranks from 0 to 63")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args)
