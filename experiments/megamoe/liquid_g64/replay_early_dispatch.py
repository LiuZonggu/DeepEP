"""Check the EP64 gateway's two compact activation segments on one Ascend NPU."""
import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu

from routes import P, generate, physical_ids
from runtime import H, Shape


def align512(n):
    return (n + 511) // 512 * 512


def replay(library, device):
    torch.npu.set_device(device)
    dev = torch.device("npu", device)
    lib = C.CDLL(str(library.resolve(strict=True)))
    launch = lib.g64_replay_early_dispatch
    launch.argtypes = [C.c_void_p] * 4 + [Shape]
    launch.restype = None
    capacity = 512
    tx = align512(capacity * (H + 68))
    count_at = align512(68 * capacity * 4)
    wire = torch.empty(tx + 4*capacity*H + 512, device=dev, dtype=torch.uint8)
    scratch = torch.empty(count_at + 512, device=dev, dtype=torch.uint8)
    labels = ((np.arange(capacity, dtype=np.uint32)[:,None] << 16)
              | np.arange(H//4, dtype=np.uint32)[None,:]).view(np.uint8)
    cases = [(60,7,"balanced"), (448,7,"balanced"), (448,40,"balanced"), (448,61,"balanced"),
             (448,7,"p99"), (512,40,"balanced"), (512,61,"p99")]
    results = []
    for bs, rank, load in cases:
        all_ids = generate(64,bs,load)
        logical = torch.from_numpy(all_ids[rank].copy()).to(dev)
        physical = physical_ids(all_ids)[rank]
        expected = np.full(wire.numel()-tx, 0xa5, dtype=np.uint8)
        payload = expected[:4*bs*H].reshape(4,bs,H)
        counts = []
        for h in range(4):
            group = physical // (16*P) == h
            live = group.any(axis=1)
            head = (group & (physical%P==0)).any(axis=1)
            early, late = np.flatnonzero(head), np.flatnonzero(live & ~head)
            order = np.concatenate((early, late))
            counts.append(len(early) | (len(late)<<16))
            if h != rank//16:
                payload[h,:len(order)] = labels[order]
        wire.fill_(0xa5)
        scratch.fill_(0xa5)
        wire[:bs*H].copy_(torch.from_numpy(labels[:bs].ravel()))
        torch.npu.synchronize()
        shape = Shape(64,rank,bs,capacity,28,15,1,4,27)
        launch(torch.npu.current_stream().npu_stream, wire.data_ptr(), scratch.data_ptr(), logical.data_ptr(), shape)
        torch.npu.synchronize()
        actual = wire[tx:].cpu().numpy()
        count = scratch[count_at+64*4:count_at+68*4].cpu().numpy().view(np.uint32)
        end = 4*bs*H
        result = dict(bs=bs,rank=rank,load=load,tx_bytes=end,
                      different=int(np.count_nonzero(actual[:end]!=expected[:end])),
                      guard_different=int(np.count_nonzero(actual[end:]!=expected[end:])),
                      counts_different=int(np.count_nonzero(count!=counts)))
        print(result,flush=True)
        results.append(result)
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--device",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows=replay(args.library,args.device)
    (args.out/"results.json").write_text(json.dumps(rows,indent=2))
    raise SystemExit(int(any(r["different"] or r["guard_different"] or r["counts_different"] for r in rows)))
