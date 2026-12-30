"""Replay the EP64 deferred publication, outgoing directory and activation pack on one NPU."""
import argparse
import ctypes as C
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu

from routes import P, generate, physical_ids
from runtime import H, K, Shape


CAPACITY = 512
GUARD = 512
POISON_BYTE = 0xa5
POISON_WORD = 0xa5a5a5a5


def align512(n):
    return (n + 511) // 512 * 512


def expected_dispatch(physical, rank, labels):
    bs = len(physical)
    payload = np.full((4, bs, H), POISON_BYTE, dtype=np.uint8)
    orders = np.full((4, bs), POISON_WORD, dtype=np.uint32)
    counts = np.empty(4, dtype=np.uint32)
    for host in range(4):
        group = physical // (16 * P) == host
        live = group.any(axis=1)
        head = (group & (physical % P == 0)).any(axis=1)
        tail = live & ~head
        early, late = np.flatnonzero(head), np.flatnonzero(tail)
        counts[host] = len(early) | (len(late) << 16)
        if bs >= 448:
            orders[host, :len(early)] = early
            orders[host, bs-len(late):] = late[::-1]
        else:
            mine = (group & (physical // P == rank)).any(axis=1)
            positions = np.where(head, head.cumsum() - head, tail.cumsum() - tail).astype(np.uint32)
            orders[host] = positions | (head.astype(np.uint32) << 16) | (mine.astype(np.uint32) << 17) | (live.astype(np.uint32) << 18)
        if host != rank // 16:
            order = np.concatenate((early, late))
            payload[host, :len(order)] = labels[order]
    return payload.ravel(), orders.ravel(), counts


def replay(library, device, ranks=None):
    torch.npu.set_device(device)
    dev = torch.device("npu", device)
    lib = C.CDLL(str(library.resolve(strict=True)))
    launch = lib.g64_replay_published_dispatch
    launch.argtypes = [C.c_void_p] * 7 + [Shape]
    launch.restype = None
    views = lib.g64_dispatch_views
    views.argtypes = [Shape, C.POINTER(C.c_uint64)]
    views.restype = None

    def shape(bs, rank):
        return Shape(64, rank, bs, CAPACITY, 28, 15, 1, 4, 27)

    offsets = (C.c_uint64 * 6)()
    views(shape(CAPACITY, 0), offsets)
    wire_size, pub, tx, scratch_size, map_at, count_at = offsets
    wire = torch.empty(wire_size + GUARD, device=dev, dtype=torch.uint8)
    scratch = torch.empty(scratch_size, device=dev, dtype=torch.uint8)
    packet_capacity = align512(CAPACITY * (H + 4 + 2*K*4))
    published = wire[pub-GUARD:pub+packet_capacity+GUARD]
    outgoing = wire[tx-GUARD:tx+4*CAPACITY*H+GUARD]
    directory = scratch[map_at-GUARD:count_at+GUARD]
    count_index = (GUARD + count_at - map_at) // 4

    tokens = np.arange(CAPACITY, dtype=np.uint32)[:, None]
    words = np.arange(H//4, dtype=np.uint32)[None, :]
    labels = ((tokens << 20) | (words * 31 + 3)).view(np.uint8)
    scales = 1 + np.arange(CAPACITY, dtype=np.float32) / 32
    probs = np.arange(CAPACITY*K, dtype=np.float32).reshape(CAPACITY, K) / 4096
    x, scales_dev, probs_dev = (torch.from_numpy(a).to(dev) for a in (labels, scales, probs))
    stream = torch.npu.current_stream().npu_stream
    print(f"device={device} publish={pub} tx={tx} inputMap={map_at} scratch={scratch_size}", flush=True)
    results = []
    for bs in (4, 10, 60, 448, 512):
        selected = ranks if ranks is not None else (range(64) if bs >= 448 else (0, 19, 38, 63))
        for load in ("balanced", "p99"):
            all_ids = generate(64, bs, load)
            physical = physical_ids(all_ids)
            for rank in selected:
                logical = torch.from_numpy(all_ids[rank]).to(dev)
                payload, order, counts = expected_dispatch(physical[rank], rank, labels)
                metadata = np.concatenate([a.reshape(-1).view(np.uint8) for a in (scales[:bs], physical[rank], probs[:bs])])
                published.fill_(POISON_BYTE)
                outgoing.fill_(POISON_BYTE)
                directory.fill_(POISON_BYTE)
                # Flush torch_npu's task queue before the raw ACL stream launch.
                torch.npu.synchronize()
                launch(stream, wire.data_ptr(), scratch.data_ptr(), logical.data_ptr(), x.data_ptr(),
                       scales_dev.data_ptr(), probs_dev.data_ptr(), shape(bs, rank))
                torch.npu.synchronize()
                pub_bytes = published.cpu().numpy()
                tx_bytes = outgoing.cpu().numpy()
                map_words = directory.cpu().numpy().view(np.uint32)
                map_begin = GUARD//4 + 64*bs
                map_end = map_begin + 4*bs
                meta_begin = GUARD + bs*H
                meta_end = meta_begin + metadata.size
                data_end = GUARD + payload.size
                guard_bytes = sum(int(np.count_nonzero(a != POISON_BYTE)) for a in
                                  (pub_bytes[:GUARD], pub_bytes[meta_end:], tx_bytes[:GUARD], tx_bytes[data_end:]))
                guard_words = sum(int(np.count_nonzero(a != POISON_WORD)) for a in
                                  (map_words[:map_begin], map_words[map_end:count_index+64], map_words[count_index+68:]))
                row = dict(bs=bs, rank=rank, load=load, tx_bytes=payload.size,
                           different=int(np.count_nonzero(tx_bytes[GUARD:data_end] != payload)),
                           published_different=int(np.count_nonzero(pub_bytes[GUARD:meta_begin] != labels[:bs].ravel())),
                           metadata_different=int(np.count_nonzero(pub_bytes[meta_begin:meta_end] != metadata)),
                           order_different=int(np.count_nonzero(map_words[map_begin:map_end] != order)),
                           counts_different=int(np.count_nonzero(map_words[count_index+64:count_index+68] != counts)),
                           guard_different=guard_bytes + guard_words)
                results.append(row)
                if any(value for key, value in row.items() if key.endswith("different")):
                    print(row, flush=True)
            print(f"BS{bs} {load}: checked {len(selected)} ranks", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ranks", type=int, nargs="+", choices=range(64), metavar="RANK",
                        help="Check these logical ranks for each BS/load pair")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = replay(args.library, args.device, args.ranks)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2))
    raise SystemExit(int(any(value for row in rows for key, value in row.items() if key.endswith("different"))))
