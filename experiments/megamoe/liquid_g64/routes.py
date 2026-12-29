"""Deterministic EP16/EP64 balanced and synthetic P99 routing for acceptance."""
import hashlib

import numpy as np


def _allocate(total, weights):
    ideal = np.asarray(weights, dtype=np.float64)
    ideal = ideal / ideal.sum() * total
    counts = np.floor(ideal).astype(np.int64)
    order = np.argsort(-(ideal - counts), kind="stable")
    counts[order[:total - int(counts.sum())]] += 1
    return counts


# MegaMoE_test.md, 2026-12-24: ten synthetic routing metrics.
E = 10  # Primary logical experts per rank. Slot E holds the peer's slot-zero copy.
P = E+1
SCENE1_P99 = "g64-10plus1-replica-p99"
P99_LIMITS = {  # (target, inclusive lower, inclusive upper)
    "rank_peak_to_mean": (1.70, 1.70 * .95, 1.70 * 1.05),
    "peak_rank_hottest_slot_fraction": (.514, .514 * .95, .514 * 1.05),
    "global_top20_slot_fraction": (.875, .875 * .95, .875 * 1.05),
    "rank_cv": (.28, .25, .31),
    "peak_rank_top20_slot_fraction": (.90, .88, .92),
    "half_load_hot_rank_fraction": (.1875, .125, .25),
    "rank_hottest_slots_global_fraction": (.39, .37, .41),
    "busiest_group_fraction": (.31, .29, .33),
    "remote_unique_send_fraction": (.79, .77, .81),
    "max_cross_group_unique_recv_fraction": (.1875, .175, .20),
}


def _top_fifth(size):
    return max(1, (size + 2) // 5)  # round(size * 20%) to the nearest integer


def quotas(bs, world):
    # Four contiguous groups. These weights set the raw rank CV and group loads.
    loads = _allocate(world * 8 * bs, np.repeat([1.70, 1.30, 1.10, .86, 1.25, 1.03, .88, .78,
                                 1.21, 1., .78, .69, 1.12, .94, .78, .58],world//16))
    counts = np.zeros((world, E), dtype=np.int64)
    # Ten slots give only two local top-20% slots. Vary the number of hot
    # slots across ranks to fit both the local and global concentration gates.
    group = world // 16
    for i, rank in enumerate(np.argsort(-loads, kind="stable")):
        n = int(loads[rank])
        if i < 3*group:
            head = round(n * .514)
            top = [head, round(n * (.90 if rank == 0 else .98)) - head]
        elif i < 9*group:
            top = list(_allocate(round(n*.99), [.35, .33, .31]))
        elif i < 13*group:
            head = min(round(n*.485), (n-1)//2)
            top = [head, head]
        else:
            top = []
        counts[rank,:len(top)] = top
        counts[rank,len(top):] = _allocate(n-sum(top), np.ones(E-len(top)))
    return counts


def _deal_tokens(counts, bs, rng, affinity=1):
    # Give this logical expert to distinct, least-filled tokens; the source
    # rank is not assigned until whole rows are shuffled. Token lengths always differ by <= 1.
    world = len(counts)
    ids = np.empty((world * bs, 8), dtype=np.int64)
    # Assign slot positions before dealing; a completed TopK row is never reordered.
    positions = rng.permuted(np.broadcast_to(np.arange(8), ids.shape), axis=1)
    used = np.zeros(len(ids), dtype=np.int64)
    seen = np.zeros((world, len(ids)), dtype=bool)
    def draw(pool, n, peer):
        if affinity == 1: return rng.choice(pool, n, replace=False)
        weights = 1. + (affinity-1)*seen[peer,pool]
        return rng.choice(pool,n,replace=False,p=weights/weights.sum())

    for expert in np.argsort(-counts.ravel(), kind="stable"):
        n = counts.flat[expert]
        if not n:
            break
        low = used == used.min()
        rows = np.flatnonzero(low)
        if n > len(rows):
            rows = np.concatenate((rows, draw(np.flatnonzero(~low), n-len(rows), expert//E)))
        else:
            rows = draw(rows,n,expert//E)
        ids[rows, positions[rows, used[rows]]] = expert
        used[rows] += 1
        seen[expert//E,rows] = True
    assert np.all(used == 8)
    return ids[rng.permutation(len(ids))].reshape(world, bs, 8)


def physical_ids(logical):
    source=np.arange(len(logical))[:,None,None]
    owner,slot=np.divmod(logical,E)
    return np.where((owner==(source^1)) & (slot==0), source*P+E, owner*P+slot).astype(np.int32)


def _peer_traffic(ids):
    world, bs, _ = ids.shape
    seen = np.zeros((world, bs, world), dtype=bool)
    seen[np.arange(world)[:, None, None], np.arange(bs)[None, :, None], ids // P] = True
    sends = seen.sum(axis=1)  # [source, destination], at most one per source token/destination
    groups = np.arange(world) // (world//4)
    cross = (sends * (groups[:, None] != groups[None, :])).sum(axis=0).reshape(4, -1).sum(axis=1)
    return int(sends.sum() - sends.trace()), cross


TARGET={4:70,10:130,60:150,448:338,512:348}


def generate(world, bs, load, seed=20261229):
    rng=np.random.default_rng(seed+bs+world)
    if load == "balanced":
        # Mirror the two sources of each pair: redirecting a hit to a local copy
        # then moves one hit in each direction, preserving the balanced rank loads.
        pairs=world//2
        slots=np.arange(pairs*bs*8).reshape(-1,8)
        pair=slots%pairs
        labels=rng.permuted(np.tile(np.arange(E),(pairs,1)),axis=1)
        owners=2*pair+rng.integers(2,size=pair.shape)
        base=(owners*E+labels[pair,slots//pairs%E])[rng.permutation(pairs*bs)].reshape(pairs,bs,8)
        ids=np.empty((world,bs,8),np.int32)
        ids[::2]=base;ids[1::2]=((base//E)^1)*E+base%E
        return ids
    counts=rng.permuted(quotas(bs,world),axis=1)
    for _ in range(16):
        ids=_deal_tokens(counts,bs,rng,affinity=110 if world==64 else 4)
        if not measure(ids)["outside_bounds"]:
            return np.ascontiguousarray(ids,dtype=np.int32)
    raise ValueError(f"EP{world} BS{bs}: no P99 route passed all ten metrics")


def metrics(all_ids, experts):
    flat = np.concatenate([np.asarray(ids).reshape(-1) for ids in all_ids])
    flat = flat[flat >= 0]
    counts = np.bincount(flat, minlength=len(all_ids) * experts).reshape(len(all_ids), experts)
    rank_counts = counts.sum(axis=1)
    ratios = np.divide(counts.max(axis=1), rank_counts,
                       out=np.zeros(len(all_ids), dtype=np.float64), where=rank_counts != 0)
    peak = int(rank_counts.argmax())
    hot_count = int(np.ceil(counts.size * 0.2))
    return dict(rank_received_rows=rank_counts.tolist(),
                rank_peak_to_mean=float(rank_counts.max() / max(float(rank_counts.mean()), 1)),
                peak_rank=peak, peak_rank_hottest_slot_fraction=float(ratios[peak]),
                rank_hottest_slot_fractions=ratios.tolist(),
                global_top20_slot_fraction=float(np.sort(counts.reshape(-1))[-hot_count:].sum() /
                                                 max(int(rank_counts.sum()), 1)),
                expert_received_rows=counts.tolist())


def measure(all_ids):
    """Measure the actual (already shuffled) input, not the target quotas."""
    ids = np.asarray(all_ids, dtype=np.int64)
    if ids.ndim != 3 or ids.shape[0] not in (16,64) or ids.shape[2] != 8 or ids.shape[1] == 0:
        raise ValueError("Requires [EP16 or EP64, BS, 8] expert IDs")
    if ids.min() < 0 or ids.max() >= ids.shape[0]*E or np.any(np.diff(np.sort(ids, axis=2), axis=2) == 0):
        raise ValueError("Routing requires eight distinct valid logical experts per token")
    physical=physical_ids(ids)
    load = metrics(physical, P)
    counts = np.asarray(load["expert_received_rows"])
    rows = counts.sum(axis=1)
    peak = load["peak_rank"]  # numpy.argmax picks the lowest rank on ties
    local_top = int(np.sort(counts[peak])[-_top_fifth(P):].sum())
    remote, cross = _peer_traffic(physical)
    load.update(profile=SCENE1_P99, raw_rows=ids.size,replica_rows=int(counts[:,-1].sum()), peak_rank_top20_rows=local_top,
                remote_unique_sends=remote, cross_group_unique_receives=cross.tolist(),
                global_top20_slot_fraction=float(np.sort(counts.ravel())[-_top_fifth(ids.shape[0]*P):].sum()/ids.size),
                rank_cv=float(rows.std()/rows.mean()), peak_rank_top20_slot_fraction=float(local_top/rows[peak]),
                half_load_hot_rank_fraction=float(np.mean((rows > 0) & (2*counts.max(axis=1) >= rows))),
                rank_hottest_slots_global_fraction=float(counts.max(axis=1).sum()/ids.size),
                busiest_group_fraction=float(rows.reshape(4, -1).sum(axis=1).max()/ids.size),
                remote_unique_send_fraction=remote/ids.size,
                max_cross_group_unique_recv_fraction=float(cross.max()/ids.size),
                route_sha256=hashlib.sha256(np.ascontiguousarray(ids, dtype="<i4").tobytes()).hexdigest())
    outside = [k for k, (_, lo, hi) in P99_LIMITS.items() if not lo <= load[k] <= hi]
    load["outside_bounds"] = outside
    return load
