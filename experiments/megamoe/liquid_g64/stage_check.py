"""Compare the completed ordinary forward's workspace with independent Golden rows (outside timing)."""
import ctypes as C
from math import isfinite, prod

import numpy as np
import torch
import torch.distributed as dist

from check import g
from routes import P, physical_ids
from runtime import with_replica


def mismatch(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"Incompatible comparison: {actual.shape}/{actual.dtype}, {expected.shape}/{expected.dtype}")
    # Compare FP32 scales/probabilities by their stored bits, including signed zero.
    actual, expected = actual.cpu(), expected.cpu()
    if actual.is_floating_point():
        bits = torch.int32 if actual.element_size() == 4 else torch.int16
        diff = actual.contiguous().view(bits) != expected.contiguous().view(bits)
    else:
        diff = actual != expected
    indices = torch.nonzero(diff.reshape(-1), as_tuple=False).flatten()
    row = {"elements": actual.numel(), "different": indices.numel()}
    if indices.numel():
        i = int(indices[0])
        coord = [int(v) for v in np.unravel_index(i, actual.shape)]
        def scalar(t):
            value = t.reshape(-1)[i].item()
            return value if isfinite(value) else str(value)
        row.update(index=coord, actual=scalar(actual), expected=scalar(expected))
    return row


def workspace_rows(plan, inputs, ids, expected_counts, view, intermediate):
    q, scales, _, probs = inputs
    world, bs, topk = ids.shape
    count = sum(expected_counts)
    hidden = q.shape[-1]
    physical = torch.from_numpy(physical_ids(ids))
    n = world * bs * topk
    recorded = view(1, (count, 2), torch.int32).cpu().long()
    pos, slots = recorded.unbind(1)
    local_pos = torch.nonzero((physical.reshape(-1) // P) == plan.rank).flatten()
    results = {
        "dispatch_ids": mismatch(view(0, ids.shape, torch.int32).cpu(), physical),
        "dispatch_probabilities": mismatch(plan.scratch.narrow(0, n*4, n*4).view(torch.float32).reshape(ids.shape).cpu(), probs.cpu()),
        "hit_positions": mismatch(pos.sort().values, local_pos),
        "hit_slots": mismatch(slots, torch.repeat_interleave(torch.arange(P), torch.tensor(expected_counts))),
    }
    if results["hit_positions"]["different"] or results["hit_slots"]["different"]:
        return results, None
    results["slot_for_hit"] = mismatch(slots, (physical.reshape(-1)[pos] % P).long())
    if results["slot_for_hit"]["different"]:
        return results, None
    tokens = (pos // topk).to(q.device)
    results["dispatch_int8"] = mismatch(view(2,(count,hidden),torch.int8), q.reshape(-1,hidden).index_select(0,tokens))
    results["dispatch_scale"] = mismatch(view(3,(count,1),torch.float32), scales.reshape(-1,1).index_select(0,tokens))
    return results, (pos, slots, tokens, view(4,(count,intermediate),torch.int8), view(5,(count,1),torch.float32),
                     view(6,(count,hidden),torch.int32), view(7, (n,), torch.int32))


def check_received_partials(plan, source_rank, bs, physical, expected_codes, expected_scales):
    """Check the bytes delivered to each source against all executing ranks' Golden partials."""
    world = len(physical)
    hidden = expected_codes.size(-1)
    layout = (C.c_uint64 * 3)()
    plan.lib.g64_return_view.argtypes = [type(plan.shape(bs)), C.POINTER(C.c_uint64)]
    plan.lib.g64_return_view.restype = None
    shape = plan.shape(bs)
    shape.schedule, shape.direct_return, shape.input_mode = plan.schedule, plan.direct_return, plan.input_mode
    plan.lib.g64_return_view(shape, layout)
    base, stride, header = layout
    read = plan.lib.g64_readback
    read.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    read.restype = C.c_int
    def get(addr, n):
        buf = torch.empty(n, dtype=torch.uint8, device="cpu")
        rc = read(buf.data_ptr(), plan.gateway + addr, n)
        if rc:
            raise RuntimeError(f"Return packet readback: {rc}")
        return buf
    codes, scales = expected_codes.cpu(), expected_scales.cpu()
    report = {}
    exec_ranks = physical[source_rank] // P
    for host in range(world // 16):
        directory, active = [], []
        for t, row in enumerate(exec_ranks):
            ranks = sorted({int(r) for r in row if r // 16 == host})
            mask = sum(1 << (r % 16) for r in ranks)
            directory.append((len(active) << 16) | mask)
            active.extend((r,t) for r in ranks)
        directory.append(len(active))
        at = base + host * stride
        check = mismatch(get(at,(bs+1)*4).view(torch.int32),torch.tensor(directory,dtype=torch.int32))
        report[f"return_h{host}_directory"] = check
        if check["different"] or not active:
            continue
        row_bytes = (hidden + 4 + 63)//64*64
        data = get(at+header,len(active)*row_bytes).reshape(len(active),row_bytes)
        r,t = torch.tensor(active).T
        for field,actual,expected in (("int8",data[:,:hidden].view(torch.int8),codes[r,t]),
                ("scale",data[:,hidden:hidden+4].contiguous().view(torch.float32),scales[r,t])):
            check = mismatch(actual,expected)
            if check["different"]:
                rank,token=active[check["index"][0]]
                check.update(execution_rank=rank,token=token)
            report[f"return_h{host}_{field}"]=check
    return report


def diagnose(plan, inputs, ids, expected_counts, raw1, raw2, smooth, y, reference):
    # Each call runs on every rank, even when that rank has bad route metadata.
    # Exchange replica weights before per-rank early exits so no peer is stranded.
    def replicate(pack):
        return g.G64Int4WeightPack(*(with_replica(getattr(pack, f)) for f in
                                   ("fused_weight","group_scale","group_bias","channel_scale")))
    w1, w2 = replicate(raw1), replicate(raw2)
    offsets=(C.c_uint64 * 8)()
    plan.lib.g64_stage_offsets.argtypes=[type(plan.shape(ids.shape[1])), C.POINTER(C.c_uint64)]
    plan.lib.g64_stage_offsets.restype=None
    plan.lib.g64_stage_offsets(plan.shape(ids.shape[1]), offsets)
    def view(i, shape, dtype):
        width=dtype.itemsize
        begin,size=offsets[i],prod(shape)*width
        if begin % width or begin+size>plan.scratch.numel():
            raise ValueError("Snapshot exceeds the plan's scratch allocation")
        return plan.scratch.narrow(0,begin,size).view(dtype).reshape(shape)
    report, rows = workspace_rows(plan, inputs, ids, expected_counts, view, w2.k_dim)
    world, bs, _ = ids.shape
    hidden=inputs[0].size(-1)
    local=torch.zeros((world*bs,hidden),device=y.device,dtype=torch.float32)
    if rows is not None:
        pos, slots, tokens, act_codes, act_scale, dots, inverse = rows
        count = len(pos)
        indices = pos.to(inverse.device)
        report["inverse"] = mismatch(inverse.index_select(0,indices).cpu().long(), torch.arange(count))
        q, scale = inputs[:2]
        x = q.reshape(-1,q.shape[-1]).index_select(0,tokens)
        sf = scale.reshape(-1,1).index_select(0,tokens)
        y1 = g.w4a8_g64_grouped_gemm_from_quantized(x, sf, torch.tensor(expected_counts), w1)
        gate, up = y1.float().chunk(2, dim=1)
        activation = (gate * torch.sigmoid(gate) * up).bfloat16()
        q2,s2 = g.quantize_per_token_int8(activation, smooth.index_select(0,slots.to(smooth.device)), mode="dispatch")
        report["swiglu_int8"] = mismatch(act_codes,q2)
        report["swiglu_scale"] = mismatch(act_scale,s2)
        # Check both propagated error and the FC2 computation on its actual INT8 input.
        actual_dots, actual_codes, expected_codes = dots.cpu(), act_codes.cpu(), q2.cpu()
        expected_dots = torch.empty_like(actual_dots)
        actual_input_dots = torch.empty_like(actual_dots)
        begin=0
        for slot, size in enumerate(expected_counts):
            if size:
                weight,_ = g.dequant_w4_g64(w2.fused_weight[slot],w2.group_scale[slot],w2.group_bias[slot])
                sl = slice(begin,begin+size)
                # Exact integer accumulation on CPU; no device HF32 or matmul implementation dependency.
                weight = weight.cpu()
                expected_dots[sl] = expected_codes[sl].int() @ weight
                if torch.equal(actual_codes[sl],expected_codes[sl]):
                    actual_input_dots[sl] = expected_dots[sl]
                else:
                    actual_input_dots[sl] = actual_codes[sl].int() @ weight
            begin+=size
        report["fc2_int32"] = mismatch(actual_dots,expected_dots)
        report["fc2_on_actual_input"] = mismatch(actual_dots,actual_input_dots)
        # The wire contains one weighted partial per (executing rank, source token).
        # Use Golden FC2 results and the same physical-slot order as the independent E2E reference.
        token_weight=inputs[3].reshape(-1).index_select(0,indices)
        y2=((expected_dots.to(y.device).float()*w2.channel_scale.index_select(0,slots.to(y.device)))*s2).bfloat16()
        begin=0
        for size in expected_counts:
            if size:
                sl=slice(begin,begin+size)
                ts=tokens[sl]
                local.index_copy_(0,ts,local.index_select(0,ts)+y2[sl].float()*token_weight[sl,None])
            begin+=size
        for name in ("dispatch_int8","dispatch_scale","swiglu_int8","swiglu_scale","fc2_int32","fc2_on_actual_input","inverse"):
            sample = report[name]
            if sample["different"]:
                r = sample["index"][0]
                source_token, k = divmod(int(pos[r]), ids.shape[2])
                source, token = divmod(source_token, ids.shape[1])
                sample.update(source_rank=source, token=token, topk_position=k, physical_slot=int(slots[r]))
    valid=[None]*world
    dist.all_gather_object(valid, rows is not None)
    if all(valid):
        local_codes,local_scales=g.quantize_per_token_int8(local,mode="combine")
        codes=torch.empty_like(local_codes); scales=torch.empty_like(local_scales)
        dist.all_to_all_single(codes,local_codes);dist.all_to_all_single(scales,local_scales)
        report.update(check_received_partials(plan,plan.rank,bs,physical_ids(ids),
                      codes.reshape(world,bs,hidden),scales.reshape(world,bs,1)))
    report["output_bf16"] = mismatch(y,reference)
    return {"rank":plan.rank, "first_failed":next((k for k,v in report.items() if v["different"]),None), "checks":report}
