"""Static G64 forward for UBMEM EP groups; one plan per communication group."""
import ctypes as C
import os
from pathlib import Path
import torch
import torch.distributed as dist

from routes import E

H, I, K = 4096, 1536, 8
EARLY_FOLD, SEGMENTED_RETURN, EARLY_TAIL_PUT, FOLD_WAIT_QUIET = 32, 64, 128, 256


class Shape(C.Structure):
    _fields_ = [(f, C.c_uint32) for f in ("world", "rank", "bs", "capacity", "cores", "weights", "direct_return", "input_mode", "schedule", "chunks")]


def exchange_partner(tensor):
    rank=dist.get_rank();peer=rank^1
    received=torch.empty_like(tensor)
    ops=[dist.P2POp(dist.isend,tensor,peer),dist.P2POp(dist.irecv,received,peer)]
    for work in dist.batch_isend_irecv(ops if rank%2==0 else ops[::-1]):work.wait()
    return received


def with_replica(primary):
    """Materialize the paired rank's slot zero once, outside forward/capture."""
    return torch.cat((primary,exchange_partner(primary[:1].contiguous())))


def pack_weights(pack):
    e,n,half=pack.fused_weight.shape
    if e!=E or half%128 or n%256:
        raise ValueError("Expected 10 primary experts and 256-aligned K/N")
    g=half//32
    w=pack.fused_weight.view(torch.uint8).reshape(e,g,n//256,256,32).transpose(1,2).contiguous()
    meta=torch.stack((pack.group_scale,pack.group_bias),-1).reshape(e,g,n//256,256,2).transpose(1,2).contiguous()
    return tuple(with_replica(t) for t in (w,meta,pack.channel_scale.contiguous()))


def projection_weights(w, framed, split):
    # Both K64 groups of a producer must arrive with their original step/bias bytes.
    data,meta,ch=w
    mode=2 if split and int(meta[...,0].max().item())<=17 else 0
    if framed:
        e,n,g=data.shape[:3]
        data=torch.cat((data.reshape(e,n,g//2,16384),meta.reshape(e,n,g//2,1024)),dim=-1)
        mode|=1
    return (data,meta,ch),mode


def prepare_projections(w1,w2):
    framed=os.getenv("G64_WEIGHT_FRAME","0")=="1"
    split=os.getenv("G64_SPLIT_DECODE","0")=="1"
    return projection_weights(w1,framed,split),projection_weights(w2,framed,split)


def check_return_schedule(schedule,world,bs,direct,input_mode,*,wave=False):
    if schedule&SEGMENTED_RETURN:
        required=1|8|EARLY_FOLD
        if world!=64 or bs<60 or not direct or input_mode!=4 or schedule&required!=required:
            raise ValueError("Two return segments require EP64, BS >= 60, direct return, overlap inputs, FlowNet, deferred PUT and EarlyFold")
    if schedule&EARLY_TAIL_PUT and (not schedule&SEGMENTED_RETURN or not wave):
        raise ValueError("Early tail PUT requires two return segments and an active two-wave FC2 kernel (BS >= 448, 32 chunks, overlap build)")
    if schedule&FOLD_WAIT_QUIET and not schedule&SEGMENTED_RETURN:
        raise ValueError("Fold-wait quiet requires segmented EP64 returns with EarlyFold")


class Plan:
    def __init__(self,library,capacity=512):
        self.group=dist.group.WORLD
        self.rank,self.world=dist.get_rank(),dist.get_world_size()
        if self.world not in (16,64) or not 1<=capacity<=512:
            raise ValueError("Requires EP16 or EP64, capacity 1..512")
        self.device=torch.device("npu",torch.npu.current_device())
        self.capacity,self.cores=capacity,28
        self.lib=C.CDLL(str(Path(library).resolve(strict=True)))
        self.lib.g64_sizes.argtypes=[Shape,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64)]
        self.lib.g64_sizes.restype=None
        self.lib.g64_window_create.argtypes=[C.c_char_p,C.c_uint32,C.c_uint32,C.POINTER(C.c_uint64),C.c_uint64]
        self.lib.g64_forward.argtypes=[C.c_void_p,C.POINTER(C.c_void_p),Shape]
        self.lib.g64_forward.restype=None
        self.return_wave=getattr(self.lib,"g64_return_wave",None)
        if self.return_wave is not None:
            self.return_wave.argtypes=[Shape]
            self.return_wave.restype=C.c_uint32
        wire,scratch=C.c_uint64(),C.c_uint64()
        self.lib.g64_sizes(self.shape(capacity),C.byref(wire),C.byref(scratch))
        self.scratch=torch.empty(scratch.value,dtype=torch.uint8,device=self.device)
        self.lib.g64_starts_offset.argtypes=[Shape]
        self.lib.g64_starts_offset.restype=C.c_uint64
        off=self.lib.g64_starts_offset(self.shape(capacity))
        self.slot_starts=self.scratch[off:off+4*(E+2)].view(torch.int32)
        modes=("dense","get","compact","priority","overlap")
        self.input_mode=modes.index(os.getenv("G64_INPUT_MODE","dense")) if self.world==64 else 0
        self.direct_return=os.getenv('G64_DIRECT_RETURN','0')=='1' and self.world==64
        schedules={"base":0,"net":1,"math":2,"full":3,"early-dispatch":1|2|16}
        self.schedule=schedules[os.getenv("G64_PIPELINE","base")]
        if self.world==64 and os.getenv("G64_DEFER_SEND","1")=="1":self.schedule|=8
        if self.world==16:self.schedule&=2
        if os.getenv("G64_NO_FLOW_MATH","0")=="1": self.schedule&=~2
        if os.getenv("G64_EARLY_FOLD","0")=="1": self.schedule|=EARLY_FOLD
        segments=os.getenv("G64_RETURN_SEGMENTS","1")
        if segments not in ("1","2"):raise ValueError("G64_RETURN_SEGMENTS must be 1 or 2")
        if segments=="2":self.schedule|=SEGMENTED_RETURN
        if os.getenv("G64_EARLY_TAIL_PUT","0")=="1":self.schedule|=EARLY_TAIL_PUT
        if os.getenv("G64_FOLD_WAIT_QUIET","0")=="1":self.schedule|=FOLD_WAIT_QUIET
        if self.schedule&1 and self.input_mode!=4:raise ValueError("Network pipelining requires G64_INPUT_MODE=overlap")
        chunk_env=os.getenv("G64_CHUNKS","0").strip()
        self.chunks=int(chunk_env) if chunk_env else 0
        if self.chunks not in (0,1,4,8,16,32):
            raise ValueError("G64_CHUNKS must be one of 0,1,4,8,16,32")
        self.gateway=self.mailbox=0
        if self.world==64:
            boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES","")
            ranks=[None]*64
            dist.all_gather_object(ranks,(boot,visible,self.device.index,self.direct_return,self.input_mode,self.schedule,self.capacity,self.chunks))
            if len({r[3:] for r in ranks})!=1:raise ValueError('EP64 gateway options differ across ranks')
            hosts={r[0] for r in ranks}
            for first in range(0,64,16):
                block=ranks[first:first+16]
                if len(hosts)!=4 or len({r[:2] for r in block})!=1 or [r[2] for r in block]!=list(range(16)):
                    raise ValueError("EP64 requires four Linux hosts with contiguous ranks and local devices 0..15")
            n=self.lib.g64_uid_bytes()
            uid=C.create_string_buffer(n)
            msg=[None]
            self.lib.g64_uid.argtypes=[C.c_void_p]
            if self.rank==0:
                rc=self.lib.g64_uid(uid);msg[0]=(rc,uid.raw)
            dist.broadcast_object_list(msg,src=0)
            rc,uid.raw=msg[0]
            if rc:raise RuntimeError(f"SHMEM unique ID: {rc}")
            base,mailbox=C.c_uint64(),C.c_uint64()
            self.lib.g64_gateway_create.argtypes=[Shape,C.c_void_p,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64)]
            allocation=self.shape(capacity)
            allocation.schedule=self.schedule;allocation.input_mode=self.input_mode;allocation.direct_return=self.direct_return
            rc=self.lib.g64_gateway_create(allocation,uid,C.byref(base),C.byref(mailbox))
            errors=[None]*self.world;dist.all_gather_object(errors,rc)
            if any(errors):raise RuntimeError(f"4x16 SHMEM gateway setup failed by rank: {errors}")
            self.gateway,self.mailbox=base.value,mailbox.value
        else:
            ptrs=(C.c_uint64*self.world)()
            name=self.group._get_backend(self.device).get_hccl_comm_name(self.rank)
            rc=self.lib.g64_window_create(name.encode(),self.rank,self.world,ptrs,wire.value)
            if rc or not all(ptrs):
                raise RuntimeError(f"EP16 requires local UBMEM to every peer; window setup rc={rc}")
            self.peers=torch.tensor(list(ptrs),dtype=torch.int64,device=self.device)
        dist.barrier()

    def close(self):
        if self.gateway:
            dist.barrier()
            self.lib.g64_gateway_close.argtypes=[C.c_uint64]
            rc=self.lib.g64_gateway_close(self.gateway)
            if rc:raise RuntimeError(f"SHMEM finalize failed: {rc}")
            self.gateway=0

    def shape(self,bs):
        shape=Shape(self.world,self.rank,bs,self.capacity,self.cores)
        shape.chunks=getattr(self,"chunks",0)
        return shape

    def check_schedule(self,bs,schedule):
        wave=bool(schedule&EARLY_TAIL_PUT and self.return_wave is not None and self.return_wave(self.shape(bs)))
        check_return_schedule(schedule,self.world,bs,self.direct_return,self.input_mode,wave=wave)
        if schedule&FOLD_WAIT_QUIET:
            # Ordinary and diagnostic kernels are linked from the same TU.
            self.lib.g64_trace_stages.restype=C.c_char_p
            if b"FoldWaitQuietUDMA" not in self.lib.g64_trace_stages().split():
                raise ValueError("Rebuild the G64 library with FoldWaitQuiet support")

    def prepare(self,x,scale,ids,probs,w1,w2,smooth,y,stamps=None,schedule=None,*,projections=None):
        bs=x.size(0)
        if not 1<=bs<=self.capacity:
            raise ValueError("Invalid batch size")
        tensors=[x,scale,ids,probs,*w1,*w2,smooth,y]
        shapes=[(bs,H),(bs,1),(bs,K),(bs,K)]
        for k,n in ((H,2*I),(I,H)):
            shapes += [(E+1,n//256,k//64,256,32),(E+1,n//256,k//64,256,2),(E+1,n)]
        shapes += [(E+1,I),(bs,H)]
        types=[torch.int8,torch.float32,torch.int32,torch.float32,
               *([torch.uint8,torch.uint8,torch.float32]*2),torch.float32,torch.bfloat16]
        for t,s,d in zip(tensors,shapes,types,strict=True):
            if tuple(t.shape)!=s or t.dtype!=d or t.device!=self.device or not t.is_contiguous():
                raise ValueError(f"Expected contiguous {d} {s} on {self.device}, got {t.shape}, {t.dtype}, {t.device}")
        (w1,mode1),(w2,mode2)=prepare_projections(w1,w2) if projections is None else projections
        buffers=[self.scratch,x,scale,ids,probs,*w1,*w2,smooth,y]
        base=self.gateway or self.peers.data_ptr()
        args=(C.c_void_p*(len(buffers)+1))(base,*(t.data_ptr() for t in buffers))
        shape=self.shape(bs)
        shape.weights=mode1|(mode2<<2)
        shape.direct_return=self.direct_return
        shape.input_mode=self.input_mode
        shape.schedule=self.schedule if schedule is None else schedule
        self.check_schedule(bs,shape.schedule)
        if stamps is not None:
            if self.world!=64:raise ValueError("Gateway pipeline tracing requires EP64")
            self.lib.g64_trace_stages.restype=C.c_char_p
            expected=(3*self.cores,len(self.lib.g64_trace_stages().split()),self.lib.g64_trace_record_words())
            if tuple(stamps.shape)!=expected or stamps.dtype!=torch.int64 or stamps.device!=self.device or not stamps.is_contiguous():
                raise ValueError(f"Expected contiguous int64 trace buffer {expected} on {self.device}")
            self.lib.g64_trace_forward.argtypes=[*self.lib.g64_forward.argtypes,C.c_void_p]
            self.lib.g64_trace_forward.restype=None
            def traced():
                _=buffers
                self.lib.g64_trace_forward(torch.npu.current_stream().npu_stream,args,shape,stamps.data_ptr())
            return traced
        def forward():
            _=buffers  # Keep all raw pointer owners alive through graph replay.
            self.lib.g64_forward(torch.npu.current_stream().npu_stream,args,shape)
        forward.buffer_addresses=tuple(args)
        return forward
