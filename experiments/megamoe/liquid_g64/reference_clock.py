"""DeepGEMM clock protocol: independent HCCL mailbox, one calibration, device deadlines per graph replay."""
from typing import Optional, Sequence, Tuple

kSamples = 64
kWarmupSamples = 8
kTickUs = 1000
kLeadUsMin = 1000
kLeadUsMax = 10_000_000
kTimeoutSeconds = 15


def _valid_sample(row: Sequence[int]) -> bool:
    t0, t1, t2, t3 = row
    return (min(row) > 0 and t3 >= t0 and t2 >= t1
            and t3 - t0 - (t2 - t1) >= 0)


def estimate_offset(rows: Sequence[Sequence[int]]) -> Optional[Tuple[int, int]]:
    """Minimum valid RTT; offset maps local counter to rank 0's counter."""
    candidates = [(d-a-(c-b), (b-a)+(c-d)) for a, b, c, d in rows
                  if _valid_sample((a, b, c, d))]
    if not rows or not _valid_sample(rows[-1]) or len(candidates)*4 < len(rows)*3:
        return None
    rtt, numerator = min(candidates, key=lambda sample: sample[0])
    offset = numerator//2 if numerator >= 0 else -(-numerator//2)
    return offset, (rtt+1)//2


def snap_cycles_per_us(rate: float) -> int:
    for known in (50, 1000):
        if abs(rate-known) <= known*0.2:
            return known
    return max(1, int(round(rate)))


def compute_reference_cycle(rank0_cycle: int, lead_us: int, cycles_per_us: int) -> int:
    tick = kTickUs * cycles_per_us
    return ((rank0_cycle + lead_us*cycles_per_us + tick-1)//tick)*tick


def validate_release(reference_cycle: int, observed: Sequence[Sequence[int]]):
    failed = [rank for rank, (entered, released) in enumerate(observed)
              if not entered < reference_cycle <= released]
    released = [row[1] for row in observed]
    return failed, max(released)-min(released) if released else 0


class ClockAlign:
    """Calibrate the rank clocks once, then schedule every call on the operator stream."""

    def __init__(self, lib_path, lead_us=200000, cycles_per_us=0, group=None, mailbox=0):
        import ctypes
        import os
        import torch
        import torch_npu
        import torch.distributed as dist
        import torch.distributed.distributed_c10d as c10d

        if not kLeadUsMin <= lead_us <= kLeadUsMax:
            raise ValueError("clock-align lead must be in [1000, 10000000] us")
        self.group, self.lead_us = group, int(lead_us)
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.device = torch.device("npu", torch_npu.npu.current_device())
        self.lib_path = os.path.abspath(lib_path)
        self.library = ctypes.CDLL(self.lib_path)
        try:
            self._create = self.library.spot_clock_mailbox_create
            self._sample = self.library.spot_clock_sample
            self._sleep = self.library.spot_clock_sleep_until
        except AttributeError as exc:
            raise RuntimeError(f"Rebuild clock helper {self.lib_path}: missing mailbox clock ABI") from exc
        self._create.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                                 ctypes.POINTER(ctypes.c_uint64)]
        self._sample.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
                                 ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
        self._sleep.argtypes = [ctypes.c_uint64]*4
        for fn in (self._create, self._sample, self._sleep):
            fn.restype = ctypes.c_int32
        self.gateway=bool(mailbox)
        if self.gateway:
            self.mailbox=mailbox
            self._gateway_sample=self.library.g64_gateway_sample
            self._gateway_sample.argtypes=self._sample.argtypes
            self._gateway_sample.restype=ctypes.c_int32
        else:
            process_group = c10d._get_default_group() if group is None else group
            backend = process_group._get_backend(self.device)
            name = backend.get_hccl_comm_name(self.rank)
            pointers = (ctypes.c_uint64*self.world)()
            self._checked(self._create(name.encode(), self.rank, self.world, pointers))
            self.mailbox = int(pointers[self.rank])
            self.peers = torch.tensor(list(pointers), dtype=torch.int64, device=self.device)
        self.samples = torch.zeros((kSamples, 4), dtype=torch.int64, device=self.device)
        self.release = torch.empty(2, dtype=torch.int64, device=self.device)
        self.acl = ctypes.CDLL("libascendcl.so")
        self.acl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_int32, ctypes.c_size_t]
        self.acl.aclrtMemset.restype = ctypes.c_int32
        self.cycles_per_us = int(cycles_per_us) or self._probe_cycles_per_us()
        rates = self._gather((self.cycles_per_us,))
        self.cycles_per_us = int(rates[0][0])
        self.timeout_cycles = kTimeoutSeconds*1_000_000*self.cycles_per_us
        self.offset_cycles = self.error_bound_cycles = None
        self.calibration = {}
        # Materialize the release task before any timed launch/capture.
        self._checked(self._sleep(0, self.release.data_ptr(), self.timeout_cycles, self._stream()))
        torch.npu.current_stream().synchronize()

    @staticmethod
    def _checked(rc):
        if rc != 0:
            raise RuntimeError(f"Clock helper failed: {rc}")

    @staticmethod
    def _stream():
        import torch
        return int(torch.npu.current_stream().npu_stream)

    def _gather(self, values):
        import torch
        import torch.distributed as dist
        local = torch.tensor(values, dtype=torch.int64, device=self.device)
        peers = torch.empty(self.world*len(values), dtype=local.dtype, device=self.device)
        dist.all_gather_into_tensor(peers, local, group=self.group)
        return peers.view(self.world, len(values)).cpu().tolist()

    def _probe_cycles_per_us(self):
        import time
        self._checked(self._sleep(0, self.release.data_ptr(), 0, self._stream()))
        c0 = int(self.release.cpu()[1])
        h0 = time.monotonic_ns()
        time.sleep(0.01)
        h1 = time.monotonic_ns()
        self._checked(self._sleep(0, self.release.data_ptr(), 0, self._stream()))
        c1 = int(self.release.cpu()[1])
        return snap_cycles_per_us((c1-c0)/max(1, (h1-h0)/1000))

    def calibrate(self):
        import torch
        import torch.distributed as dist
        def sample(inter):
            self.samples.zero_()
            torch.npu.current_stream().synchronize()
            self._checked(self.acl.aclrtMemset(self.mailbox,self.world*512,0,self.world*512))
            dist.barrier(group=self.group)
            if self.gateway:
                if not inter or self.rank%16==0:
                    self._checked(self._gateway_sample(self.mailbox,self.samples.data_ptr(),self.rank,
                                                       int(inter),self.timeout_cycles,self._stream()))
            else:
                self._checked(self._sample(self.peers.data_ptr(),self.samples.data_ptr(),self.rank,
                                           self.world,self.timeout_cycles,self._stream()))
            raw=self.samples.cpu().tolist()
            # All ranks must finish before any of them clears a mailbox for the next stage.
            dist.barrier(group=self.group)
            return estimate_offset(raw)

        local=sample(False)
        if self.gateway:
            host=sample(True)
            peer=self._gather(host or (0,-1))[(self.rank//16)*16]
            if peer[1]<0:local=None
            if local:local=(local[0]+peer[0],local[1]+peer[1])
        self.offset_cycles,self.error_bound_cycles=local or (None,None)
        return local is not None

    def replay_deadlines(self, count):
        # Calibration, collectives and host/device copies stay outside the measured graph.
        self._checked(self._sleep(0, self.release.data_ptr(), self.timeout_cycles, self._stream()))
        local_cycle = int(self.release.cpu()[1])
        cycles = self._gather((local_cycle,))
        first = compute_reference_cycle(cycles[0][0], self.lead_us, self.cycles_per_us)
        return [first + i*self.lead_us*self.cycles_per_us for i in range(count)]

    def release_skews(self, reference, stamps):
        local = [int(v)+self.offset_cycles for pair in stamps for v in pair]
        peers = self._gather(local)
        skews = []
        for j, deadline in enumerate(reference):
            failed, skew = validate_release(deadline, [p[j*2:j*2+2] for p in peers])
            if failed:
                raise RuntimeError(f"call {j}: missed clock-align deadline on ranks {failed}")
            skews.append(skew)
        return skews
