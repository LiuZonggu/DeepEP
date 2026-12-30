"""A/B one 16-card host of the BS448 EP64 tail using measured routes, synthetic FC2 inputs and direct UDMA."""
import argparse,csv,ctypes as C,json,os,time
from pathlib import Path
import numpy as np
import torch,torch_npu
from torch_npu import profiler
import torch.distributed as dist
from runtime import H,I,E,K,Shape
from routes import physical_ids,measure
from reference_clock import snap_cycles_per_us
from optimization import length

def run(a):
    rank=dist.get_rank()
    if dist.get_world_size()!=16 or rank!=int(os.environ['LOCAL_RANK']):raise ValueError("Requires one 16-card host")
    torch.npu.set_device(rank);dev=torch.device('npu',rank)
    lib=C.CDLL(str(a.library.resolve(strict=True)));ptr=C.c_void_p;u=C.c_uint32;w64=C.c_uint64
    lib.g64_uid.argtypes=[ptr];lib.local_qp_open.argtypes=[u,ptr,w64,C.POINTER(w64),C.POINTER(C.c_int)]
    lib.g64_tail_layout.argtypes=[Shape,C.POINTER(w64)];lib.g64_tail_layout.restype=None
    lib.g64_tail_launch.argtypes=[ptr,C.POINTER(ptr),Shape,u,C.c_bool,C.c_bool];lib.g64_tail_launch.restype=None
    lib.g64_gateway_close.argtypes=[w64];lib.spot_clock_sleep_until.argtypes=[w64]*4
    lib.g64_trace_stages.restype=C.c_char_p;names=lib.g64_trace_stages().decode().split()
    acl=C.CDLL('libascendcl.so');acl.aclrtMemcpy.argtypes=[ptr,C.c_size_t,ptr,C.c_size_t,C.c_int]
    acl.aclrtMemset.argtypes=[ptr,C.c_size_t,C.c_int,C.c_size_t]
    def ck(rc):
        if rc:raise RuntimeError(f'rank {rank}: ACL/SHMEM rc={rc}')
    shape=Shape(64,rank,448,448,28);sz=(w64*12)();lib.g64_tail_layout(shape,sz)
    nbytes,wire,bins,starts,rows,inv,a2,s2,dots,send,recv,stride=sz
    uid=C.create_string_buffer(lib.g64_uid_bytes());msg=[None]
    if rank==0:ck(lib.g64_uid(uid));msg[0]=uid.raw
    dist.broadcast_object_list(msg,src=0);uid.raw=msg[0]
    base=w64();layers=(C.c_int*16)(*([-1]*16));ck(lib.local_qp_open(rank,uid,wire,C.byref(base),layers))
    try:
        scratch=torch.empty(nbytes,device=dev,dtype=torch.uint8);heap=base.value;st=torch.npu.current_stream().npu_stream
        g=torch.Generator().manual_seed(4211+rank);put=lambda x:torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        def rnd(shape,lo,hi,d):return torch.randint(lo,hi,shape,dtype=d,generator=g).to(dev)
        w=rnd((E+1,H//256,I//64,256,32),0,256,torch.uint8)
        m=rnd((E+1,H//256,I//64,256,2),1,21,torch.uint8)
        ch=(.0002+.0002*torch.rand((E+1,H),generator=g)).to(dev)
        clock=torch.empty(2,device=dev,dtype=torch.int64)
        def tick():
            ck(lib.spot_clock_sleep_until(0,clock.data_ptr(),0,st));return int(clock.cpu()[1])
        tick();lo=tick();h0=time.monotonic_ns();time.sleep(.02);h1=time.monotonic_ns();hi=tick()
        freq=snap_cycles_per_us((hi-lo)/((h1-h0)/1000));assert freq in (50,1000)
        flush=torch.ones(256<<20,device=dev,dtype=torch.uint8);sink=torch.empty((),device=dev,dtype=torch.uint8)
        stamps=torch.zeros((84,len(names),3),device=dev,dtype=torch.int64);window=torch.zeros((84,2),device=dev,dtype=torch.int64)
        args=(ptr*7)(heap,scratch.data_ptr(),w.data_ptr(),m.data_ptr(),ch.data_ptr(),stamps.data_ptr(),window.data_ptr())
        epoch=0;results=[]
        for load in ('balanced','p99'):
            path=a.routes/('bs448-'+load)/'routes.npy';logical=np.load(path,allow_pickle=False)
            fp=measure(logical)['route_sha256'];ids=physical_ids(logical).ravel();hits=np.flatnonzero(ids//(E+1)==rank)
            hits=hits[np.argsort(ids[hits],kind='stable')];nr=len(hits)
            # The production map orders each expert bucket by source chunk, with arbitrary order within a chunk.
            expert=ids[hits]%(E+1);ss=np.r_[0,np.cumsum(np.bincount(expert,minlength=E+1))]
            half=len(ids)//2;cut=ss[:-1]+np.bincount(expert[hits<half],minlength=E+1)
            inverse=np.zeros(len(ids),np.int32);inverse[hits]=np.arange(nr)
            def write(off,t):scratch[off:off+t.numel()*t.element_size()].copy_(t.contiguous().view(torch.uint8).reshape(-1))
            write(0,put(ids));write(ids.nbytes,torch.softmax(torch.randn(logical.shape,generator=g),-1).to(dev))
            write(starts,put(ss.astype(np.int32)));write(bins+16*(E+1)*4,put(cut.astype(np.int32)))
            write(rows,put(np.stack((hits,expert),1).astype(np.int32)));write(inv,put(inverse))
            write(a2,rnd((nr,I),-100,101,torch.int8));write(s2,(.0001+.0009*torch.rand(nr,generator=g)).to(dev))
            reference=torch.empty(64*stride,device=dev,dtype=torch.uint8);got=torch.empty_like(reference);report={}
            for warm_wave in (False,True):
                epoch+=1;torch.npu.synchronize()
                ck(acl.aclrtMemset(heap+send,64*stride,165,64*stride))
                ck(acl.aclrtMemset(heap+recv,64*stride,77,64*stride));dist.barrier()
                lib.g64_tail_launch(st,args,shape,epoch,warm_wave,False);torch.npu.synchronize();dist.barrier()
            for trace,wave in ((False,False),(False,True),(True,False),(True,True)):
                profout=a.out/load/('pipeline' if wave else 'serial')/f'rank{rank:02d}'
                epoch+=1;stamps.zero_();window.zero_();scratch[dots:dots+nr*H*4].fill_(211 if wave else 183)
                torch.npu.synchronize();ck(acl.aclrtMemset(heap+send,64*stride,165,64*stride))
                ck(acl.aclrtMemset(heap+recv,64*stride,77,64*stride))
                torch.amax(flush,dim=0,out=sink);torch.npu.synchronize();dist.barrier()
                if trace:
                    lib.g64_tail_launch(st,args,shape,epoch,wave,True);torch.npu.synchronize()
                else:
                    with profiler.profile(activities=[profiler.ProfilerActivity.NPU],experimental_config=profiler._ExperimentalConfig(
                        profiler_level=profiler.ProfilerLevel.Level0,data_simplification=False),
                        on_trace_ready=profiler.tensorboard_trace_handler(str(profout))) as prof:
                        lib.g64_tail_launch(st,args,shape,epoch,wave,False);torch.npu.synchronize();prof.step()
                bounds=window.cpu().numpy();dist.barrier()
                ck(acl.aclrtMemcpy(got.data_ptr(),got.numel(),heap+recv,got.numel(),3))
                if not trace and not wave:reference.copy_(got)
                diff=int((reference!=got).sum());key=('wave' if wave else 'serial')+('_trace' if trace else '')
                rec=dict(rank=rank,us=(int(bounds[:,1].max())-int(bounds[:,0].min()))/freq,different_bytes=diff)
                if not trace:
                    table,=profout.rglob('kernel_details.csv')
                    with table.open() as f:row,=[x for x in csv.DictReader(f) if 'g64_tail_replay' in x['Name']]
                    rec['native_with_rendezvous_us']=float(row['Duration(us)'])
                else:
                    data=stamps.cpu().numpy();events=[]
                    for lane,i in zip(*np.nonzero(data[:,:,0])):
                        b,e,bs=map(int,data[lane,i]);assert b<=e
                        events.append((names[i],int(lane),(b-int(bounds[:,0].min()))/freq,(e-int(bounds[:,0].min()))/freq,bs))
                    def spans(stage,accept=lambda lane:True):return [(b,e) for s,lane,b,e,bs in events if s==stage and accept(lane)]
                    def joint(x,y):return max(0,length(x)+length(y)-length(x+y))
                    c=spans('FC2Tail',lambda l:l%3==0);p=spans('CombineQuant')
                    net=spans('ReturnUDMAFirst',lambda l:(l//3)*2+l%3-1!=rank)
                    rec.update(cube_combine_us=joint(c,p),udma_combine_us=joint(net,spans('CombineTail')),events=events)
                # Every sender's fixed window must reach this receiver in the original four-host layout.
                if not trace and not wave:
                    buf=got.view(4,16,448,H+64)[:,:,:,:H+4]
                    phys=physical_ids(logical)
                    expected=np.stack([(phys[h*16+rank]//(E+1)==pe).any(1) for h in range(4) for pe in range(16)]).reshape(4,16,448)
                    live=(buf!=165).any(-1).cpu().numpy();assert np.array_equal(live,expected)
                report[key]=rec
            peers=[None]*16;dist.all_gather_object(peers,report)
            result=dict(load=load,host_slice=0,warmups_per_variant=1,route_sha256=fp,ranks=peers)
            if rank==0:
                results.append(result);(a.out/'results.json').write_text(json.dumps(results,separators=(',',':')))
                print(load,{k:max(x[k]['us'] for x in peers) for k in report},
                      'diff',sum(x[k]['different_bytes'] for x in peers for k in report),flush=True)
            if any(x[k]['different_bytes'] for x in peers for k in report):raise ValueError('Return packet disagreement')
    finally:
        dist.barrier();ck(lib.g64_gateway_close(base.value))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--routes',type=Path,required=True);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    dist.init_process_group('gloo')
    try:run(a)
    finally:dist.destroy_process_group()
