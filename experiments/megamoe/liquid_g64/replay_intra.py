"""16 physical peers replay one EP64 host slice at a time. No cross-host traffic."""
import argparse,ctypes as C,json,os,time
from pathlib import Path
import numpy as np
import torch,torch_npu
import torch.distributed as dist
from reference_clock import snap_cycles_per_us
from routes import physical_ids,measure,P

BS,H=448,4096
REC=H+64
align=lambda n:(n+511)//512*512
IN=align(BS*(H+4+64));RET=align(BS*REC);HDR=align(4*(BS+1));PACK=align(HDR+8*BS*REC)
REGION=64*max(IN,RET);DEST=REGION+4*PACK
NAMES=('return_fixed_pack','return_direct','dispatch_full','dispatch_selective')


def contiguous(src,dst,width):
    if not len(src):return []
    cuts=np.r_[0,np.flatnonzero((np.diff(src)!=width)|(np.diff(dst)!=width))+1,len(src)]
    return [(int(src[i]),int(dst[i]),int((j-i)*width)) for i,j in zip(cuts[:-1],cuts[1:])]


def plan(ids,rank,host,mode):
    routed=physical_ids(ids)//P
    live=(routed[...,None]==np.arange(16*host,16*host+16)).any(axis=2)
    fan=live.sum(2);prefix=np.cumsum(fan,axis=1)-fan
    offset=prefix[:,:,None]+live.cumsum(2)-live
    tasks=[];starts=[];copies=[];checks=[]
    for step in range(2 if mode==3 else 1):
        for peer in range(16):
            starts.append(len(tasks))
            if peer==rank:continue
            if mode==2:tasks.append((0,rank*4*IN,4*IN))
            for h in range(4):
                if mode<2:
                    s=16*h+peer;t=np.flatnonzero(live[s,:,rank]);src=(peer*4+h)*RET+t*REC
                    dst=REGION+h*PACK+HDR+offset[s,t,rank]*REC
                    tasks.extend([(int((peer*4+h)*RET),int((h*16+rank)*RET),BS*REC)] if mode==0 else contiguous(src,dst,REC))
                    s=16*h+rank;t=np.flatnonzero(live[s,:,peer])
                    src=(rank*4+h)*RET+t*REC;dst=REGION+h*PACK+HDR+offset[s,t,peer]*REC
                    checks.extend((a,b,c,peer) for a,b,c in contiguous(src,dst,REC))
                    if mode==0:copies.extend(zip((h*16+peer)*RET+t*REC,dst))
                else:
                    meta=h*IN+BS*(H+4)
                    if mode==3 and step==0:tasks.append((meta,rank*4*IN+meta,BS*64))
                    t=np.flatnonzero(live[16*h+peer,:,rank])
                    if step==0:checks.append((meta,peer*4*IN+meta,BS*64,peer))
                    for column,width in ((0,H),(BS*H,4)):
                        src=h*IN+column+t*width
                        sel=contiguous(src,peer*4*IN+src,width)
                        if step==0:checks.extend((a,b,c,peer) for a,b,c in sel)
                        if step==1:tasks.extend(sel)
        starts.append(len(tasks))
    cmds=np.asarray(tasks,dtype=np.int32).reshape(-1,3)
    if not np.all((cmds>=0)&(cmds%4==0)) or np.any(cmds[:,0]+cmds[:,2]>REGION) or np.any(cmds[:,1]+cmds[:,2]>DEST):
        raise ValueError('descriptor outside registered regions')
    return (np.asarray(starts,np.int32),cmds,np.asarray(copies,np.int32).reshape(-1,2),np.asarray(checks,np.int32).reshape(-1,4))


def run(a):
    me=dist.get_rank();dev=torch.device('npu',me);torch.npu.set_device(dev)
    if dist.get_world_size()!=16 or int(os.environ['LOCAL_RANK'])!=me:raise ValueError("Requires one host / 16 local ranks")
    u=C.c_uint32;p=C.c_void_p;lib=C.CDLL(str(a.library.resolve(strict=True)))
    lib.local_qp_open.argtypes=[u,p,C.c_uint64,C.POINTER(C.c_uint64),C.POINTER(C.c_int)]
    lib.g64_uid.argtypes=[p];lib.g64_gateway_close.argtypes=[C.c_uint64]
    lib.local_check_launch.argtypes=[p,p,p,p,u];lib.local_check_launch.restype=None
    lib.local_exchange_launch.argtypes=[p,C.POINTER(p),u,u,u,u,u];lib.local_exchange_launch.restype=None
    lib.spot_clock_sleep_until.argtypes=[C.c_uint64]*4
    acl=C.CDLL('libascendcl.so');acl.aclrtMemcpy.argtypes=[p,C.c_size_t,p,C.c_size_t,C.c_int]
    acl.aclrtMemset.argtypes=[p,C.c_size_t,C.c_int,C.c_size_t]
    def check(rc):
        if rc:raise RuntimeError(f"rank {me}: SDK/ACL status {rc}")
    uid=C.create_string_buffer(lib.g64_uid_bytes());obj=[None]
    if not me:check(lib.g64_uid(uid));obj[0]=uid.raw
    dist.broadcast_object_list(obj,src=0);uid.raw=obj[0]
    base=C.c_uint64();layers=(C.c_int*16)(*([-1]*16))
    check(lib.local_qp_open(me,uid,32768+REGION+DEST,C.byref(base),layers))
    addr=base.value;src=addr+32768;dst=src+REGION
    try:
        seed=torch.arange(REGION//4,device=dev,dtype=torch.int32)+(me<<25)
        torch.npu.synchronize();check(acl.aclrtMemcpy(src,REGION,seed.data_ptr(),REGION,3));del seed
        stream=torch.npu.current_stream().npu_stream
        clock=torch.empty(2,device=dev,dtype=torch.int64)
        def tick():
            check(lib.spot_clock_sleep_until(0,clock.data_ptr(),0,stream));return int(clock.cpu()[1])
        tick();lo=tick();start=time.monotonic_ns();time.sleep(.02);stop=time.monotonic_ns();hi=tick()
        hz=snap_cycles_per_us((hi-lo)/((stop-start)/1000))
        if hz not in (50,1000):raise ValueError(f"Unrecognized device clock {hz}")
        epoch=0;results=[];errors=torch.empty(56*8,dtype=torch.int32,device=dev)
        for load in ('balanced','p99'):
            ids=np.load(a.routes/('bs448-'+load)/'routes.npy',allow_pickle=False)
            route_hash=measure(ids)['route_sha256']
            if ids.shape!=(64,BS,8):raise ValueError(ids.shape)
            for h in a.hosts:
                for mode,name in enumerate(NAMES):
                    starts,cmds,pack,spec=plan(ids,me,h,mode)
                    buffers=[torch.from_numpy(x).to(dev) for x in (starts,cmds,pack,spec)]
                    stamps=torch.zeros((56,8),device=dev,dtype=torch.int64)
                    ptrs=(p*5)(addr,*(b.data_ptr() for b in buffers[:3]),stamps.data_ptr())
                    for rep in range(2):
                        torch.npu.synchronize();check(acl.aclrtMemset(dst,DEST,165,DEST));dist.barrier();epoch+=1
                        lib.local_exchange_launch(stream,ptrs,len(pack),REGION,me,mode,epoch)
                        torch.npu.synchronize();dist.barrier()
                    lib.local_check_launch(stream,dst,buffers[3].data_ptr(),errors.data_ptr(),len(spec))
                    bad=int(errors.cpu().numpy().sum());marks=stamps.cpu().numpy();peers=[]
                    for pe in range(16):
                        if pe==me:continue
                        peer=dict(peer=pe,qp=0,aiv=pe,layer=layers[pe])
                        for s in range(2 if mode==3 else 1):
                            seg=cmds[starts[s*17+pe]:starts[s*17+pe+1]]
                            # Second exchange starts after the intermediate all-AIV barrier. Its
                            # own submit timestamp is recorded separately by the device.
                            t0=marks[pe,0 if s==0 else 7]
                            peer['get' if s else 'put']=dict(requests=len(seg),data_bytes=int(seg[:,2].sum()),
                                issue_quiet_us=float(marks[pe,1+2*s]-t0)/hz,wait_us=float(marks[pe,2+2*s]-marks[pe,1+2*s])/hz)
                        peers.append(peer)
                    row=dict(rank=me,epoch=epoch,device_cycles_per_us=hz,raw_cycles=marks.tolist(),peers=peers,
                        mismatch_words=bad,checked_bytes=int(spec[:,2].sum()),pack_rows=len(pack),
                        transport_us=float(marks[:,5].max()-marks[:,0].min())/hz,
                        total_us=float(marks[:,6].max()-marks[:,0].min())/hz)
                    batch=[None]*16;dist.all_gather_object(batch,row)
                    res=dict(load=load,host_slice=h,variant=name,route_sha256=route_hash,ranks=batch,
                        max_rank_us=max(r['total_us'] for r in batch),max_transport_us=max(r['transport_us'] for r in batch))
                    if not me:
                        results.append(res);(a.out/'results.json').write_text(json.dumps(results,separators=(',',':')))
                        print(load,h,name,res['max_rank_us'],sum(r['mismatch_words'] for r in batch),flush=True)
                    if any(r['mismatch_words'] for r in batch):raise ValueError("UDMA payload verification failed")
    finally:
        dist.barrier();check(lib.g64_gateway_close(addr))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--routes',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--hosts',nargs='+',type=int,choices=range(4),default=list(range(4)))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    dist.init_process_group('gloo')
    try:run(a)
    finally:dist.destroy_process_group()
