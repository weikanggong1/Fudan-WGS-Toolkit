"""Batched independent GLM scan on one complete, ordered synthetic axis."""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, time, tempfile, subprocess, os, math
from types import SimpleNamespace
import numpy as np
import scipy.linalg as la
from scipy.special import expit
import torch

if __package__:
    from .fast_index import FastIndex, axis_digest
    from .fast_spa import spa_selected
    from . import fast_tails as tails
else:
    from fast_index import FastIndex, axis_digest
    from fast_spa import spa_selected
    import fast_tails as tails

def require(ok, message):
    if not ok:raise ValueError(message)

def log(*args):
    print(time.strftime("%F %T"),*args,flush=True)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def read_inputs(phenotypes,covariates,threads):
    import pyarrow as pa
    import pyarrow.csv as pcsv
    def table(path):
        t=pcsv.read_csv(str(path),read_options=pcsv.ReadOptions(use_threads=True,block_size=1<<23),
            convert_options=pcsv.ConvertOptions(column_types={'FID':pa.string(),'IID':pa.string()})).combine_chunks()
        require(t.column_names[:2]==['FID','IID'] and len(set(t.column_names))==len(t.column_names),'expected unique column labels with FID,IID first')
        require(not any(c.null_count for c in t.columns),'no missing traits or covariates allowed')
        a=np.column_stack([t.column(j).to_numpy() for j in range(2,len(t.column_names))]).astype('f8',copy=False)
        require(np.isfinite(a).all(),'non-finite input')
        return t,a
    initial=pa.cpu_count()
    try:
        pa.set_cpu_count(min(int(threads),24))
        A,x=table(covariates);B,y=table(phenotypes)
    finally:
        pa.set_cpu_count(initial)
    require(A.num_rows==B.num_rows and all(A.column(i).equals(B.column(i)) for i in (0,1)),'FID/IID order mismatch')
    fid=A.column(0).to_pylist();iid=A.column(1).to_pylist()
    require(len(set(zip(fid,iid)))==len(fid) and all(v and not set(v).intersection('\r\n\t') for v in fid+iid),'nonunique or invalid sample ids')
    axis=axis_digest(fid,iid)
    x=np.column_stack([np.ones(len(y)),x])
    require(len(y)>x.shape[1] and 1<=y.shape[1]<=32,'invalid GLM dimensions')
    return x,y,axis,A.column_names[2:],B.column_names[2:]

def fit(x,y,family):
    n,p=x.shape;t=y.shape[1]
    q,r=la.qr(x,mode='economic',check_finite=False)
    require(np.linalg.matrix_rank(r)==p,'covariates must be full rank')
    q=np.ascontiguousarray(q)
    binary=family=='binary'
    if binary:
        require(((y==0)|(y==1)).all() and np.all(y.min(0)<y.max(0)),'need two binary values per trait')
        def glm(j):
            # stats::glm binomial initialization and final working weights.
            z=y[:,j].copy()
            mu=(z+.5)/2
            eta=np.log(mu/(1-mu))
            dev=-2*np.log(np.where(z==1,mu,1-mu)).sum()
            for it in range(1,101):
                w=mu*(1-mu)
                if not np.all(w>0):raise RuntimeError('separated binary GLM')
                wx=q*w[:,None]
                cov=la.inv(q.T@wx,check_finite=False)
                b=cov@(q.T@(w*eta+z-mu))
                eta=q@b;mu=expit(eta)
                new=-2*np.log(np.where(z==1,mu,1-mu)).sum()
                if abs(new-dev)/(.1+abs(new))<1.e-8:
                    return mu,w,cov,dev,new,it
                dev=new
            raise RuntimeError('IRLS failed to converge')
        with ThreadPoolExecutor(max_workers=min(t,8)) as pool:
            fitted=list(pool.map(glm,range(t)))
        mu=np.column_stack([a[0] for a in fitted])
        weights=np.column_stack([a[1] for a in fitted])
        cov=np.asarray([a[2] for a in fitted])
        residual=y-mu;phi=np.ones(t)
        audit=[dict(iterations=v[5],deviance=float(v[4]),cases=int(y[:,j].sum())) for j,v in enumerate(fitted)]
    else:
        require(family=='continuous','invalid family')
        mu=q@(q.T@y)
        residual=y-mu
        phi=(residual**2).sum(0)/(n-p)
        require(np.all(phi>0),'zero residual variance')
        weights=cov=None
        audit=[dict(dispersion=float(v),df=n-p) for v in phi]
    return SimpleNamespace(n=n,p=p,t=t,Q=q,residual=residual,phi=phi,mu=mu,
                           weights=weights,cov=cov,binary=binary,audit=audit)

@lru_cache(None)
def lib(gpu=True):
    src=Path(__file__).resolve().with_name('fast_sparse.cu' if gpu else 'fast_cov.cpp')
    arch='sm_%d%d'%torch.cuda.get_device_capability() if gpu else 'cpu'
    cache=Path(os.getenv('WGS_FAST_CACHE',str(Path.home()/'.cache'/'fudan-wgs-fast')))
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    path=cache/(src.stem+'_'+arch+'_'+sha(src)[:18]+'.so')
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp=Path(d)/'out.so'
            cmd=(['nvcc','-arch='+arch,'-Xcompiler=-fPIC'] if gpu else ['g++','-march=native','-fopenmp-simd','-fPIC'])
            subprocess.run(cmd+['-std=c++17','-O3','-shared',str(src),'-o',str(tmp)],check=True,env={**os.environ,'TMPDIR':d})
            os.replace(tmp,path)
    h=ct.CDLL(str(path));P=ct.c_void_p;I=ct.c_int
    if gpu:
        h.accum.argtypes=[P]*9+[I]*6+[P]
        h.scatter.argtypes=[P]*6+[I]*2+[P]
        h.burden_panel.argtypes=[P]*9+[I]*2+[P]
    else:
        h.cross_gram.argtypes=[I,I]+[P]*4+[I]+[P]*3
        h.burdens.argtypes=[I,I]+[P]*5
        h.weighted_burdens.argtypes=[I]*3+[P]*6
        h.check_columns.argtypes=[I,I]+[P]*3
    return h

def gpu_fit(m, *, build_features=True):
    q=torch.as_tensor(m.Q,device='cuda')
    y=torch.as_tensor(m.residual,device='cuda')
    if m.binary:
        W=torch.as_tensor(m.weights,device='cuda')
        wx=(W[:,:,None]*q[:,None,:]).reshape(m.n,-1)
        cov=torch.as_tensor(m.cov,device='cuda')
        mu=torch.as_tensor(m.mu.T.copy(),device='cuda')
    else:
        W=torch.ones((m.n,1),dtype=q.dtype,device='cuda')
        wx=q;mu=cov=None
    feat=torch.cat((y,wx,W),dim=1).contiguous() if build_features else None
    return SimpleNamespace(feat=feat,cov=cov,mu=mu,qt=q.T.contiguous(),phi=torch.as_tensor(m.phi,device='cuda'),wx=wx,W=W,y=y)

def sparse_stats(block,a,b,gg,unit=2048):
    # Segment long columns for load balance. The last pass adds partials in order.
    lo,hi=map(int,block.ptr[[a,b]])
    p=block.ptr[a:b+1]-lo
    parts=((np.diff(p)+unit-1)//unit).astype('i4')
    require(int(parts.sum())<2**31 and len(parts)==b-a,'sparse segment bound exceeded')
    starts=np.empty(b-a+1,dtype='i4');starts[0]=0
    np.cumsum(parts,out=starts[1:])
    task=np.repeat(np.arange(b-a,dtype=np.int32),parts)
    ptr,idx,state,maf,keys,offsets=(torch.tensor(x,device='cuda') for x in
        (p,block.idx[lo:hi],block.state[lo:hi],block.maf[a:b],task,starts))
    width=gg.feat.shape[1];m=b-a
    work=torch.empty((len(task),width),device='cuda',dtype=torch.float64)
    out=torch.empty((m,width),device='cuda',dtype=torch.float64)
    args=ptr,idx,state,maf
    code=lib().accum(*(x.data_ptr() for x in (*args,gg.feat,keys,offsets,work,out)),width,width-gg.W.shape[1],gg.feat.shape[0],unit,len(task),m,torch.cuda.current_stream().cuda_stream)
    require(code==0,f'CUDA sparse cross launch failed ({code})')
    return out,args

def single_batch(g,m,gg,raw,batch=2048,kind='single',mode='stable'):
    t=m.t
    S=raw[:,:t]
    if m.binary:
        u=raw[:,t:-t].reshape(-1,t,m.p).transpose(0,1)
        proj=torch.bmm(u,gg.cov)
        V=raw[:,-t:]-(u*proj).sum(2).T
    else:
        cross=raw[:,t:-1]
        V=(raw[:,-1:]-(cross**2).sum(1,keepdim=True))/gg.phi[None,:]
        S=S/gg.phi[None,:]
    se=torch.sqrt(V)
    norm=torch.special.erfc(torch.abs(S/se)*math.sqrt(.5))
    out=norm.clone()
    failed=torch.zeros_like(out,dtype=torch.bool)
    repaired=torch.zeros_like(failed) if mode=="matched" else None
    if m.binary:
        variants,traits=torch.where(norm<.05)
        for k in range(0,len(variants),batch):
            rows=variants[k:k+batch].contiguous()
            cols=traits[k:k+batch].contiguous()
            # The R SPA test uses the residualized dosages and original score units.
            projected=torch.mm(-proj[cols,rows],gg.qt)
            if kind=='single':
                status=lib().scatter(*(x.data_ptr() for x in (*g,rows,projected)),len(rows),m.n,torch.cuda.current_stream().cuda_stream)
                require(status==0,'sparse scatter launch failed')
            else:
                projected.add_(g.index_select(0,rows))
            result=spa_selected(projected,gg.mu,S[rows,cols].contiguous(),cols,kind=kind,mode=mode)
            sp,err=result[:2]
            if repaired is not None:
                repaired[rows,cols]=result[2]
            del projected
            out[rows,cols]=sp
            failed[rows,cols]=err
    fields=(S,se,S/V,se.reciprocal(),out,norm,failed.to(S.dtype))
    if repaired is not None:
        fields += (repaired.to(S.dtype),)
    return torch.stack(fields,dim=-1)

def single_scan(block,m,gg,step=16384,batch=2048,count=None,mode="stable"):
    n=min(block.m,count) if count else block.m
    values=np.empty((n,m.t,7),dtype='f8')
    timing=[0.,0.]
    start=time.perf_counter()
    for a in range(0,n,step):
        b=min(n,a+step)
        t0=time.perf_counter()
        raw,g=sparse_stats(block,a,b,gg)
        torch.cuda.synchronize()
        t1=time.perf_counter()
        z=single_batch(g,m,gg,raw,batch=batch,mode=mode)
        values[a:b]=z.cpu().numpy()
        t2=time.perf_counter()
        timing[0]+=t1-t0;timing[1]+=t2-t1
        del raw,g,z
        if a==0 or b==n or (a//step)%10==9:log('single',b,n,'seconds',round(t2-start,3),'cross + test',np.round(timing,3).tolist())
    require(np.isfinite(values).all() and np.all(values[:,:,1]>0),'nonfinite single or zero variance')
    return values,dict(cross_s=timing[0],test_s=timing[1])

def gene_pointers(block,job):
    a,b=job['start'],job['stop']
    lo,hi=int(block.ptr[a]),int(block.ptr[b])
    return tuple(t.ctypes.data for t in (block.ptr[a:b+1],block.idx[lo:hi],block.state[lo:hi],block.maf[a:b]))

def gene_gram(block,job,F):
    a,b=job['start'],job['stop']
    m=b-a;d=F.shape[1]
    k=np.empty((m,m),dtype=np.float64)
    sums=np.empty((m,d),dtype=np.float64)
    rc=lib(False).cross_gram(F.shape[0],m,*gene_pointers(block,job),d,F.ctypes.data,k.ctypes.data,sums.ctypes.data)
    require(rc==0,f'invalid CSC or insufficient memory, Gram code {rc}')
    return k,sums

def gram_cpu(block,job,F,m):
    k,s=gene_gram(block,job,F)
    h=s[:,m.t:];k-=h@h.T
    return k,s[:,:m.t].T

def burden_cpu(block,job,buffer):
    require(buffer.dtype==np.float64 and buffer.flags.c_contiguous and buffer.shape[0]==2,'invalid burden buffer')
    err=lib(False).burdens(buffer.shape[1],job['stop']-job['start'],*gene_pointers(block,job),buffer.ctypes.data)
    require(err==0,'invalid burden input')


def _eig_cpu(k,w):
    weighted=(k*w[:,None])*w[None,:]
    return np.stack((la.eigvalsh(weighted,overwrite_a=True,check_finite=False,driver='evd'),
                     la.eigvalsh(k,check_finite=False,driver='evd')))

def _eig_gpu(k,w):
    # Use the full symmetric decomposition even for the largest masks.
    z=torch.as_tensor(k,device='cuda')
    weight=torch.as_tensor(w,device='cuda')
    pair=torch.stack(((z*weight[:,None])*weight[None,:],z))
    return torch.linalg.eigvalsh(pair,UPLO='L').cpu().numpy()

def start_continuous(block,m,pool,limit,mode):
    features=np.ascontiguousarray(np.column_stack([m.residual,m.Q]))
    def score(i,j):
        begin=time.perf_counter()
        k,u=gram_cpu(block,j,features,m)
        mid=time.perf_counter()
        maf=np.asarray(block.maf[j['start']:j['stop']])
        w=25.*(1.-maf)**24
        if len(w)>limit:
            return i,mid-begin,(k,u,maf,w)
        spectrum=_eig_cpu(k,w)
        detail={}
        out=tails.continuous(u,k,m.phi,m.n-m.p,maf,m.n,spectrum,mode=mode,audit=detail)
        return i,mid-begin,(out,detail,time.perf_counter()-mid)
    order=sorted(enumerate(block.jobs),key=lambda z:-z[1]['m'])
    return [pool.submit(score,i,j) for i,j in order]

def end_continuous(block,m,pool,pending,mode):
    from concurrent.futures import as_completed
    from collections import Counter
    begin=time.perf_counter();gram=cpu=eigtime=0.;large=0
    out=np.empty((len(pending),m.t,14))
    total=Counter();maxerr=0.
    def record(i,answer):
        nonlocal maxerr
        arr,audit=answer
        out[i]=arr
        maxerr=max(maxerr,audit.pop('max_imhof_error',0.))
        total.update(audit)
    def tail(u,k,maf,spectrum):
        detail={}
        p=tails.continuous(u,k,m.phi,m.n-m.p,maf,m.n,spectrum,mode=mode,audit=detail)
        return p,detail
    tasks=[]
    for f in as_completed(pending):
        i,t,ans=f.result()
        gram+=t
        if len(ans)==3:
            arr,detail,t=ans;cpu+=t
            record(i,(arr,detail))
        else:
            k,u,maf,w=ans
            t0=time.perf_counter()
            spectrum=_eig_gpu(k,w)
            eigtime+=time.perf_counter()-t0
            tasks.append((i,pool.submit(tail,u,k,maf,spectrum)))
            large+=1
            if large%50==0:log('full GPU spectra',large,'pairs',round(eigtime,2),'seconds')
    pending.clear()
    for i,f in tasks:record(i,f.result())
    return out,dict(gram_cpu_worker_s=gram,small_spectra_tail_cpu_worker_s=cpu,large_gpu_spectra_s=eigtime,
                    gpu_masks=large,cpu_masks=len(block.jobs)-large,tail_audit=dict(total,max_integration_error=maxerr),
                    remaining_gene_s=time.perf_counter()-begin)

def start_binary(block,m,pool):
    buffers=np.empty((len(block.jobs),2,m.n),dtype=np.float64)
    pending=[pool.submit(burden_cpu,block,j,buffers[i]) for i,j in enumerate(block.jobs)]
    return buffers,pending

def end_binary(block,m,gg,pending,batch,mode="stable"):
    begin=time.perf_counter()
    buffers,fs=pending
    for f in fs:f.result()
    ready=time.perf_counter()
    values=np.empty((len(fs),2,m.t,7))
    for a in range(0,len(fs),128):
        b=min(len(fs),a+128)
        x=torch.as_tensor(buffers[a:b].reshape(-1,m.n),device='cuda')
        core=torch.cat((x@gg.y,x@gg.wx,x.square()@gg.W),dim=1)
        stats=single_batch(x,m,gg,core,batch=min(batch,1024),kind='burden',mode=mode)
        values[a:b]=stats.cpu().numpy().reshape(b-a,2,m.t,7)
        del x,stats,core
    require(np.isfinite(values).all(),'non-finite binary burden statistic')
    out=tails.binary_combine(values[:,:,:,4].transpose(0,2,1).reshape(-1,2)).reshape(len(fs),m.t,5)
    return out,dict(burden_setup_wait_s=ready-begin,remaining_gene_s=time.perf_counter()-begin,
                    spa_selected=int((values[:,:,:,5]<.05).sum()),spa_failed=int(values[:,:,:,6].sum()))

def merge_genes(block,m,arr,*,unavailable=()):
    ns=2 if m.binary else 6
    cols=tails.BINARY_FIELDS if m.binary else tails.FIELDS
    names=[s.replace('WGS-','STAAR-') for s in cols]
    pairs={(j['kind'],j['gene_name'],j['category']):i for i,j in enumerate(block.jobs)}
    require(len(pairs)==len(block.jobs),'repeated mask identity')
    out=arr.copy()
    extra={}; paired=0
    for i,j in enumerate(block.jobs):
        if j['category']!='missense' or i in unavailable:continue
        q=pairs.get((j['kind'],j['gene_name'],'disruptive_missense'))
        fun=tails.binary_missense if m.binary else tails.missense
        out[i]=fun(arr[i],None if q is None else arr[q])
        extra[i]=np.ones((m.t,ns)) if q is None else arr[q,:,:2*ns:2]
        paired+=int(q is not None)
    valid=out
    if unavailable:
        keep=np.ones(len(out),dtype=bool)
        keep[list(unavailable)]=False
        require(np.isnan(out[~keep]).all(), 'skipped tests must be missing')
        valid=out[keep]
    require(not valid.size or (np.isfinite(valid).all() and valid.min()>=0 and valid.max()<=1),'invalid gene P')
    return out,names,extra,paired
