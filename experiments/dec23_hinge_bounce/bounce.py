"""Plate motion in the training rollouts (60 Hz plate vertices in wandb_viewer/*.html), grouped by hinge physics."""
import re,json,glob,os,collections
import numpy as np
from multiprocessing import Pool
def one(f):
    try:
        rd=os.path.dirname(os.path.dirname(f)); rj=json.load(open(rd+'/run.json')); e=rj['env']
        ep=int(re.search(r'ep(\d+)',f).group(1))
        if ep<1000: return None
        s=open(f).read()
        t=json.loads(re.search(r'<script id="scene-json"[^>]*>(.*?)</script>',s,re.S).group(1))['trajectory']
        d=t['deformables']; pl={k:np.array(v['vertices'],float).reshape(len(v['vertices']),-1,3) for k,v in d.items() if k.startswith('plate')}
        if not pl: return None
        c=e['domain_randomization']['cloth']
        key=(tuple(c['hinge_stiffness']),e['rigid_cloth']['joint_damping'],tuple(c['hinge_damping_scale']),e['physx_chain']['hinge_armature'],e['rigid_cloth'].get('joint_yield_deg'),tuple(c['hinge_yield_deg']),bool(c.get('hinge_from_material')))
        dt=t['dt']; T=min(len(v) for v in pl.values())
        # resets inside the clip: sheet centre jumps
        cen=np.mean([v[:T].mean(1) for v in pl.values()],0); jump=np.r_[True,np.linalg.norm(np.diff(cen,axis=0),axis=1)>0.04]
        since=np.zeros(T,int)
        for i in range(1,T): since[i]=0 if jump[i] else since[i-1]+1
        ok=since>30
        spd=np.max([np.r_[0,np.linalg.norm(np.diff(v[:T],axis=0),axis=2).max(1)/dt] for v in pl.values()],0)
        # each plate's tilt, 0-180 unwrapped through the normal's angle to +z
        snaps=0; maxt=0; falls=[]
        for v in pl.values():
            v=v[:T]; n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
            n*=np.sign(n[0,2]) if abs(n[0,2])>.5 else 1
            a=np.degrees(np.arccos(np.clip(n[:,2],-1,1))); a[~ok]=np.nan
            maxt=max(maxt,np.nanmax(a) if ok.any() else 0)
            w=9; i=0
            while i<T-w:
                dr=a[i]-a[i+w]
                if np.isfinite(dr) and dr>30 and np.isfinite(a[i:i+w]).all(): snaps+=1; falls.append(dr/(w*dt)); i+=w
                else: i+=1
        return dict(key=str(key),run=os.path.basename(rd),f=f,ep=ep,sec=ok.sum()*dt,p50=np.median(spd[ok]),p99=np.percentile(spd[ok],99),mx=spd[ok].max(),snaps=snaps,maxt=maxt,pc=e['obs']['object'],tasktag=str(rj.get('experiment'))[-60:])
    except Exception as x: return dict(err=repr(x)[:100],f=f)
if __name__=='__main__':
    fs=sorted(glob.glob('outputs/2026-1[12]-*/*/wandb_viewer/rollout_ep*.html')); print(len(fs))
    with Pool(4) as p: R=[r for r in p.map(one,fs,chunksize=8) if r]
    er=[r for r in R if 'err' in r]; print('errors',len(er),collections.Counter(r['err'] for r in er).most_common(4))
    R=[r for r in R if 'err' not in r]; json.dump(R,open(os.environ['OUT'],'w'),default=float)
    g=collections.defaultdict(list)
    for r in R: g[(r['key'],r['pc'])].append(r)
    for k,v in sorted(g.items()):
        folded=[r for r in v if r['maxt']>60]
        if len(v)<3: continue
        sec=sum(r['sec'] for r in v)
        print(k,'\n   clips',len(v),'folding>60deg',len(folded),'sec',round(sec),'| corner speed p99 median',round(np.median([r['p99'] for r in v]),2),'max median',round(np.median([r['mx'] for r in v]),2),'| snaps per folding clip',round(sum(r['snaps'] for r in folded)/max(1,len(folded)),2), set(r['tasktag'][:60] for r in v) if len(set(r['tasktag'] for r in v))<5 else '')
