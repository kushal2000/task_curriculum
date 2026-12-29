import json,re,sys,os,numpy as np
sys.path.insert(0,os.path.dirname(__file__))
R=json.load(open(os.path.dirname(__file__)+'/bounce.json'))
for tag in('goal180_angle_pc_rl','split_angle','split_all_pc','split_multifinger','plate2'):
    rs=[r for r in R if tag in r['tasktag'] ]
    sp=[];hop=[];nx=0;clips=0
    for r in rs:
        t=json.loads(re.search(r'<script id="scene-json"[^>]*>(.*?)</script>',open(r['f']).read(),re.S).group(1))['trajectory'];dt=t['dt']
        pl=[np.array(v['vertices'],float).reshape(len(v['vertices']),-1,3) for k,v in t['deformables'].items() if k.startswith('plate')]
        T=min(map(len,pl)); pl=[p[:T] for p in pl]; allz=np.concatenate([p[...,2] for p in pl],1).min(1)
        cen=np.mean([p.mean(1) for p in pl],0); jump=np.r_[True,np.linalg.norm(np.diff(cen,axis=0),axis=1)>0.04]; since=np.zeros(T,int)
        for i in range(1,T): since[i]=0 if jump[i] else since[i-1]+1
        clips+=1
        for p in pl:
            n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12;n*=np.sign(n[0,2]) if abs(n[0,2])>.5 else 1
            a=np.degrees(np.arccos(np.clip(n[:,2],-1,1)));i=31
            while i<T-30:
                if since[i]>30 and since[i+29]>30 and a[i]-a[i+9]>30:
                    sp.append(np.max(a[i:i+29]-a[i+1:i+30])/dt); hop.append((allz[i:i+30].max()-np.median(allz[since>30]))*1e3); i+=30
                else:i+=1
    if sp: print(tag,'clips',clips,'openings',len(sp),'peak deg/s p50/p90',np.percentile(sp,[50,90]).round(),'whole sheet off table mm p50/p90',np.percentile(hop,[50,90]).round(1),'share >5mm',np.mean(np.array(hop)>5).round(2))
    else: print(tag,clips,'none')
