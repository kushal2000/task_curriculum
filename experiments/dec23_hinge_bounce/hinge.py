"""1-DOF release of one moving piece from 175 deg over the split training DR (k, c, mass, side), square sheet."""
import numpy as np
r=np.random.default_rng(0); N=20000; g=9.81
side=r.uniform(.10,.25,N); rho=r.uniform(1,10,N)
k=np.exp(r.uniform(np.log(5e-3),np.log(5e-2),N)); c=2e-4*np.exp(r.uniform(0,np.log(10),N))
w=side/2; m=rho*w*side/2; I=m*w*w/3; G=m*g*w/2          # one of two equal moving pieces
def q(x): return np.round(np.percentile(x,[10,50,90]),4)
print('piece mass g',q(m*1e3),'own I',q(I),'gravity torque flat',q(G))
print('spring torque at 180',q(k*np.pi),'ratio to gravity',q(k*np.pi/G),'share stays closed by weight',np.mean(k*np.pi<G))
print('press force at far edge to keep one piece closed [N]',q(np.clip(k*np.pi-G,0,None)/w))
for name,J in(('armature 1e-3',1e-3),('armature 0',0)):
    M=I+J
    print(name,'share of inertia that is armature',q(J/M),'zeta',q(c/(2*np.sqrt(k*M))),'share zeta<1',np.mean(c/(2*np.sqrt(k*M))<1),'freq Hz',q(np.sqrt(k/M)/2/np.pi),'steps per period@120',q(120*2*np.pi/np.sqrt(k/M)))
def rel(J,k,c,dt):
    th=np.full(N,np.radians(175.)); om=np.zeros(N); t0=np.full(N,np.nan); v=np.zeros(N); M=I+J
    for i in range(int(3/dt)):
        a=(-k*th-c*om-G*np.cos(th))/M; om=om+a*dt; th=th+om*dt
        hit=np.isnan(t0)&(th<=0); t0[hit]=(i+1)*dt; v[hit]=-om[hit]*w[hit]; th=np.where(~np.isnan(t0),0,th); om=np.where(~np.isnan(t0),0,om)
    return np.mean(~np.isnan(t0)),v,t0
for lab,kk,cc in(('now',k,c),('k/10',k/10,c),('c x10',k,c*10),('c x50 (0.01-0.1)',k,c*50),('nov25 plate2 k 2e-6..2e-3 c 2e-3..2e-2',np.exp(r.uniform(np.log(2e-6),np.log(2e-3),N)),2e-3*np.exp(r.uniform(0,np.log(10),N)))):
    for dt in((1/120,1/480) if lab=='now' else (1/480,)):
        f,v,t=rel(1e-3,kk,cc,dt); s=~np.isnan(t)
        print(lab,'dt 1/%d'%round(1/dt),'springs open within 3 s',round(f,3),'edge speed at landing m/s',q(v[s]) if s.any() else '','time s',q(t[s]) if s.any() else '')
