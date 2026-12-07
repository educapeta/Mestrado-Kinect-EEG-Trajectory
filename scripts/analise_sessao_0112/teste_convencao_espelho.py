import numpy as np, cv2
exec(open('scripts/analise_sessao_0112/analisa_sessao.py',encoding='utf-8').read().split('# ===================================================== 2/4.')[0])
d0=np.load(OUT/'maos_aux0.npz'); d1=np.load(OUT/'maos_aux1.npz')
f0=cal[0]['K'][0,0]; f1=cal[1]['K'][0,0]
def epi(p0,p1):
    r0=raios(cal[0],p0); r1=raios(cal[1],p1)
    h0=np.c_[r0,np.ones(len(r0))]; h1=np.c_[r1,np.ones(len(r1))]
    l1=h0@E.T; l0=h1@E
    d1=np.abs((l1*h1).sum(1))/np.hypot(l1[:,0],l1[:,1]); d0=np.abs((l0*h0).sum(1))/np.hypot(l0[:,0],l0[:,1])
    return np.median(0.5*(d0*f0+d1*f1))
idx=np.where((d0['nmaos']>0)&(d1['nmaos']>0))[0]
rng=np.random.default_rng(0); idx=rng.choice(idx,1500,replace=False)
for fl0 in (0,1):
  for fl1 in (0,1):
    best=[]
    for q in idx:
        b=np.inf
        for a in range(d0['nmaos'][q]):
            for c in range(d1['nmaos'][q]):
                p0=d0['lm'][q,a].astype(float).copy(); p1=d1['lm'][q,c].astype(float).copy()
                if fl0: p0[:,0]=W-p0[:,0]
                if fl1: p1[:,0]=W-p1[:,0]
                b=min(b,epi(p0,p1))
        best.append(b)
    best=np.array(best)
    print('flip0',fl0,'flip1',fl1,'min-epipolar px p25/50/75',np.round(np.percentile(best,[25,50,75]),1),'frac<10px',np.mean(best<10).round(3))
