"""V13 independent chronological research engine. Demo only."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import hashlib

def dataset(rows):
    a=np.asarray(rows,dtype=float)
    t=a[:,0]; c=a[:,1]
    ix=np.arange(60,len(c)-3)
    ix=ix[(t[ix]-t[ix-60]==3600)&(t[ix+3]-t[ix]==180)]
    scale=np.maximum(np.mean(np.abs(c[ix[:,None]-np.arange(20)]-c[ix[:,None]-np.arange(1,21)]),axis=1),1e-8)
    x=np.column_stack([np.clip((c[ix]-c[ix-k])/scale/np.sqrt(k),-8,8) for k in (1,3,5,10,20,30,60)])
    x=np.column_stack((x,np.clip((c[ix]-np.mean(c[ix[:,None]-np.arange(20)],axis=1))/scale,-8,8)))
    return t[ix],x,np.sign(c[ix+3]-c[ix])

def fit(x,y,kind):
    if kind=='ridge':
        z=np.column_stack((np.ones(len(x)),x))
        return np.linalg.solve(z.T@z+np.eye(z.shape[1])*10,z.T@y)
    if kind=='logistic':
        z=np.column_stack((np.ones(len(x)),x)); w=np.zeros(z.shape[1])
        for _ in range(80):
            p=np.tanh(z@w/2)
            w+=.1*(z.T@(y-p)/len(z)-.01*w)
        return w
    if kind=='centroid':
        return np.stack([x[y==-1].mean(axis=0),x[y==1].mean(axis=0)])
    raise ValueError(kind)

def score(x,w,kind):
    if kind=='centroid':
        return np.sum((x-w[0])**2-(x-w[1])**2,axis=1)
    return np.column_stack((np.ones(len(x)),x))@w

def evaluate(t,s,y,threshold):
    wins=losses=draws=0; last=-np.inf
    for ti,si,yi in zip(t,s,y):
        if ti<last or abs(si)<threshold or si==0: continue
        last=ti+180
        d=np.sign(si)*yi
        wins+=int(d>0);losses+=int(d<0);draws+=int(d==0)
    return dict(wins=wins,losses=losses,draws=draws,net=round(.8*wins-losses,2))

def experiment(args):
    t,x,y,kind=args
    n=len(t); a=int(n*.6); b=int(n*.8)
    if n<1000: raise ValueError('insufficient history')
    train=(t<t[a]-180)&(y!=0)
    if len(set(y[train]))<2: raise ValueError('missing training class')
    w=fit(x[train],y[train],kind)
    s=score(x,w,kind)
    cal=(t>=t[a])&(t<t[b]-180)
    candidates=[]
    for q in (.2,.4,.6,.8,.9):
        threshold=float(np.quantile(np.abs(s[cal]),q))
        m=evaluate(t[cal],s[cal],y[cal],threshold)
        if m['wins']+m['losses']>=80 and m['net']>0: candidates.append((m['net'],threshold))
    if not candidates: return dict(kind=kind,accepted=False,reason='calibration')
    threshold=max(candidates)[1]
    test=np.arange(b,n)
    blocks=[evaluate(t[ix],s[ix],y[ix],threshold) for ix in np.array_split(test,4) if len(ix)]
    total=evaluate(t[test],s[test],y[test],threshold)
    accepted=total['wins']+total['losses']>=80 and total['net']>0 and sum(m['net']>0 and m['wins']+m['losses']>=10 for m in blocks)>=3
    return dict(kind=kind,accepted=accepted,threshold=threshold,weights=w.tolist(),blocks=blocks,**total)

def research(rows,workers=3):
    t,x,y=dataset(rows)
    fingerprint=hashlib.sha256(np.asarray(rows,dtype=float).tobytes()).hexdigest()
    jobs=[(t,x,y,k) for k in ('ridge','logistic','centroid')]
    with ProcessPoolExecutor(max_workers=min(3,max(1,workers))) as pool:
        results=list(pool.map(experiment,jobs))
    return dict(fingerprint=fingerprint,samples=len(t),results=results)
