"""Causal linked observations with explicit unmatched choices. All positions use the packet frame."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import scene_memory as sm

PAIR_TIMES=((0,1),(1,2),(0,2),(2,3),(1,3))


def assign(scores):
    """Maximize the sum of scores above 0.5. A slot can remain unused at no cost."""
    s=np.asarray(scores,float)
    if s.ndim!=2 or not np.isfinite(s).all() or (s<0).any() or (s>1).any():
        raise ValueError("Expected finite link scores between 0 and 1")
    n,m=s.shape
    cost=np.column_stack([.5-s,np.zeros((n,n))])
    left,right=linear_sum_assignment(cost)
    good=right<m
    left,right=left[good],right[good]
    good=s[left,right]>.5
    return left[good],right[good]


def pair_table(d,t,c,e,ego):
    """Batch evaluation of pairs. No descriptor can see past the second measurement."""
    indices=[]
    features=[]
    for a,b in PAIR_TIMES:
        valid=(d[:,a,:,9,None]>0)&(d[:,b,None,:,9]>0)
        i,j,k=np.where(valid)
        u=d[i,a,j]
        v=d[i,b,k]
        dt=t[i,b]-t[i,a]
        delta=v[:,:2]-u[:,:2]
        distance=np.linalg.norm(delta,axis=-1)
        keep=(distance<6.+dt*32.)&(dt>0.)&(dt<=1.26)
        i,j,k,u,v,dt,delta,distance=(q[keep] for q in (i,j,k,u,v,dt,delta,distance))
        p1,p2=c[i,a,j],c[i,b,k]
        change=abs(p1-p2)
        motion=ego[i,b,4:6]-ego[i,a,4:6]
        camera=ego[i,b,6]-ego[i,a,6]
        logscale=np.log(v[:,7:9]/u[:,7:9])
        overlap=np.maximum(np.minimum(v[:,5:7]+.5*v[:,7:9],u[:,5:7]+.5*u[:,7:9])-
                           np.maximum(v[:,5:7]-.5*v[:,7:9],u[:,5:7]-.5*u[:,7:9]),0.).prod(1)
        iou=overlap/(v[:,7:9].prod(1)+u[:,7:9].prod(1)-overlap).clip(1.e-7)
        duv=v[:,5:7]-u[:,5:7]
        r1=np.linalg.norm(u[:,:2]-ego[i,a,4:6],axis=1)
        r2=np.linalg.norm(v[:,:2]-ego[i,b,4:6],axis=1)
        direction=(v[:,:2]-ego[i,b,4:6])/r2.clip(.1)[:,None]
        f=np.column_stack([u[:,:9],v[:,:9],e[i,a,j],e[i,b,k],r1,r2,
            dt,delta,distance,delta/dt[:,None],distance/dt,distance/(r1+1),
            u[:,3]==v[:,3],u[:,4]==v[:,4],iou,duv,abs(duv),logscale,abs(logscale),
            abs(duv)/(v[:,7:9]+u[:,7:9]),motion,np.sin(camera),np.cos(camera),
            direction,(delta*direction).sum(1),np.linalg.norm(change,axis=1),change.sum(1),
            np.sqrt(p1*p2).sum(1),change.reshape(-1,3,8).sum(2)])
        assert np.isfinite(f).all()
        indices.append(np.column_stack([i,np.full_like(i,a),j,np.full_like(i,b),k]))
        features.append(f.astype(np.float32))
    return np.vstack(indices),np.vstack(features)


def scan(packet,stamps,pred,origins):
    """Replay a cached stream of pair scores, retaining only the last measurement for each link."""
    if (packet.shape!=(4,16,10) or pred.shape!=(4,16,4,16,3) or stamps.shape!=(4,)
            or not np.isfinite(pred).all() or not np.all(np.diff(stamps)>0)):
        raise ValueError("Invalid packet or link table")
    chains=np.full((16,4),-1,int)
    old=np.zeros((16,16))
    for t in range(4):
        cur=sm.observation_rows(packet[t])
        slots=np.array([np.flatnonzero((packet[t]==row).all(1))[0] for row in cur],int)
        out=np.zeros_like(old)
        history=np.full_like(chains,-1)
        n=len(cur)
        out[:n,:10]=cur
        out[:n,sm.HITS]=1.
        history[:n,t]=slots
        if t and stamps[t]-stamps[t-1]<=sm.MAX_MISS_S:
            dt=float(stamps[t]-stamps[t-1])
            oldid=np.flatnonzero(old[:,9])
            last=np.max(np.where(chains[oldid]>=0,np.arange(4),-1),axis=1)
            original=chains[oldid,last]
            pair=pred[last[:,None],original[:,None],t,slots[None]]
            scores=pair[:,:,0]
            a,b=assign(scores)
            source=oldid[a]
            history[b,:t]=chains[source,:t]
            velocity=pair[a,b,1:3].astype(float)
            # Blend a velocity estimated from the latest measured pair with prior linked evidence.
            alpha=np.where(old[source,sm.HITS]>1.,.65,1.)[:,None]
            v=alpha*velocity+(1.-alpha)*old[source,sm.VX:sm.VY+1]
            v*=np.minimum(1.,25./np.linalg.norm(v,axis=1).clip(.1))[:,None]
            out[b,sm.VX:sm.VY+1]=v
            out[b,sm.HITS]=old[source,sm.HITS]+1
            out[b,sm.SPAN]=old[source,sm.SPAN]+dt+old[source,sm.MISSED]
            center=old[:,:2]+dt*old[:,sm.VX:sm.VY+1]
            out[b,sm.RESID]=.5*(old[source,sm.RESID]+np.linalg.norm(cur[b,:2]-center[source],axis=1))
            unused=np.setdiff1d(oldid,source,assume_unique=True)
            left=unused[old[unused,sm.MISSED]+dt<=sm.MAX_MISS_S]
            rank=np.linalg.norm(center[left]-origins[t],axis=1)/(old[left,2]+.2)
            left=left[np.argsort(rank,kind="stable")[:16-n]]
            dest=slice(n,n+len(left))
            history[dest]=chains[left]
            out[dest]=old[left]
            out[dest,:2]=center[left]
            out[dest,sm.MISSED]+=dt
            out[dest,2]*=np.exp(-dt/.6)
        old,chains=out,history
    np.testing.assert_array_equal((chains>=0).sum(1),old[:,sm.HITS])
    return old,chains
