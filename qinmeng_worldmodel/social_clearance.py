"""Time-local ego-relative clearance summaries for action-conditioned actor paths."""
import numpy as np
from .social_rollout import responses, MAX_ACTORS

MODES=("blind","cv","learned","reactive")


def dense(data, tokens):
    lookup={t:i for i,t in enumerate(tokens)}
    if len(lookup)!=len(tokens) or len(set(data["token"]))!=len(data["token"]) or not set(lookup)<=set(data["token"]):
        raise ValueError("Missing or repeated packet")
    w,slot=data["window"],data["slot"]
    if (w.shape!=slot.shape or w.ndim!=1 or w.dtype.kind not in "iu" or slot.dtype.kind not in "iu"
            or (w<0).any() or (w>=len(data["token"])).any() or (slot<0).any() or (slot>=MAX_ACTORS).any()
            or len(np.unique(w.astype(np.int64)*MAX_ACTORS+slot))!=len(w)):
        raise ValueError("Invalid or repeated actor slot")
    remap=np.array([lookup.get(t,-1) for t in data["token"]])
    rows=remap[data["window"]]
    keep=rows>=0
    i=rows[keep]
    j=data["slot"][keep]
    def get(name):
        values=data[name]
        a=np.zeros((len(tokens),MAX_ACTORS,*values.shape[1:]),np.float32)
        a[i,j]=values[keep]
        return a
    return {name:get(name) for name in ("features","tracks","size","sigma","mobility")}


def project(d,mode):
    x=d["features"]
    if mode=="cv":
        tracks=d["tracks"][:,:,:1]+np.arange(17,dtype=np.float32)[None,None,:,None]*.5*x[:,:,None,2:4]
    elif mode in ("learned","reactive"):
        tracks=d["tracks"]
    else:
        raise ValueError("Unknown response")
    # Keep the static possibility in the scene description for all modes.
    return np.where(x[...,4,None,None]>0,tracks,0.),x


def interval(d,mode,ego,start,prev,delay,follow):
    """Roll the same world through each ego plan, consuming poses in chronological order."""
    tracks,x=project(d,mode)
    valid=x[...,4]>0
    side=x[...,6]==4
    heavy=x[...,6]>=6
    front_radius=.5*d["size"][...,0]
    side_radius=.5*d["size"][...,1]
    # Increase clearance budgets for an unsteady track or a heavy vehicle.
    margin=.12*x[...,5].clip(0.,5.)+.45*heavy+.25*side+.2*x[...,8]
    strength=np.sqrt(x[...,7].clip(0.,1.)) * np.where(x[...,4]>=2,1.,.65) * np.where(x[...,8]>.5,.75,1.) * valid
    hints=[]
    for step in range(8):
        t=start+step+1
        at=ego[:,:,step]
        xy=tracks[:,:,t]
        old=tracks[:,:,t-1]
        if mode=="reactive":
            pos,delay,follow=responses(xy,prev,old,delay,follow)
        else:
            pos=xy[:,None]
        prev=at
        col=0 if t<=2 else 1 if t<=4 else 2 if t<=8 else 3
        # Approximate spatial spread conditional on predicted speed dispersion.
        radius=margin if mode=="cv" else margin+.12*np.minimum(10.,d["sigma"][...,col]*(.5*t))
        delta=xy-old
        moving=np.linalg.norm(delta,axis=2)>.4
        heading=np.arctan2(delta[...,1],delta[...,0])
        heading=np.where(moving,heading,0.)
        rel=heading[:,None]-at[:,:,None,2]
        ca,sa=np.abs(np.cos(rel)),np.abs(np.sin(rel))
        half_length=ca*front_radius[:,None]+sa*side_radius[:,None]
        half_width=sa*front_radius[:,None]+ca*side_radius[:,None]
        c,s=np.cos(at[:,:,None,2]),np.sin(at[:,:,None,2])
        dx=pos[...,0]-at[:,:,None,0]
        dy=pos[...,1]-at[:,:,None,1]
        u=dx*c+dy*s
        v=dy*c-dx*s
        along=np.maximum(-1.127-u,u-4.049)-half_length
        across=np.abs(v)-1.1485-half_width
        gap=np.maximum(along,across)
        # Signed separations are proxies from noisy projections, never collision truth.
        gap=np.where(valid[:,None],gap,40.)
        risk=strength[:,None]*np.clip((2.+radius[:,None]-gap)/3.,0.,1.)
        static_u=(tracks[:,None,:,0,0]-at[:,:,None,0])*c+(tracks[:,None,:,0,1]-at[:,:,None,1])*s
        static_v=(tracks[:,None,:,0,1]-at[:,:,None,1])*c-(tracks[:,None,:,0,0]-at[:,:,None,0])*s
        stay=np.maximum(np.maximum(-1.127-static_u,static_u-4.049)-front_radius[:,None],
                        np.abs(static_v)-1.1485-side_radius[:,None])
        # A distinct static mode protects a parked actor from a bad velocity extrapolation.
        parked=strength if mode=="cv" else strength*(1.-d["mobility"][:,:,col])
        still=parked[:,None]*np.clip((2.+margin[:,None]-stay)/3.,0.,1.)
        hints.append(np.stack([gap.min(-1).clip(-4.,16.),risk.max(-1),still.max(-1),
            np.where(u>0,risk,0.).max(-1),np.where(u<=0,risk,0.).max(-1),
            np.where(v>0,risk,0.).max(-1),np.where(v<=0,risk,0.).max(-1),
            (risk*heavy[:,None]).max(-1)],axis=2))
    values=np.stack(hints,2)
    def summary(a):
        return np.concatenate([a[...,0].min(2,keepdims=True),a[...,1:].max(2),a[...,1:3].mean(2)],axis=2)
    return np.concatenate([summary(values[:,:,:4]),summary(values[:,:,4:])],axis=2),delay,follow


def rollout(d,mode,first,second):
    n=len(first)
    if first.shape!=(n,25,8,3) or second.shape!=(n,25,6,8,3):
        raise ValueError("Unknown action bank")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Invalid action")
    if mode=="blind":
        return np.zeros((n,25,20),np.float32),np.zeros((n,25,6,20),np.float32),np.zeros((n,25,6),np.float32)
    delay=np.zeros((n,25,MAX_ACTORS,2),np.float32)
    first_x,shift,rate=interval(d,mode,first,0,np.zeros((n,25,3),np.float32),delay,delay[...,0])
    future,offset,_=interval(d,mode,second.reshape(n,150,8,3),8,
        first[:,:,-1].repeat(6,1),shift.repeat(6,1),rate.repeat(6,1))
    return first_x.astype(np.float32),future.reshape(n,25,6,-1).astype(np.float32),np.linalg.norm(offset,axis=3).max(2).reshape(n,25,6)


def direct_conflict(features,k):
    """Require nearby predicted exposure and a reduction in that exposure."""
    k=np.asarray(k)
    if k.shape!=(len(features),) or k.dtype.kind not in "iu" or (k<0).any() or (k>=features.shape[1]).any():
        raise ValueError("Unknown current action")
    j=np.arange(len(k))
    peak=np.maximum(features[...,1],features[...,11])
    gap=np.minimum(features[...,0],features[...,10])
    return (gap[:,0]<.5)&(peak[:,0]>.4)&(peak[:,0]-peak[j,k]>.1)&(gap[j,k]>gap[:,0])
