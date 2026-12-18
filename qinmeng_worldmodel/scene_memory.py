"""Bounded camera track memory in one odometry-aligned frame. No ground-truth identifiers."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


CAPACITY = 16
# Detector fields: x, y, confidence, class, camera, u, v, width, height, valid.
# Additional fields: vx, vy, hits, age since measurement, innovation EMA, time observed.
VX, VY, HITS, MISSED, RESID, SPAN = range(10, 16)
MAX_MISS_S = .76


@dataclass(frozen=True)
class Memory:
    time: float
    tracks: np.ndarray
    ema: np.ndarray


def observation_rows(observation):
    d = np.asarray(observation, dtype=float)
    if d.shape != (CAPACITY, 10) or not np.isfinite(d).all() or not np.isin(d[:,9],[0.,1.]).all():
        raise ValueError("Expected 16 aligned detections and binary masks")
    d = d[d[:,9] == 1.]
    if np.any((d[:,2]<0.) | (d[:,2]>1.)) or np.any(d[:,7:9]<=0.):
        raise ValueError("Bad detection score or shape")
    # Reduce cross-view duplicates, keeping the more confident observation.
    keep=[]
    for k in np.argsort(-d[:,2],kind="stable"):
        if any(d[k,4]!=d[i,4] and np.linalg.norm(d[k,:2]-d[i,:2])<1.8 for i in keep):
            continue
        keep.append(k)
    return d[keep]


def update(previous, observation, timestamp, scene, origin=(0.,0.)):
    """Update once using observed positions, in a common, fixed metric coordinate frame."""
    stamp=float(timestamp)
    scene=np.asarray(scene,dtype=float)
    origin=np.asarray(origin,dtype=float)
    if (not np.isfinite(stamp) or scene.ndim!=1 or not np.isfinite(scene).all()
            or origin.shape!=(2,) or not np.isfinite(origin).all()):
        raise ValueError("Invalid update")
    cur=observation_rows(observation)
    out=np.zeros((CAPACITY,16),float)
    slots=out[:len(cur)]
    slots[:,:10]=cur
    slots[:,HITS]=1.
    if previous is None:
        return Memory(stamp,out,scene.copy())
    dt=stamp-previous.time
    if dt<=0. or not np.isfinite(dt) or previous.ema.shape!=scene.shape:
        raise ValueError("Input order or scene width changed")
    if dt>MAX_MISS_S:
        return Memory(stamp,out,scene.copy())
    decay=np.exp(-dt/.8)
    ema=decay*previous.ema+(1.-decay)*scene
    old=previous.tracks[previous.tracks[:,9]>0].copy()
    pred=old[:,:2]+dt*old[:,VX:VY+1]
    used=np.zeros(len(old),bool)
    if len(old) and len(cur):
        err=np.linalg.norm(pred[:,None]-cur[None,:,:2],axis=2)
        r=np.linalg.norm(pred-origin,axis=1)
        radius=2.5+.07*r+dt*np.where(old[:,HITS]>1,5.,12.)+old[:,MISSED]*4.
        scale=np.abs(np.log(old[:,None,8]/cur[None,:,8]))
        same=old[:,None,4]==cur[None,:,4]
        change=np.where(same,abs(old[:,None,5]-cur[None,:,5]),.30)
        cost=err/radius[:,None]+.28*scale+.45*change+.18*(old[:,None,3]!=cur[None,:,3])
        ok=(err<radius[:,None]) & (cost<1.35) & (scale<1.5)
        a,b=linear_sum_assignment(np.where(ok,cost,1.e4))
        valid=ok[a,b]
        a,b=a[valid],b[valid]
        used[a]=True
        # A recovered detection uses the time since the last actual measurement.
        elapsed=old[a,MISSED]+dt
        innov=cur[b,:2]-pred[a]
        gain=np.where(old[a,HITS]>1.,.38,.70)
        velocity=old[a,VX:VY+1]+gain[:,None]*innov/elapsed[:,None]
        velocity*=np.minimum(1.,25./np.linalg.norm(velocity,axis=1).clip(.1))[:,None]
        slots[b,VX:VY+1]=velocity
        slots[b,HITS]=np.minimum(32.,old[a,HITS]+1.)
        slots[b,RESID]=.5*old[a,RESID]+.5*err[a,b]
        slots[b,SPAN]=np.minimum(old[a,SPAN]+elapsed,10.)
    # Keep a missing track only briefly and only when observed detections leave spare slots.
    lost=np.flatnonzero(~used & (old[:,MISSED]+dt<=MAX_MISS_S))
    if len(lost) and len(cur)<CAPACITY:
        rank=np.linalg.norm(pred[lost]-origin,axis=1)/(old[lost,2]+.2)
        lost=lost[np.argsort(rank,kind="stable")[:CAPACITY-len(cur)]]
        dst=out[len(cur):len(cur)+len(lost)]
        dst[:]=old[lost]
        dst[:,:2]=pred[lost]
        dst[:,MISSED]+=dt
        dst[:,2]*=np.exp(-dt/.6)
    return Memory(stamp,out,ema)


def query(tracks, corners):
    """Query the actor table at 1, 2, 3 and 4 s. Rows are invariant to unused slots."""
    if (tracks.shape!=(len(corners),CAPACITY,16) or corners.shape!=(len(tracks),25,4,4,2)
            or not np.isfinite(tracks).all() or not np.isfinite(corners).all()):
        raise ValueError("Malformed query")
    # Vehicle orientation and dimensions come from the same simulated footprint as the road query.
    center=corners.mean(-2)
    axis=corners[:,:,:,:2].mean(-2)-corners[:,:,:,2:].mean(-2)
    length=np.linalg.norm(axis,axis=-1)
    width=np.linalg.norm(corners[:,:,:,0]-corners[:,:,:,1],axis=-1)
    if (length<.1).any() or (width<.1).any():
        raise ValueError("Degenerate vehicle footprint")
    axis=axis/length[...,None]
    a=tracks[:,None,None]
    valid=a[...,9]>.5
    t=np.arange(1,5)[None,None,:,None]
    vel=a[...,VX:VY+1]
    rel=a[...,:2]+t[...,None]*vel-center[...,None,:]
    x=(rel*axis[...,None,:]).sum(-1)
    y=rel[...,1]*axis[...,None,0]-rel[...,0]*axis[...,None,1]
    # Circle envelope is a spatial feature, not an oracle vehicle box or collision decision.
    radius=np.where(a[...,3]==4,.7,np.where(a[...,3]>=6,2.5,1.45))
    gap=np.hypot(np.maximum(abs(x)-.5*length[...,None],0.),
                 np.maximum(abs(y)-.5*width[...,None],0.))-radius
    uncertainty=(.12+.12*a[...,RESID]+.35*(a[...,HITS]<=1)+.35*a[...,MISSED])*t
    stress=gap-uncertainty
    def closest(v,mask=valid):
        return np.where(mask,v,70.).min(-1).clip(-10.,65.)
    pick=np.where(valid,stress,np.inf).argmin(-1)[...,None]
    def select(v):
        value=np.take_along_axis(np.broadcast_to(v,stress.shape),pick,-1)[...,0]
        return np.where(valid.any(-1),value,0.)
    current=np.linalg.norm(a[...,:2]-center[...,None,:],axis=-1)
    fields=[closest(gap),closest(stress),closest(current),closest(x,valid&(x>0.)&(abs(y)<2.5)),
            (valid&(gap<5.)).sum(-1), select(x),select(y),select(a[...,2]),
            select((vel*axis[...,None,:]).sum(-1)),select(a[...,3]),select(a[...,HITS]),
            select(a[...,MISSED]),select(a[...,RESID]),select(uncertainty)]
    return np.stack(fields,-1).reshape(len(tracks),25,-1).astype(np.float32)
