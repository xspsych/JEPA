"""Path-following recovery primitives from the current four-second plan."""
import numpy as np

NAMES=("align_right","align_left","yield_right","yield_left","brake")


def _retime(ref,dist,u):
    # Sample the polyline by travel distance, including stopped segments.
    keep=np.r_[True,np.diff(dist)>1.e-8]
    return np.column_stack([np.interp(u,dist[keep],col[keep]) for col in ref.T])


def _shift(ref,distance,offset,span):
    # Apply a quintic normal displacement with zero slope at both ends.
    if span<.05:
        return ref.copy()
    width=np.sign(offset)*min(abs(offset),.012*span**2)
    q=np.clip(distance/span,0.,1.)
    delta=width*q**3*(10.-15.*q+6.*q*q)
    slope=width*30.*(q*(1.-q))**2/span
    yaw=ref[:,2]
    ds=np.diff(np.r_[0.,distance])
    curvature=np.divide(np.diff(np.r_[0.,yaw]),ds,out=np.zeros_like(ds),where=ds>.05)
    result=ref.copy()
    result[:,0]-=np.sin(yaw)*delta
    result[:,1]+=np.cos(yaw)*delta
    theta=yaw+np.arctan2(slope,1.-np.clip(curvature,-.3,.3)*delta)
    result[:,2]=np.arctan2(np.sin(theta),np.cos(theta))
    return result


def recover(path):
    base=np.asarray(path,dtype=float)
    if base.shape!=(8,3) or not np.isfinite(base).all():
        raise ValueError("Expected eight finite x, y, yaw poses")
    ref=np.vstack(([0.,0.,0.],base))
    ref[:,2]=np.unwrap(ref[:,2])
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1))]
    length=s[-1]
    if length<.05:
        return np.repeat(base[None],len(NAMES),axis=0)
    span=min(length,max(8.,s[5]))
    options=[_shift(ref[1:],s[1:],side*1.65,span) for side in (-1.,1.)]
    # Linear speed taper in plan time, ending at 40% of reference speed.
    t=np.arange(1.,9.)/8.
    slower=np.interp(t-.3*t*t,np.arange(9)/8.,s)
    yield_path=_retime(ref,s,slower)
    options.extend(_shift(yield_path,slower,side*1.10,slower[-1]) for side in (-1.,1.))
    # Bring plan-time rate to zero over 2.5 seconds, then hold the stop point.
    bounded=np.minimum(t,.625)
    stop=np.interp(bounded-.8*bounded**2,np.arange(9)/8.,s)
    brake=_retime(ref,s,stop)
    brake[:,2]=np.arctan2(np.sin(brake[:,2]),np.cos(brake[:,2]))
    options.append(brake)
    return np.stack(options)
