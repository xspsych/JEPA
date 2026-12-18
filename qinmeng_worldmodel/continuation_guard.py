"""A sensor-side trajectory readout with an optional local continuation rollout."""
import numpy as np


def footprints(executed):
    """Eight poses then two half-second constant-twist projections; three lateral offsets."""
    paths=np.array(executed,float,copy=True)
    if paths.ndim!=3 or paths.shape[1:]!=(8,3) or not np.isfinite(paths).all():
        raise ValueError("Expected N by 8 by 3 finite poses")
    lengths=np.linalg.norm(np.diff(paths[:,-3:,:2],axis=1),axis=2).mean(axis=1)
    turns=np.diff(np.unwrap(paths[:,-3:,2],axis=1),axis=1).mean(axis=1)
    tail=paths[:,-1].copy()
    out=[paths]
    for _ in range(2):
        direction=tail[:,2]+.5*turns
        tail=tail+np.column_stack([lengths*np.cos(direction),lengths*np.sin(direction),turns])
        out.append(tail[:,None,:])
    poses=np.concatenate(out,axis=1)
    center=poses[:,:,0]+1j*poses[:,:,1]
    rotation=np.exp(1j*poses[:,:,2])
    car=np.array([4.049+1.1485j,4.049-1.1485j,-1.127+1.1485j,-1.127-1.1485j])
    offsets=np.array([0.,.6,-.6])[None,:,None,None]*1j
    points=center[:,None,:,None]+rotation[:,None,:,None]*(car[None,None,None,:]+offsets)
    return np.stack([points.real,points.imag],axis=-1)


def rank(paths,risk,visible,actor,extension=True):
    """No role, sample ID, ground truth or branch identity is accepted."""
    paths=np.asarray(paths,float)
    shp=(len(paths),3,10,4)
    if any(x.shape!=shp for x in (risk,visible,actor)) or not np.isfinite(risk).all():
        raise ValueError("Invalid observations")
    # Compare corresponding samples. Invisible substitutes still carry the original risk.
    cost=np.where(visible,risk,np.where(visible[:1],risk[:1],0.))
    exposure=np.maximum(0.,cost-.35)/.65
    per_time=exposure.max(axis=-1)
    immediate=per_time[:,0,:8]
    now=.5*immediate.max(axis=1)+.5*immediate.mean(axis=1)
    future=per_time[:,:,4:]
    continuation=.5*future.mean(axis=1).max(axis=1)+.5*future.mean(axis=(1,2))
    latent=.65*now+.35*continuation if extension else now
    movement=np.linalg.norm(paths[:,:,:2]-paths[0,:,:2],axis=2)
    penalty=.025*movement.mean(axis=1)+.018*movement[:,-1]
    introduced=(actor[:,0,:8,:]&~actor[0,0,:8,:]).any(axis=(1,2))
    supported=~((~visible[:,0,:8])&visible[0,0,:8]&(risk[0,0,:8]>.6)).any(axis=(1,2))
    eligible=supported&~introduced
    objective=latent+penalty
    picked=int(np.argmin(np.where(eligible,objective,np.inf)))
    evidence=bool((immediate[0]>.35).sum()>=2)
    if extension:
        evidence |= bool((future[0].mean(axis=0)>.35).sum()>=2)
    if not evidence or objective[0]-objective[picked]<.08:
        picked=0
    return dict(action=picked,immediate=now.tolist(),continuation=continuation.tolist(),
                cost=objective.tolist(),eligible=eligible.tolist(),evidence=evidence)
