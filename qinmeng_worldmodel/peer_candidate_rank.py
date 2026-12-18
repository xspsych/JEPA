"""Offline short-horizon ranking on an unchanged four-trajectory bank."""
import numpy as np

KNOTS = np.array([.5,1.,1.5,2.])
RATES = np.array([1.,.75,.4,0.])
PENALTY = .25*(1.-RATES)+.025*(RATES<1.)
GATE = .25
MARGIN = .35


def conflict(ego,actor,length,width):
    """Four-axis separating tests for the ego and each target path at four timestamps."""
    ego = np.asarray(ego)[:,:4]
    a = ego[:,None,:,2]
    b = actor[None,:,:,2]
    d = actor[None,:,:,:2]-ego[:,None,:,:2]-1.461*np.stack([np.cos(a),np.sin(a)],axis=-1)
    hit = np.ones(d.shape[:-1],bool)
    for angle in (a,a+np.pi/2,b,b+np.pi/2):
        car = 2.588*np.abs(np.cos(a-angle))+1.1485*np.abs(np.sin(a-angle))
        other = .5*length*np.abs(np.cos(b-angle))+.5*width*np.abs(np.sin(b-angle))
        dist = np.abs(d[...,0]*np.cos(angle)+d[...,1]*np.sin(angle))
        hit &= dist<=car+other+MARGIN
    return hit.any(axis=-1)


def templates(state,archive,xy,labels,k=8):
    """Nearest training responses within each joint branch, in target-centered body coordinates."""
    columns = [0,1,2,3,35]
    distance = np.sum(((archive[:,columns]-state[columns])/[3.,.8,2.,1.5,.14])**2,axis=1)
    samples = []
    for mode in range(9):
        pool = np.flatnonzero(labels==mode)
        if not len(pool):
            samples.append(np.tile(state[None,:2]*np.array([[1.],[2.]]),(k,1,1)))
            continue
        chosen = pool[np.argsort(distance[pool],kind="stable")[:k]]
        ids = np.resize(chosen,k)
        future = xy[ids].copy()
        future[:,:,0] += (state[0]-archive[ids,0,None])*np.array([1.,2.])
        if state[0]>=0:
            future[:,:,0] = np.maximum.accumulate(np.maximum(future[:,:,0],0.),axis=1)
        samples.append(future)
    return np.concatenate(samples)


def place(relative,box):
    """Interpolate two future locations and estimate orientation from each second of motion."""
    x,y,yaw = box[:3]
    delta = np.diff(np.pad(relative,((0,0),(1,0),(0,0))),axis=1)
    heading = np.where(np.linalg.norm(delta,axis=-1)>.75,np.arctan2(delta[:,:,1],delta[:,:,0]),0.)
    knots = np.stack([relative[:,0]/2,relative[:,0],relative.mean(axis=1),relative[:,1]],axis=1)
    c,s = np.cos(yaw),np.sin(yaw)
    result = np.empty((*knots.shape[:2],3))
    result[:,:,:2] = knots@np.array([[c,s],[-s,c]])+[x,y]
    result[:,:,2] = yaw+np.repeat(heading,2,axis=1)
    return result


def risk_matrix(ego,box,state,relative):
    """Rows index the four ego candidates. Columns index the nine possible peer responses."""
    paths = place(relative,box)
    hit = conflict(ego,paths,*box[3:5])
    conditional = hit.reshape(len(ego),9,-1).mean(axis=2)
    v = state[:2] @ np.array([[np.cos(box[2]),np.sin(box[2])],[-np.sin(box[2]),np.cos(box[2])]])
    cv = np.tile(box[:3],(1,4,1)).astype(float)
    cv[0,:,:2] += KNOTS[:,None]*v
    return conditional, conflict(ego,cv,*box[3:5])[:,0].astype(float)


def choose(risk):
    """Only change if the worst per-actor risk falls enough without a new risk on another actor."""
    if len(risk)==0:
        return 0
    values=np.asarray(risk)
    if values.ndim!=2 or values.shape[1]!=4 or not np.isfinite(values).all():
        raise ValueError("Expected four finite probabilities per actor")
    worst=values.max(axis=0)
    if worst[0]<GATE:
        return 0
    allow=(values<=values[:,0,None]+.05).all(axis=0)
    return int(np.argmin(np.where(allow,worst+PENALTY,np.inf)))
