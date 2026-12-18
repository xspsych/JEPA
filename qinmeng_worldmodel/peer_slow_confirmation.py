"""Require support under both stationary and constant-velocity hypotheses for a slow-peer trigger."""
import numpy as np
from .peer_path_guard import overlap


def test_contacts(poses,objects):
    # Rows correspond to the two hypotheses, columns to the four candidates.
    flags=np.zeros((2,len(poses),poses.shape[1]),bool)
    trigger=False
    times=np.arange(poses.shape[1])*.1
    for box,velocity in objects:
        if box[0]<=0:
            continue
        fixed=overlap(poses,box)
        if fixed[:,0].any():
            continue
        x,y,b,l,w=box
        cv=overlap(poses,[x+velocity[0]*times,y+velocity[1]*times,b,l,w])
        trigger |= bool(fixed[0].any() and cv[0].any())
        flags[0] |= fixed
        flags[1] |= cv
    speed=np.linalg.norm(np.diff(poses[...,:2],axis=1),axis=-1)*10.
    impact=np.zeros(flags.shape[:2])
    for h,j in zip(*np.where(flags.any(axis=2))):
        impact[h,j]=speed[j,np.argmax(flags[h,j])-1]
    return trigger,flags.any(axis=2),impact


def select(road,trigger,contacts,impact):
    road=np.asarray(road,bool)
    contacts=np.asarray(contacts,bool)
    impact=np.asarray(impact,float)
    if not road[0] and not trigger:
        return 0
    if not trigger:
        # Do not add a collision in a previously clear hypothesis.
        allowed=(~road)&(~(contacts&~contacts[:,0,None]).any(axis=0))
        return int(np.flatnonzero(allowed)[0]) if allowed.any() else 0
    clear=~road & ~contacts.any(axis=0)
    if clear.any():
        return int(np.flatnonzero(clear)[0])
    allowed=(~road | road[0]) & ((impact[:,0,None]-impact)>=1.).all(axis=0)
    if not allowed.any():
        return 0
    return int(np.argmin(np.where(allowed,impact.max(axis=0),np.inf)))
