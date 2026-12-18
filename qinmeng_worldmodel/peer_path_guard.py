"""Static footprint and road checks for the frozen offline 4 s candidate panel."""
import numpy as np


def corners(poses):
    angle=poses[...,2,None]
    dx=np.array([4.049,4.049,-1.127,-1.127])
    dy=np.array([1.1485,-1.1485,-1.1485,1.1485])
    c,s=np.cos(angle),np.sin(angle)
    return poses[...,:2][...,None,:]+np.stack([c*dx-s*dy,s*dx+c*dy],axis=-1)


def overlap(poses,box):
    x,y,b,length,width=box
    a=poses[...,2]
    dx=x-poses[...,0]-1.461*np.cos(a)
    dy=y-poses[...,1]-1.461*np.sin(a)
    result=np.ones(a.shape,bool)
    for angle in (a,a+np.pi/2,b,b+np.pi/2):
        projected=2.588*np.abs(np.cos(a-angle))+1.1485*np.abs(np.sin(a-angle))
        projected+=length/2*np.abs(np.cos(b-angle))+width/2*np.abs(np.sin(b-angle))
        result &= np.abs(dx*np.cos(angle)+dy*np.sin(angle))<=projected
    return result


def contacts(poses,boxes):
    hit=np.zeros(poses.shape[:2],bool)
    for box in boxes:
        if box[0]<=0:
            continue
        intersects=overlap(poses,box)
        if not intersects[:,0].any():
            hit |= intersects
    speed=np.linalg.norm(np.diff(poses[...,:2],axis=1),axis=-1)*10
    impact=np.zeros(len(poses))
    for i in range(len(poses)):
        if hit[i].any():
            impact[i]=speed[i,np.argmax(hit[i])-1]
    return hit.any(axis=1),impact


def select(road,collision,speed,preference=0):
    road=np.asarray(road,bool)
    collision=np.asarray(collision,bool)
    speed=np.asarray(speed,float)
    safe=~road & ~collision
    if safe[0]:
        return int(preference) if safe[preference] else 0
    if safe.any():
        return int(np.flatnonzero(safe)[0])
    if collision[0]:
        costs=np.where((~road | road[0]) & collision,speed,np.inf)
        j=int(np.argmin(costs))
        if costs[j]<=speed[0]-1.:
            return j
    return 0
