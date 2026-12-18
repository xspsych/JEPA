"""Cross-drive event retrieval with a fixed number of distinct source identities."""
import numpy as np
from scipy.spatial import cKDTree


def key(x,group=False,environment=False):
    """V2 state layout. Keep the physical scales fixed across calibration and test."""
    if x.ndim!=2 or x.shape[1]!=36 or not np.isfinite(x).all():
        raise ValueError("Expected 36 finite state components per encounter")
    parts = [x[:,[0,1,2,3,29,35]]/[4.,.8,2.,1.,1.5,.12]]
    if group:
        parts.extend([x[:,18:20]/[2.,.6],x[:,20:23]*2.5])
    if environment:
        parts.extend([x[:,5:10]/[1.,2.,.3,2.,2.],x[:,10:14]/[25.,20.,4.,8.],
                      x[:,24:29]/[12.,2.,.7,8.,8.],x[:,30:32]/[5.,2.]])
    return np.clip(np.column_stack(parts),-8.,8.)


def nearest(keys,actors,queries,k=48):
    """Expand the search if repeated observations would consume the neighbor budget."""
    _,labels = np.unique(actors,return_inverse=True)
    if k<1 or len(keys)!=len(actors) or len(np.unique(actors))<k:
        raise ValueError("Insufficient source identities")
    tree = cKDTree(keys)
    result = np.empty((len(queries),k),int)
    remaining = np.arange(len(queries))
    limit = min(2*k,len(keys))
    while len(remaining):
        ids = tree.query(queries[remaining],k=list(range(1,limit+1)),workers=2)[1]
        lbl = labels[ids]
        order = np.argsort(lbl,axis=1,kind="stable")
        ordered = np.take_along_axis(lbl,order,axis=1)
        order[:,1:][ordered[:,1:]==ordered[:,:-1]] = limit
        positions = np.sort(order,axis=1)[:,:k]
        enough = positions[:,-1]<limit
        result[remaining[enough]] = np.take_along_axis(ids[enough],positions[enough],axis=1)
        remaining = remaining[~enough]
        if len(remaining) and limit==len(keys):
            raise ValueError("Distinct actor retrieval failed")
        limit = min(limit*2,len(keys))
    return result


def pooled(keys,actors,queries):
    ids = nearest(keys,actors,queries)
    squared = np.sum((keys[ids]-queries[:,None])**2,axis=2)
    # A local bandwidth handles both crowded and sparse portions of the state space.
    scale = np.maximum(np.median(squared,axis=1,keepdims=True),1.e-6)
    weights = np.exp(-(squared-squared[:,:1])/scale)
    return ids,weights/weights.sum(axis=1,keepdims=True)
