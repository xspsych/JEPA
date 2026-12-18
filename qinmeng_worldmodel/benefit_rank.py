"""Select complementary trajectory proposals from same-frame, sensor-only evidence."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import numpy as np

from . import trajectory_value as tv


@lru_cache(maxsize=16)
def subsets(n,k):
    if not 1<=k<=n:
        raise ValueError("Expected a nonempty subset of available alternatives")
    a=np.array(list(combinations(range(n),k)),dtype=np.int32)
    a.setflags(write=False)
    return a


def maximize_coverage(rewards, weights, k, chunk=1024):
    """Exact weighted maximum over k-element sets, in lexicographic tie order.

    rewards has one row per training scenario and one column per alternative.
    weights maps a batch of sensor observations to distributions over scenarios.
    Returned indices are zero based and exclude the keep action.
    """
    rewards=np.asarray(rewards,dtype=np.float64)
    weights=np.asarray(weights,dtype=np.float64)
    if (rewards.ndim!=2 or weights.ndim!=2 or weights.shape[1]!=len(rewards)
        or not len(weights) or not np.isfinite(weights).all() or not np.isfinite(rewards).all()
        or np.any(rewards<0.) or np.any(weights<0.) or np.any(weights.sum(1)<=0) or chunk<=0):
        raise ValueError("Expected nonnegative compatible gains and nonempty attention weights")
    weights=weights/weights.sum(1,keepdims=True)
    choices=subsets(rewards.shape[1],k)
    winners=np.zeros(len(weights),dtype=int)
    high=np.full(len(weights),-np.inf)
    for start in range(0,len(choices),chunk):
        block=choices[start:start+chunk]
        profiles=np.take(rewards,block[:,0],axis=1)
        for i in range(1,k):
            np.maximum(profiles,np.take(rewards,block[:,i],axis=1),out=profiles)
        scores=weights@profiles
        offsets=scores.argmax(axis=1)
        best=scores[np.arange(len(scores)),offsets]
        improve=best>high
        high[improve]=best[improve]
        winners[improve]=start+offsets[improve]
    return choices[winners].copy(),high


def sensor_inputs(paths,camera,history):
    """One descriptor per trajectory pair and a scene descriptor invariant to option order."""
    state=tv.descriptors(paths,camera,history)
    pairs=tv.pairs(state,paths,np.zeros(24,dtype=int),np.arange(1,25))
    # Candidate dispersion summarizes which parts of the observed surface are reachable.
    delta=state[:,1:]-state[:,:1]
    scene=np.concatenate([state[:,0],delta.min(1),delta.max(1)],axis=1)
    return pairs,scene


def neighbor_weights(train_leaves,query_leaves,mass):
    """Mean of within-leaf distributions. A query never sees labels from its peers."""
    train=np.asarray(train_leaves)
    query=np.asarray(query_leaves)
    mass=np.asarray(mass,float)
    if (train.ndim!=2 or query.ndim!=2 or train.shape[1]!=query.shape[1] or not train.shape[1]
        or mass.shape!=(len(train),) or not np.isfinite(mass).all() or (mass<=0.).any()):
        raise ValueError("Invalid forest support")
    w=np.zeros((len(query),len(train)),float)
    for leaf,hit in zip(train.T,query.T,strict=True):
        match=(hit[:,None]==leaf[None,:])*mass[None,:]
        totals=match.sum(1,keepdims=True)
        if (totals==0.).any():
            raise ValueError("Unseen leaf: the index and forest must have the same training roots")
        w+=match/totals
    return w/train.shape[1]


def top_indices(scores,k):
    if not np.isfinite(scores).all() or not 1<=k<=scores.shape[1]:
        raise ValueError("Expected finite scores and a valid shortlist size")
    return np.argsort(-scores,axis=1,kind="stable")[:,:k]


def policy(shortlist,events,risk,limit=.05):
    """Keep the default unless an eligible candidate has a strictly better signal."""
    n=len(events)
    tv.finite("event forecasts",events,(n,24,4))
    tv.finite("incremental risks",risk,(n,24,4))
    if (np.any((events<0)|(events>1.+1.e-10)) or np.any((risk<0)|(risk>1.+1.e-10))
        or not 0<=limit<=1):
        raise ValueError("Risk and event probabilities must be between zero and one")
    ids=np.asarray(shortlist)
    if (ids.ndim!=2 or ids.shape[0]!=n or not ids.shape[1] or ids.dtype.kind not in "iu"
        or np.any((ids<0)|(ids>=24)) or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0)):
        raise ValueError("Invalid or repeated candidate indices")
    eligible=np.zeros((n,25),bool)
    eligible[:,0]=True
    eligible[np.arange(n)[:,None],ids+1]=True
    eligible[:,1:] &= risk.max(axis=-1)<=limit
    score=np.zeros((n,25),float)
    score[:,1:]=events[:,:,0]-events[:,:,1]
    chosen=np.where(eligible,score,-np.inf).argmax(1)
    return tv.Proposal(chosen,score[np.arange(n),chosen],eligible,score)


@dataclass
class Ranker:
    point: object
    context: object
    leaves: np.ndarray
    mass: np.ndarray
    reward: np.ndarray

    def predict(self,paths,camera,history,sizes=(1,3,5)):
        features,scene=sensor_inputs(paths,camera,history)
        prob=self.point.predict(features.reshape(-1,features.shape[2])).reshape(len(paths),24,4)
        attention=neighbor_weights(self.leaves,self.context.apply(scene),self.mass)
        sets={}
        for k in sizes:
            fixed,_=maximize_coverage(self.reward,self.mass[None,:],k)
            varying,_=maximize_coverage(self.reward,attention,k)
            sets[k]={"fixed":np.repeat(fixed,len(paths),axis=0),"cover":varying,
                     "benefit":top_indices(prob[:,:,0],k),"list":top_indices(prob[:,:,2],k),
                     "gain":top_indices(prob[:,:,3],k)}
        return prob,sets
