"""Adjust joint speed and lateral probabilities using the actor's resolved response history."""
import numpy as np

# Index is three times the longitudinal state plus the lateral state.
BRANCHES = np.arange(9)
MARGINALS = np.column_stack([BRANCHES//3==0,BRANCHES//3==2,BRANCHES%3!=1]).astype(float)


def branch(xy, initial_speed):
    """Longitudinal [slow,steady,fast], lateral [right,center,left]."""
    speed_delta = np.linalg.norm(xy[:,1]-xy[:,0],axis=1)-initial_speed
    y = xy[:,1,1]
    longitudinal = 1+(speed_delta>1.5).astype(int)-(speed_delta< -1.5)
    lateral = 1+(y>1.5).astype(int)-(y< -1.5)
    return 3*longitudinal+lateral


def regime(situation):
    _,gap,closing,seen,_,_,_ = situation.T
    return (seen>0).astype(int)+((seen>0)&(gap<20)&(closing>1.))


def retrieval(current, previous, owner, age):
    """Return one weight per episode. Controls keep the same total evidence per query."""
    n = len(current)
    if len(owner)!=len(previous) or len(age)!=len(owner) or np.any(age<=0):
        raise ValueError("Invalid episode alignment or age")
    if not np.isfinite(current).all() or not np.isfinite(previous).all() or not np.isfinite(age).all():
        raise ValueError("Nonfinite history")
    if np.any(owner<0) or np.any(owner>=n) or np.any(np.diff(owner)<0):
        raise ValueError("Expected episodes grouped by query")
    distance = ((previous-current[owner])/[4.,10.,2.,1.,6.,6.,.15])**2
    equal = regime(current)[owner]==regime(previous)
    similarity = np.exp(-.5*distance.sum(axis=1))
    similarity = np.where(equal & (similarity>=.1),similarity,0.)
    time = np.exp(-age/12.)
    matched = time*similarity
    mass = np.bincount(owner,weights=matched,minlength=n)
    def equalize(raw):
        by_query = np.bincount(owner,weights=raw,minlength=n)
        return raw*(mass[owner]/np.maximum(by_query[owner],1.e-15))
    shuffled = similarity.copy()
    boundaries = np.r_[0,np.flatnonzero(np.diff(owner))+1,len(owner)]
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        if right-left>1:
            shuffled[left:right] = np.roll(similarity[left:right],1)
    return dict(history=time, time=equalize(time), matched=matched, rotated=equalize(shuffled*time))


def revise(base, prior, observed, owner, weights):
    """Upweight branches that occurred more than expected. Preserve every unsupported row."""
    if base.shape[1:]!=(9,) or prior.shape!=(len(owner),9) or len(weights)!=len(owner):
        raise ValueError("Wrong number of branches or weights")
    if (np.any(weights<0) or not np.isfinite(weights).all() or np.any(observed<0) or
        np.any(observed>8) or len(observed)!=len(owner) or np.any(owner<0) or np.any(owner>=len(base))):
        raise ValueError("Invalid response indices or negative evidence")
    for dist in (base,prior):
        if np.any(dist<0) or not np.allclose(dist.sum(axis=1),1.):
            raise ValueError("Expected probability distributions")
    empirical = np.zeros_like(base,dtype=float)
    expected = np.zeros_like(empirical)
    np.add.at(empirical,(owner,observed),weights)
    np.add.at(expected,owner,weights[:,None]*prior)
    use = empirical.sum(axis=1)>0
    result = base.astype(float,copy=True)
    ratio = (2.+empirical[use])/(2.+expected[use])
    adjusted = result[use]*ratio
    result[use] = adjusted/adjusted.sum(axis=1,keepdims=True)
    return result


def optimal_mix(base, alternative, labels):
    """Least squares over the calibration set, restricted to the closed unit interval."""
    change = alternative-base
    denominator = np.sum(change**2)
    if denominator < 1.e-15:
        return 0.
    return float(np.clip(np.sum(change*(np.eye(9)[labels]-base))/denominator,0.,1.))
