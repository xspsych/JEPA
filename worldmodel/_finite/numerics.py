"""Exact finite probability operations and conservative bounded-precision storage."""
from collections import defaultdict
from fractions import Fraction as F
from math import isqrt
import hashlib
import json

def integer(x, name, minimum=0, maximum=None):
    if type(x) is not int or x < minimum or (maximum is not None and x > maximum):
        raise ValueError(f'Invalid {name}')
    return x

def rational(x):
    if isinstance(x, bool) or not isinstance(x, (str, int, F)):
        raise ValueError('Exact rational strings or integers required')
    result = F(x)
    if result < 0:
        raise ValueError('Negative probability or error')
    return result

def vector(xs, n):
    if len(xs) != n:
        raise ValueError('Probability dimension mismatch')
    result = tuple(rational(v) for v in xs)
    if sum(result) != 1:
        raise ValueError('Probabilities must sum to one')
    return result

def tv(p, q):
    if len(p) != len(q):
        raise ValueError('TV dimension mismatch')
    return sum((abs(x-y) for x,y in zip(p,q)), F(0))/2

def normalize(weights):
    z = sum(weights)
    return tuple(v/z for v in weights) if z else None

def push(probability, mapping, size):
    result = [F(0)]*size
    for i,v in enumerate(probability):
        result[mapping[i]] += v
    return tuple(result)

def quantize(probability, bits):
    if bits is None:
        return tuple(probability), F(0)
    integer(bits, 'precision bits', 8, 64)
    scale = 1 << bits
    first = [F((v.numerator*scale)//v.denominator, scale) for v in probability[:-1]]
    result = tuple(first + [1-sum(first)])
    error = tv(probability,result)
    if error > F(len(probability)-1,scale):
        raise AssertionError('Probability rounding bound failed')
    return result,error

def upper_grid(value, bits):
    value=rational(value)
    value = min(F(1),value)
    if bits is None:
        return value
    integer(bits,'precision bits',8,64)
    scale = 1 << bits
    return min(F(1),F((value.numerator*scale + value.denominator-1)//value.denominator, scale))

def condition(weights, error, maximum=F(1)):
    z = sum(weights)
    lower = max(F(0),z-maximum*error)
    posterior = normalize(weights)
    radius = min(F(1),maximum*error/z) if lower else F(1)
    return posterior,radius,z,lower

def initial_condition(prior, likelihood, error):
    likelihood = tuple(rational(x) for x in likelihood)
    if len(prior)!=len(likelihood) or any(x>1 for x in likelihood):
        raise ValueError('Invalid discrete sensor likelihood')
    if len(set(likelihood))==1 and likelihood[0]>0:
        return tuple(prior),error,likelihood[0],likelihood[0]
    return condition([p*l for p,l in zip(prior,likelihood)],error,max(likelihood))

def weights_after(probability, kernel, observation):
    n = len(probability)
    return tuple(sum((probability[i]*(sum(kernel[i][j]) if observation is None else kernel[i][j][observation])
                      for i in range(n)), F(0)) for j in range(n))

def path_laws(kernels, prior):
    """Joint path laws for a specified open-loop sequence of joint kernels."""
    current = {(i,()):p for i,p in enumerate(prior) if p}
    laws=[]
    for kernel in kernels:
        nxt=defaultdict(F)
        for (i,path),mass in current.items():
            for j,row in enumerate(kernel[i]):
                for y,p in enumerate(row):
                    if p:
                        nxt[(j,path+(y,))] += mass*p
        law=defaultdict(F)
        for (_,path),mass in nxt.items():
            law[path] += mass
        laws.append(dict(law));current=nxt
    return tuple(laws)

def law_tv(a,b):
    keys=sorted(set(a)|set(b))
    return tv([a.get(k,F(0)) for k in keys],[b.get(k,F(0)) for k in keys])

def tv_radius(n, alphabet, family, alpha):
    integer(n,'draws',1);integer(alphabet,'alphabet',1);integer(family,'family',1)
    alpha=rational(alpha)
    if not 0<alpha<1:
        raise ValueError('Failure probability must be in (0,1)')
    if alphabet==1:
        return F(0)
    k=0
    while F(family,1<<k)>alpha:
        k+=1
    value=F(alphabet+k,2*n);scale=1<<40
    root=isqrt(value.numerator*scale*scale//value.denominator)
    if root*root*value.denominator<value.numerator*scale*scale:
        root+=1
    return min(F(1),F(root,scale))

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str,
                                     allow_nan=False,separators=(',',':')).encode()).hexdigest()
