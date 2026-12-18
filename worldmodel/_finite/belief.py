"""Separate candidate inference and conservative audit filtering; no history buffers."""
from dataclasses import dataclass
from fractions import Fraction as F
from .numerics import (vector, normalize, quantize, upper_grid, weights_after,
                       initial_condition, condition)

@dataclass(frozen=True)
class FiniteBelief:
    probability: tuple | None
    bits: int | None

    @classmethod
    def start(cls, probability, size, bits=48):
        p,_=quantize(vector(probability,size),bits)
        return cls(p,bits)

    def advance(self, kernel, symbol):
        if self.probability is None:
            return self
        p=normalize(weights_after(self.probability,kernel,symbol))
        if p is None:
            return FiniteBelief(None,self.bits)
        return FiniteBelief(quantize(p,self.bits)[0],self.bits)

@dataclass(frozen=True)
class AuditLedger:
    probability: tuple | None
    tv_upper: F
    bits: int | None
    blocked_reason: str | None
    evidence_mass: F | None=None
    evidence_lower: F | None=None
    rounding_tv: F=F(0)

    @classmethod
    def start(cls, evidence, likelihood, likelihood_kind='declared_exact', bits=48):
        if likelihood_kind!='declared_exact':
            return cls(None,F(1),bits,'Sensor likelihood has no validated uncertainty bound')
        p,e,z,lower=initial_condition(evidence.initial,likelihood,evidence.initial_radius)
        return cls._store(p,e,z,lower,bits)

    @classmethod
    def _store(cls, p, e, z, lower, bits):
        if p is None or lower<=0:
            return cls(None,F(1),bits,'Conditioning event lacks positive evidence lower bound',z,lower)
        q,rounding=quantize(p,bits)
        return cls(q,upper_grid(e+rounding,bits),bits,None,z,lower,rounding)

    def invalidate(self, reason):
        return AuditLedger(None,F(1),self.bits,reason)

    def advance(self, evidence, action, symbol):
        if self.blocked_reason:
            return self
        if evidence.missingness!='known_ignorable':
            return self.invalidate('Availability mechanism has no validated bound, including observed values')
        predicted=min(F(1),self.tv_upper+evidence.radius(action))
        weights=weights_after(self.probability,evidence.dynamics.table(action),symbol)
        if symbol is None:
            p,rounding=quantize(weights,self.bits)
            return AuditLedger(p,upper_grid(predicted+rounding,self.bits),self.bits,None,
                               None,None,rounding)
        p,e,z,lower=condition(weights,predicted)
        return self._store(p,e,z,lower,self.bits)
