"""Immutable model, input and task contracts; no learner-supplied approval flag."""
from dataclasses import dataclass
from fractions import Fraction as F
from .numerics import integer, rational, vector, fingerprint

@dataclass(frozen=True)
class KernelSet:
    actions: tuple
    observations: tuple
    tables: tuple
    state_count: int
    identity: str

    def __post_init__(self):
        # The ordinary dataclass constructor is public too: validate and detach every nested list.
        actions=tuple(self.actions);observations=tuple(self.observations)
        if (not actions or len(actions)>16 or len(set(actions))!=len(actions)
                or any(type(a) is not str or not a for a in actions)
                or not observations or len(observations)>32768
                or any(type(y) is not str or not y for y in observations)
                or len(set(observations))!=len(observations)):
            raise ValueError('Invalid action or observation alphabet')
        n=integer(self.state_count,'state count',1,256);ny=len(observations)
        if len(self.tables)!=len(actions):
            raise ValueError('Action table count mismatch')
        parsed=[]
        for rows in self.tables:
            if len(rows)!=n:
                raise ValueError('State count differs between actions')
            result=[]
            for row in rows:
                if len(row)!=n or any(len(cell)!=ny for cell in row):
                    raise ValueError('Joint kernel shape mismatch')
                flat=vector([v for cell in row for v in cell],n*ny)
                result.append(tuple(tuple(flat[j*ny:(j+1)*ny]) for j in range(n)))
            parsed.append(tuple(result))
        tables=tuple(parsed)
        if self.identity!=fingerprint((actions,observations,tables)):
            raise ValueError('Kernel content identity mismatch')
        object.__setattr__(self,'actions',actions)
        object.__setattr__(self,'observations',observations)
        object.__setattr__(self,'tables',tables)

    @classmethod
    def build(cls, tables, observations):
        actions=tuple(tables);observations=tuple(observations)
        if (not actions or len(actions)>16 or any(not isinstance(a,str) or not a for a in actions)
                or not observations or any(not isinstance(y,str) or not y for y in observations)
                or len(set(observations))!=len(observations)):
            raise ValueError('Invalid action or observation alphabet')
        n=len(tables[actions[0]]);integer(n,'state count',1,256);ny=len(observations)
        parsed=[]
        for a in actions:
            rows=tables[a]
            if len(rows)!=n:
                raise ValueError('State count differs between actions')
            result=[]
            for row in rows:
                if len(row)!=n or any(len(cell)!=ny for cell in row):
                    raise ValueError('Joint kernel shape mismatch')
                flat=vector([v for cell in row for v in cell],n*ny)
                result.append(tuple(tuple(flat[j*ny:(j+1)*ny]) for j in range(n)))
            parsed.append(tuple(result))
        parsed=tuple(parsed)
        return cls(actions,observations,parsed,n,fingerprint((actions,observations,parsed)))

    def index(self, action):
        if action not in self.actions:
            raise ValueError('Action outside registered kernel family')
        return self.actions.index(action)

    def table(self, action):
        return self.tables[self.index(action)]

@dataclass(frozen=True)
class Scope:
    identity: str
    tolerance: F=F(1,20)
    max_horizon: int=6
    metric: str='TV'
    task: str='joint_observation_path'
    input_protocol: str='fixed_action_sequence'

    def __post_init__(self):
        if not isinstance(self.identity,str) or not self.identity:
            raise ValueError('Scope identifier required')
        object.__setattr__(self,'tolerance',rational(self.tolerance))
        if self.tolerance>1:
            raise ValueError('Invalid tolerance')
        integer(self.max_horizon,'max horizon',1,6)
        if any(type(v) is not str or not v for v in (self.metric,self.task,self.input_protocol)):
            raise ValueError('Task contract fields must be nonempty strings')

@dataclass(frozen=True)
class Candidate:
    identity: str
    dynamics: KernelSet
    mapping: tuple
    provenance: str='candidate_only'

    def __post_init__(self):
        if type(self.dynamics) is not KernelSet:
            raise TypeError('A validated KernelSet is required')
        object.__setattr__(self,'mapping',tuple(self.mapping))
        if not isinstance(self.identity,str) or not self.identity:
            raise ValueError('Candidate identity required')
        if not self.mapping or any(type(v) is not int or not 0<=v<self.dynamics.state_count for v in self.mapping):
            raise ValueError('Invalid finite reference-to-candidate mapping')
        if type(self.provenance) is not str or not self.provenance:
            raise ValueError('Candidate provenance required')

@dataclass(frozen=True)
class Observation:
    step: int
    action: str
    symbol: int | None
    origin: str='measured'
    action_origin: str='external_or_recorded_history'

    def validate(self, dynamics, expected_step):
        integer(self.step,'step',1,(1<<63)-1)
        if self.step!=expected_step:
            raise ValueError('Observation out of order or replayed')
        dynamics.index(self.action)
        if self.action_origin!='external_or_recorded_history':
            raise ValueError('Action selection requires a validated exogenous or recorded-history protocol')
        if self.origin not in ('measured','missing'):
            raise ValueError('Generated/inferred observations cannot be assimilated as measurements')
        if self.origin=='missing':
            if self.symbol is not None:
                raise ValueError('Missing observation must have no value')
        else:
            integer(self.symbol,'observation symbol',0,len(dynamics.observations)-1)
