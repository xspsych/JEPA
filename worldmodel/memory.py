"""Frozen, source-addressed curation artifacts. No artifact is new measured data."""
from dataclasses import dataclass, asdict, replace
import json
from .backend import fingerprint
from .events import ProtocolError
from .model import replay, forecast


@dataclass(frozen=True)
class MemoryItem:
    kind: str
    sources: tuple
    payload: str
    parents: tuple = ()

    def __post_init__(self):
        if self.kind not in ("fact", "summary", "scenario", "replay_selection"):
            raise ProtocolError("Unknown artifact kind")
        object.__setattr__(self, "sources", tuple(sorted(set(tuple(r) for r in self.sources))))
        object.__setattr__(self, "parents", tuple(self.parents))
        if type(self.payload) is not str:
            raise ProtocolError("Immutable serialized payload required")

    @property
    def identity(self):
        return fingerprint(asdict(self))


def summarize(items):
    items = tuple(items)
    if any(item.kind != "fact" for item in items):
        raise ProtocolError("Only measured facts feed this diagnostic summary")
    values = [json.loads(item.payload)["symbol"] for item in items]
    return MemoryItem("summary", tuple(r for item in items for r in item.sources),
                      json.dumps({"count": len(values), "ones": sum(values)}, sort_keys=True),
                      tuple(item.identity for item in items))


@dataclass(frozen=True)
class MemoryPack:
    generator: str
    generator_sources: tuple
    cutoff: int
    items: tuple
    compiled_for: str
    index_version: str = "source_index_v1"

    def __post_init__(self):
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "generator_sources", tuple(tuple(r) for r in self.generator_sources))
        if any(type(item) is not MemoryItem for item in self.items):
            raise ProtocolError("Memory items must be immutable")

    @property
    def identity(self):
        return fingerprint(asdict(self))

    @property
    def dependencies(self):
        return tuple(sorted(set(self.generator_sources) |
                            {r for item in self.items for r in item.sources}))

    def compile_for(self, model):
        # This prototype has a source index, not learned embeddings.
        return replace(self, compiled_for=model.identity)

    def replay_selection(self):
        for item in self.items:
            if item.kind == "replay_selection":
                return json.loads(item.payload)
        return None

    def retrieve(self, log, query_cutoff):
        if not log.valid(self.dependencies):
            raise ProtocolError("Memory source revision has been superseded")
        return tuple(item for item in self.items
                     if all(log.lookup(ref).available <= query_cutoff for ref in item.sources))


def empty_pack(model):
    return MemoryPack("none", (), 0, (), model.identity)


def curate(checkpoint, events, cutoff):
    """Frozen inference: real facts, a derived summary, and two prospective branches."""
    facts = tuple(MemoryItem("fact", (e.ref,), json.dumps(
        {"event_id": e.event_id, "symbol": e.symbol}, sort_keys=True))
        for e in events if e.kind == "measured")
    sources = tuple(e.ref for e in events)
    items = list(facts)
    if facts:
        items.append(summarize(facts))
    belief = replay(checkpoint.model, events)
    for action in ("hold", "flip"):
        law = forecast(checkpoint.model, belief, (action,))
        payload = json.dumps({"query_kind": "prospective_scenario", "action": action,
                              "pseudo_label": True, "generator": checkpoint.identity,
                              "probabilities": [[list(path), str(p)] for path, p in law]},
                             sort_keys=True)
        items.append(MemoryItem("scenario", sources + checkpoint.dependencies, payload))
    return MemoryPack(checkpoint.identity, checkpoint.dependencies, cutoff,
                      tuple(items), checkpoint.model.identity)
