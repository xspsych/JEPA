"""Append-only, single-instance event history with explicit revisions."""
from dataclasses import dataclass
import json

Ref = tuple[str, int]


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class Event:
    event_id: str
    step: int
    available: int
    action: str
    symbol: int | None
    revision: int = 1
    kind: str = "measured"
    instance: str = "demo"

    def __post_init__(self):
        for value in (self.step, self.available, self.revision):
            if type(value) is not int or value < 1:
                raise ProtocolError("Positive integer clocks and revisions required")
        if not self.event_id or not self.instance or self.available < self.step:
            raise ProtocolError("Invalid identity or event clock")
        self._check_payload()

    def _check_payload(self):
        if self.action not in ("hold", "flip"):
            raise ProtocolError("Unregistered action")
        if self.kind not in ("measured", "missing", "withdrawn"):
            raise ProtocolError("Generated/inferred observations are not real events")
        if self.kind == "measured":
            if type(self.symbol) is not int or self.symbol not in (0, 1):
                raise ProtocolError("A real binary measurement is required")
        elif self.symbol is not None:
            raise ProtocolError("Missing/withdrawn readings cannot carry a value")

    @property
    def ref(self) -> Ref:
        return self.event_id, self.revision


@dataclass(frozen=True)
class DomainEvent(Event):
    """Immutable JSON observation; value returns an independent decoded copy."""
    symbol: str | None

    def _check_payload(self):
        if not isinstance(self.action, str) or not self.action:
            raise ProtocolError("A named action is required")
        if self.kind == "measured" and isinstance(self.symbol, str) and self.value is not None:
            return
        if self.kind in ("missing", "withdrawn") and self.symbol is None:
            return
        raise ProtocolError("Invalid domain observation")

    @property
    def value(self):
        return None if self.symbol is None else json.loads(self.symbol)


class EventLog:
    def __init__(self, instance="demo", max_steps=64, event_type=Event):
        self.instance = instance
        self.max_steps = max_steps
        self.event_type = event_type
        self._records: list[Event] = []

    @property
    def records(self):
        return tuple(self._records)

    @property
    def now(self):
        return self._records[-1].available if self._records else 0

    def lookup(self, ref: Ref):
        for event in self._records:
            if event.ref == ref:
                return event
        raise ProtocolError(f"Unknown source {ref}")

    def view(self, cutoff=None):
        cutoff = self.now if cutoff is None else cutoff
        latest = {}
        for event in self._records:
            if event.available <= cutoff:
                latest[event.event_id] = event
        return tuple(sorted(latest.values(), key=lambda e: e.step))

    def valid(self, refs):
        current = {e.ref for e in self.view()}
        return all(ref in current for ref in refs)

    def append(self, event: Event):
        if type(event) is not self.event_type or event.instance != self.instance:
            raise ProtocolError("Wrong event type or instance")
        for old in self._records:
            if old.ref == event.ref:
                if old == event:
                    return False  # Idempotent transport duplicate, not extra evidence.
                raise ProtocolError("Conflicting duplicate revision")
        if event.available <= self.now:
            raise ProtocolError("Availability clock must increase")
        view = self.view()
        previous = next((e for e in view if e.event_id == event.event_id), None)
        if previous:
            if (event.step, event.action) != (previous.step, previous.action):
                raise ProtocolError("A revision cannot rewrite the executed action or step")
            if event.revision != previous.revision + 1:
                raise ProtocolError("Revision chain is not contiguous")
        elif (event.revision != 1 or event.kind == "withdrawn"
              or event.step != len(view) + 1 or event.step > self.max_steps):
            raise ProtocolError("Register missing steps explicitly; session limit is bounded")
        self._records.append(event)
        return True
