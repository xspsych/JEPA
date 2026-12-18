"""A/B protocol state and publication authority, owned by the service process."""
from dataclasses import dataclass
from functools import wraps
from math import isfinite, log as logarithm
from threading import Lock, RLock
from .backend import fingerprint
from .calibration import CalibrationCase, assess_calibration
from .events import Event, EventLog, ProtocolError
from .model import MAX_BINARY_HORIZON, Checkpoint, replay, forecast, fit_once
from .memory import MemoryPack, empty_pack, curate


@dataclass(frozen=True)
class Bundle:
    checkpoint: Checkpoint
    memory: object
    retrieval_rule: str = "all_source_availability_before_query_v1"

    def __post_init__(self):
        if type(self.checkpoint) is not Checkpoint or type(self.memory) is not MemoryPack:
            raise ProtocolError("Immutable checkpoint and memory required")

    @property
    def identity(self):
        return fingerprint((self.checkpoint.identity, self.memory.identity, self.retrieval_rule))

    def valid(self, log):
        return (self.memory.compiled_for == self.checkpoint.model.identity
                and log.valid(self.checkpoint.dependencies + self.memory.dependencies))


@dataclass(frozen=True)
class Validation:
    bundle_id: str
    freeze_sources: tuple
    evaluation_sources: tuple
    candidate_nll: float
    incumbent_nll: float
    accepted: bool
    scored: int
    missing: int
    reason: str


@dataclass(frozen=True)
class Issued:
    query_id: str
    epoch: int
    slot: str
    bundle_id: str
    cutoff: int
    actions: tuple
    probabilities: tuple
    memory_items: tuple
    status: str
    certificate: None = None  # Empirical service never borrows the reference certificate.


@dataclass
class Slot:
    name: str
    checkpoint: Checkpoint
    phase: str = "STANDBY"
    bundle: Bundle | None = None
    train_memory: object = None
    sleep_snapshot: tuple | None = None
    freeze_records: tuple = ()
    frozen_identity: str | None = None
    validation: Validation | None = None


def worker_operation(method):
    """One inactive slot owns all candidate changes, even outside the service lock."""
    @wraps(method)
    def run(self, *args, **kwargs):
        if not self._worker_lock.acquire(blocking=False):
            raise ProtocolError("Inactive slot is busy")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._worker_lock.release()
    return run


def model_forecast(model, history, actions):
    return forecast(model, replay(model, history), actions)


def _reference_cases(checkpoints, prefix, fresh, engine=None):
    """Reconstruct reference predictions on the prefix that preceded each outcome."""
    history = list(prefix)
    cutoff = max((e.available for e in prefix), default=0)
    cases = []
    for event in fresh:
        losses = [None, None]
        if event.kind == "measured":
            for i, checkpoint in enumerate(checkpoints):
                model = checkpoint.model
                if engine is None:
                    law = dict(model_forecast(model, history, (event.action,)))
                    losses[i] = -logarithm(float(law[(event.symbol,)]))
                else:
                    losses[i] = engine.loss(engine.forecast(model, history, (event.action,)), event)
        cases.append(CalibrationCase(event.event_id, cutoff, event.available, event.kind == "measured", *losses))
        history.append(event)
        cutoff = event.available
    return cases


def score_candidates(checkpoints, prefix, fresh, engine=None):
    """Mean candidate and incumbent losses on a prequential reference replay."""
    result = assess_calibration(_reference_cases(checkpoints, prefix, fresh, engine), min_pairs=1)
    if not result.scored:
        raise ProtocolError("Need a fresh, mature evaluation block")
    return result.candidate_loss, result.incumbent_loss


class Supervisor:
    """The caller can drive candidate operations on a separate worker thread.

    Call begin_sleep / finish_sleep separately to interleave real input and service.
    Rebuild uses complete bounded history; no finite-history approximation is claimed.
    """
    def __init__(self, checkpoint=None, *, max_steps=64, admission_slack=0.5, min_validation=2, domain=None,
                 sleep_replay="off", replay_windows=3, replay_seed=0):
        if (type(min_validation) is not int or min_validation < 2 or not isfinite(admission_slack)
                or admission_slack < 0 or (domain is None and admission_slack > 1)):
            raise ProtocolError("Invalid diagnostic admission settings")
        from .domains import DomainEngine
        from .sleep_replay import check_replay_config
        self.engine = DomainEngine(domain) if domain is not None else None
        check_replay_config(self.engine, sleep_replay, replay_windows, replay_seed)
        self.sleep_replay, self.replay_windows, self.replay_seed = sleep_replay, replay_windows, replay_seed
        self.actions = self.engine.actions if self.engine else ("hold", "flip")
        self.log = EventLog(max_steps=max_steps, event_type=self.engine.event_type if self.engine else Event)
        checkpoint = checkpoint or (self.engine.initial() if self.engine else Checkpoint())
        initial = Bundle(checkpoint, empty_pack(checkpoint.model))
        self.slots = [Slot("A", checkpoint, "SERVE", initial, frozen_identity=initial.identity),
                      Slot("B", checkpoint)]
        self.active = 0
        self.epoch = 0
        self.admission_slack = admission_slack
        self.min_validation = min_validation
        self._issued = {}
        self.trace = []
        self._lock = RLock()
        self._worker_lock = Lock()
        self._record("bootstrap")

    @property
    def serving(self):
        return self.slots[self.active]

    @property
    def worker(self):
        return self.slots[1-self.active]

    @property
    def issued(self):
        with self._lock:
            return tuple(self._issued.values())

    def _record(self, operation):
        self.trace.append({"operation": operation, "epoch": self.epoch, "cutoff": self.log.now,
                           "active": self.serving.name,
                           "phases": {s.name: s.phase for s in self.slots}})

    def _require(self, phase):
        if self.worker.phase != phase or self.serving.phase != "SERVE":
            raise ProtocolError(f"Inactive slot must be {phase}")
        return self.worker

    def _check_candidate(self, slot):
        if not self.log.valid(slot.checkpoint.dependencies):
            raise ProtocolError("Training source invalidated: clean-origin repair required")
        if slot.train_memory and not self.log.valid(slot.train_memory.dependencies):
            raise ProtocolError("Sleep artifact source invalidated")

    def _compute(self, operation, function, *inputs):
        return function(*inputs)

    def _serving_law(self, model, history, actions):
        return self._forecast_function(model, history, actions)

    @property
    def _forecast_function(self):
        return self.engine.forecast if self.engine else model_forecast

    @property
    def _replay_function(self):
        return self.engine.replay if self.engine else replay

    def _validation_cases(self, checkpoints, history, fresh):
        return self._compute("validate", _reference_cases, checkpoints, history, fresh, self.engine)

    def ingest(self, event):
        with self._lock:
            added = self.log.append(event)
            if added:
                self._record("ingest_revision" if event.revision > 1 else "ingest")
            return added

    def _serving_status(self):
        slot = self.serving
        if slot.bundle.identity != slot.frozen_identity or slot.bundle.checkpoint != slot.checkpoint:
            return "UNDETERMINED_BUNDLE_CHANGED"
        if not slot.bundle.valid(self.log):
            return "UNDETERMINED_SOURCE_INVALID"
        return "EMPIRICAL_ONLY"

    def predict(self, query_id, actions=("hold",), *, expected_epoch=None):
        with self._lock:
            if not query_id or query_id in self._issued:
                raise ProtocolError("Published query identity cannot be reused")
            if expected_epoch is not None and expected_epoch != self.epoch:
                raise ProtocolError("Stale publisher epoch")
            actions = tuple(actions)
            bundle = self.serving.bundle
            if (not 1 <= len(actions) <= (self.engine.max_horizon if self.engine else MAX_BINARY_HORIZON)
                    or any(a not in self.actions for a in actions)):
                raise ProtocolError("Query outside registered inputs/horizon")
            status = self._serving_status()
            law, items = (), ()
            if status == "EMPIRICAL_ONLY":
                law = self._serving_law(bundle.checkpoint.model, self.log.view(), actions)
                items = tuple(i.identity for i in bundle.memory.retrieve(self.log, self.log.now))
            result = Issued(query_id, self.epoch, self.serving.name, bundle.identity,
                            self.log.now, actions, law, items, status)
            self._issued[query_id] = result
            return result

    @worker_operation
    def begin_cycle(self):
        with self._lock:
            slot = self._require("STANDBY")
            slot.checkpoint = self.serving.checkpoint  # The entire accepted checkpoint.
            slot.bundle = None
            slot.train_memory = None
            slot.validation = None
            slot.frozen_identity = None
            slot.phase = "TRAIN"
            self._record("begin_cycle")

    def _fit(self, clean_checkpoint, *, repair):
        with self._lock:
            slot = self._require("TRAIN")
            if repair:
                if not self.log.valid(clean_checkpoint.dependencies):
                    raise ProtocolError("Repair origin itself depends on invalidated data")
                origin = clean_checkpoint
            else:
                self._check_candidate(slot)
                origin = slot.checkpoint
            events = self.log.view()
        fitted = self._compute("repair" if repair else "train", self.engine.fit if self.engine else fit_once,
                               origin, events)
        with self._lock:
            if not self.log.valid(fitted.dependencies):
                raise ProtocolError("Source revised during fitting; result discarded")
            if repair:
                slot.train_memory = None
            else:
                self._check_candidate(slot)
            slot.checkpoint = fitted
            self._record("repair_from_clean_checkpoint" if repair else "train_real_observations")
            return fitted

    @worker_operation
    def train(self):
        return self._fit(None, repair=False)

    @worker_operation
    def repair_from(self, clean_checkpoint):
        return self._fit(clean_checkpoint, repair=True)

    @worker_operation
    def begin_sleep(self):
        with self._lock:
            slot = self._require("TRAIN")
            self._check_candidate(slot)
            slot.sleep_snapshot = (slot.checkpoint, self.log.view(), self.log.now,
                                   slot.checkpoint.identity)
            slot.phase = "SLEEP_CURATE"
            self._record("begin_sleep")

    @worker_operation
    def finish_sleep(self):
        with self._lock:
            slot = self._require("SLEEP_CURATE")
            checkpoint, events, cutoff, identity = slot.sleep_snapshot
            if slot.checkpoint.identity != identity:
                raise ProtocolError("Checkpoint changed during sleep")
            if not self.log.valid(tuple(e.ref for e in events) + checkpoint.dependencies):
                raise ProtocolError("Source revision invalidated the sleeping snapshot")
        if self.sleep_replay == "off":
            pack = self._compute("curate", self.engine.curate if self.engine else curate, checkpoint, events, cutoff)
        else:
            from .sleep_replay import curate_replay
            pack = self._compute("curate", curate_replay, self.engine, checkpoint, events, cutoff,
                                 self.sleep_replay, self.replay_windows, self.replay_seed)
        with self._lock:
            if slot.checkpoint.identity != identity:
                raise ProtocolError("Curation changed training state")
            if not self.log.valid(pack.dependencies):
                raise ProtocolError("Source revised during curation; result discarded")
            slot.train_memory = pack
            slot.sleep_snapshot = None
            slot.phase = "TRAIN"
            self._record("finish_sleep")
            return pack

    @worker_operation
    def wake_replay(self):
        with self._lock:
            slot = self._require("TRAIN")
            self._check_candidate(slot)
            pack = slot.train_memory
            origin = slot.checkpoint
            selection = pack.replay_selection() if pack is not None else None
            if selection is None or pack.generator != origin.identity:
                raise ProtocolError("Wake replay needs the matching frozen sleep selection")
            refs = frozenset(tuple(ref) for ref in selection["selected_refs"])
            if not refs:
                return origin
            events = self.log.view(pack.cutoff)
            if not refs.issubset(e.ref for e in events if e.kind == "measured"):
                raise ProtocolError("Replay targets must be measured revisions in the sleeping prefix")
        fitted = self._compute("wake_replay", self.engine.fit if self.engine else fit_once, origin, events, refs)
        with self._lock:
            self._check_candidate(slot)
            if not self.log.valid(fitted.dependencies):
                raise ProtocolError("Source revised during wake replay")
            slot.checkpoint = fitted
            self._record("wake_replay_real_targets")
            return fitted

    @worker_operation
    def abort_sleep(self):
        with self._lock:
            slot = self._require("SLEEP_CURATE")
            slot.checkpoint = slot.sleep_snapshot[0]
            slot.sleep_snapshot, slot.train_memory = None, None
            slot.phase = "TRAIN"
            self._record("abort_sleep")

    @worker_operation
    def freeze(self):
        with self._lock:
            slot = self._require("TRAIN")
            self._check_candidate(slot)
            memory = (slot.train_memory.compile_for(slot.checkpoint.model) if slot.train_memory
                      else empty_pack(slot.checkpoint.model))
            slot.bundle = Bundle(slot.checkpoint, memory)
            slot.frozen_identity = slot.bundle.identity
            slot.freeze_records = self.log.records
            slot.validation = None
            slot.phase = "VALIDATE"
            self._record("freeze_final_bundle")
            return slot.bundle

    def _frozen_valid(self, slot):
        if (slot.bundle is None or slot.bundle.identity != slot.frozen_identity
                or slot.bundle.checkpoint != slot.checkpoint or not slot.bundle.valid(self.log)):
            raise ProtocolError("Final bundle changed or a source was revoked")
        if not self.log.valid(tuple(e.ref for e in self._freeze_view(slot))):
            raise ProtocolError("Evaluation prefix was revised; restart candidate evaluation")

    @staticmethod
    def _freeze_view(slot):
        latest = {}
        for event in slot.freeze_records:
            latest[event.event_id] = event
        return tuple(sorted(latest.values(), key=lambda e: e.step))

    @worker_operation
    def validate(self):
        with self._lock:
            slot = self._require("VALIDATE")
            self._frozen_valid(slot)
            history = self._freeze_view(slot)
            fresh = self.log.records[len(slot.freeze_records):]
            if any(e.revision != 1 or e.step <= len(history) for e in fresh):
                raise ProtocolError("Evaluation block contains a revision; restart evaluation")
            count = sum(e.kind == "measured" for e in fresh)
            if count < self.min_validation:
                raise ProtocolError("Need a fresh, mature evaluation block")
            checkpoints = slot.checkpoint, self.serving.checkpoint
            slack = self.admission_slack
        decision = assess_calibration(self._validation_cases(checkpoints, history, fresh),
                                      min_pairs=self.min_validation, slack=slack)
        if decision.scored != count:
            raise ProtocolError("Incomplete paired evidence for the measured evaluation block")
        with self._lock:
            self._frozen_valid(slot)
            if not self.log.valid(tuple(e.ref for e in fresh)):
                raise ProtocolError("Evaluation block revised during scoring")
            slot.validation = Validation(slot.bundle.identity,
                                         tuple(e.ref for e in self._freeze_view(slot)),
                                         tuple(e.ref for e in fresh), decision.candidate_loss,
                                         decision.incumbent_loss, decision.accepted, decision.scored,
                                         decision.missing, decision.reason)
            slot.phase = "REBUILD" if slot.validation.accepted else "REJECTED"
            self._record("validate_accepted" if slot.validation.accepted else "validate_rejected")
            return slot.validation

    @worker_operation
    def handoff(self, *, retain_incumbent=False):
        with self._lock:
            if retain_incumbent:
                slot = self._require("REJECTED")
                if self._serving_status() != "EMPIRICAL_ONLY" or not slot.validation or slot.validation.accepted:
                    raise ProtocolError("A current incumbent and a rejected candidate are required")
                approved = self.serving.bundle
            else:
                slot = self._require("REBUILD")
                self._frozen_valid(slot)
                record = slot.validation
                if (not record or not record.accepted or record.bundle_id != slot.bundle.identity
                        or not self.log.valid(record.freeze_sources + record.evaluation_sources)):
                    raise ProtocolError("No current approval for this exact package")
                approved = slot.bundle
            # Complete recovery is computed before committing the publisher change.
            belief = self._compute("recover", self._replay_function, approved.checkpoint.model, self.log.view())
            if belief is None:
                raise ProtocolError("Cannot recover current state")
            previous = self.serving
            if retain_incumbent:
                # The rejected model and its sleep memory must never become the serving package.
                slot.checkpoint, slot.bundle, slot.frozen_identity = approved.checkpoint, approved, approved.identity
                slot.train_memory = slot.sleep_snapshot = None
                slot.freeze_records = ()
                slot.validation = None
            previous.phase = "STANDBY"
            slot.phase = "SERVE"
            self.active = 1-self.active
            self.epoch += 1
            previous.checkpoint = slot.checkpoint  # Includes all training statistics/lineage.
            self._record("handoff_retained_incumbent" if retain_incumbent else "handoff")
            return belief

    @worker_operation
    def discard_candidate(self):
        with self._lock:
            if self.worker.phase not in ("TRAIN", "VALIDATE", "REBUILD", "REJECTED"):
                raise ProtocolError("Abort sleep explicitly before discarding")
            self.worker.phase = "STANDBY"
            self.worker.bundle = None
            self.worker.validation = None
            self._record("discard_candidate")
