"""Service-owned state with one persistent spawn worker for candidate computation."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from os import getpid
from math import log
from dataclasses import asdict, dataclass
from threading import Event, Lock, local
from time import perf_counter_ns, process_time_ns

from .events import ProtocolError
from .calibration import CalibrationCase
from .backend import fingerprint
from .model import replay
from .rollout import capabilities, compute_scenarios, prepare_scenarios
from .runtime import Supervisor, model_forecast


@dataclass(frozen=True)
class CalibrationForecast:
    step: int
    action: str
    cutoff: int
    epoch: int
    bundle: str
    candidate_law: tuple
    incumbent_law: tuple
    incumbent_bundle: str


def _calculate(function, inputs):
    # The child receives only serialized values, never the supervisor or its log.
    start = perf_counter_ns()
    cpu_start = process_time_ns()
    result = function(*inputs)
    return result, {"worker_pid": getpid(), "started_ns": start,
                    "finished_ns": perf_counter_ns(), "cpu_ns": process_time_ns()-cpu_start}


def _run_b(connection):
    """Acknowledge receipt before computing. Only this child reads this endpoint."""
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            connection.send("received")
            try:
                reply = ("result", _calculate(*request))
            except Exception as exc:
                reply = ("error", exc)
            connection.send(reply)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class ProcessSupervisor(Supervisor):
    """A computes in the coordinator process and B in one spawned interpreter.

    Synchronous methods preserve the Supervisor contract. submit() returns a Future
    after the request snapshot is pinned. Its result includes the parent-side commit.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lifecycle = Lock()
        self._process = None
        self._channel = None
        self._wire_lock = Lock()
        self._dispatch = ThreadPoolExecutor(1, thread_name_prefix="candidate-ipc")
        self._caller = local()
        self._pending = None
        self._closed = False
        self.service_pid = getpid()
        self.process_trace = []
        self._pairs = {}
        self._calibration_bundle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lifecycle:
            self._closed = True
        self._dispatch.shutdown(wait=True)
        # Wait for a synchronous caller as well as the async dispatcher.
        with self._worker_lock, self._wire_lock:
            self._stop_b()

    def _stop_b(self):
        if self._process is not None:
            try:
                self._channel.send(None)
            except (EOFError, OSError):
                pass
            self._channel.close()
            self._process.join()
            self._process.close()
            self._process = self._channel = None

    def _start_b(self):
        ctx = get_context("spawn")
        channel, child = ctx.Pipe()
        process = ctx.Process(target=_run_b, args=(child,), name="WorldModel-B", daemon=True)
        try:
            process.start()
        except BaseException:
            channel.close()
            raise
        finally:
            child.close()
        self._process, self._channel = process, channel

    def submit(self, operation, *args):
        """Dispatch one candidate operation. Overlapping submissions fail fast."""
        if operation not in ("train", "finish_sleep", "wake_replay", "repair_from", "validate"):
            raise ProtocolError("Unsupported background operation")
        dispatched = Event()

        def coordinate():
            self._caller.dispatched = dispatched
            try:
                return getattr(self, operation)(*args)
            finally:
                del self._caller.dispatched
                dispatched.set()  # Also release the caller on a pre-dispatch error.

        with self._lifecycle:
            if self._closed:
                raise ProtocolError("Worker is closed")
            if self._pending is not None and not self._pending.done():
                raise ProtocolError("Inactive slot is busy")
            future = self._dispatch.submit(coordinate)
            self._pending = future
        dispatched.wait()
        return future

    def _compute(self, operation, function, *inputs):
        return self._on_slot(self.worker.name, operation, function, inputs)

    def _serving_law(self, model, history, actions):
        return self._on_slot(self.serving.name, "serve", self._forecast_function, (model, history, actions))

    def rollout(self, scenarios, *, snapshot_id=None, seed=0):
        """Compare open-loop futures without publishing, ingesting or changing roles."""
        if type(seed) is not int or seed < 0:
            raise ValueError("Scenario seed must be a nonnegative integer")
        if snapshot_id is not None and (not isinstance(snapshot_id, str) or not snapshot_id.strip()):
            raise ValueError("snapshot_id must be a nonempty string")
        capability = capabilities(self.engine)
        prepared = prepare_scenarios(scenarios, capability["max_horizon"])
        with self._lock:
            slot = self.serving
            history = self.log.view()
            status = self._serving_status()
            output = {"kind": "conditional_scenario", "status": status, "cutoff": self.log.now,
                      "origin_step": len(history), "model_version": slot.bundle.identity,
                      "snapshot_id": None, "seed": seed, "target": capability["target"],
                      "unit": capability["unit"], "scenarios": []}
            if status != "EMPIRICAL_ONLY":
                return output
            identity = fingerprint((slot.bundle.identity, self.log.instance, self.log.now,
                                    [asdict(e) for e in history]))
            if snapshot_id is not None and snapshot_id != identity:
                raise ProtocolError("Scenario snapshot no longer matches the current prefix or bundle")
            output["snapshot_id"] = identity
            output["scenarios"] = self._on_slot(slot.name, "rollout", compute_scenarios,
                (self.engine, slot.bundle.checkpoint.model, history, prepared, seed))
            return output

    def anticipate(self, step, action):
        """Issue a pair before the observation arrives. A later label cannot replace it."""
        with self._lock:
            slot = self._require("VALIDATE")
            self._frozen_valid(slot)
            if (not self.serving.bundle.valid(self.log)
                    or self.serving.bundle.identity != self.serving.frozen_identity
                    or self.serving.checkpoint != self.serving.bundle.checkpoint):
                raise ProtocolError("Incumbent evidence invalid; fresh comparison unavailable")
            history = self.log.view()
            if type(step) is not int or step != len(history)+1 or action not in self.actions:
                raise ProtocolError("Announce the next step and its known action before observation")
            # Each freeze creates a new Bundle object, even for identical parameters.
            if self._calibration_bundle is not slot.bundle:
                self._calibration_bundle = slot.bundle
                self._pairs = {}
            if step in self._pairs:
                if self._pairs[step].action != action:
                    raise ProtocolError("Calibration plan already issued for this step")
                return self._pairs[step]
            candidate_law = self._compute("calibration_forecast", self._forecast_function,
                                          slot.checkpoint.model, history, (action,))
            incumbent_law = self._serving_law(self.serving.checkpoint.model, history, (action,))
            pair = CalibrationForecast(step, action, self.log.now, self.epoch, slot.bundle.identity,
                                       candidate_law, incumbent_law, self.serving.bundle.identity)
            self._pairs[step] = pair
            return pair

    def _validation_cases(self, checkpoints, history, fresh):
        with self._lock:
            if self._calibration_bundle is not self.worker.bundle:
                raise ProtocolError("Candidate requires forecasts issued before observations")
            cases = []
            for event in fresh:
                pair = self._pairs.get(event.step)
                if pair is None and event.kind != "measured":
                    continue  # No paired forecast was issued for this missing observation.
                if (pair is None or pair.action != event.action or pair.cutoff >= event.available
                        or pair.bundle != self.worker.bundle.identity or pair.epoch != self.epoch
                        or pair.incumbent_bundle != self.serving.bundle.identity
                        or self.serving.checkpoint != self.serving.bundle.checkpoint):
                    raise ProtocolError("Missing matching pre-observation forecast; discard this round")
                measured = event.kind == "measured"
                losses = (None, None)
                if measured:
                    losses = tuple(self.engine.loss(law, event) if self.engine else
                                   -log(float(dict(law)[(event.symbol,)]))
                                   for law in (pair.candidate_law, pair.incumbent_law))
                cases.append(CalibrationCase(event.event_id, pair.cutoff, event.available, measured, *losses))
            return cases

    def corrected_belief(self):
        """Apply the current real-event prefix to the frozen candidate before handoff."""
        with self._lock:
            slot = self._require("VALIDATE")
            self._frozen_valid(slot)
            return self._compute("assimilate", self._replay_function, slot.checkpoint.model, self.log.view())

    def _on_slot(self, slot, operation, function, inputs):
        dispatched = getattr(self._caller, "dispatched", None)
        with self._lifecycle:
            if self._closed and dispatched is None:
                raise ProtocolError("Worker is closed")
        if slot == "A":
            if dispatched is not None:
                dispatched.set()
            result, timing = _calculate(function, inputs)
        else:
            with self._wire_lock:
                # Recheck after waiting for close or another request on this pipe.
                if self._closed and dispatched is None:
                    raise ProtocolError("Worker is closed")
                if self._process is None:
                    self._start_b()
                try:
                    self._channel.send((function, inputs))
                    if self._channel.recv() != "received":
                        raise ProtocolError("Unexpected worker acknowledgement")
                    if dispatched is not None:
                        dispatched.set()
                    kind, payload = self._channel.recv()
                except (EOFError, OSError) as exc:
                    self._stop_b()
                    self.process_trace.append({"slot": slot, "operation": operation, "status": "worker_lost"})
                    raise ProtocolError("Model B process exited. Retry from the retained checkpoint") from exc
                if kind == "error":
                    raise payload
                result, timing = payload
        self.process_trace.append({"slot": slot, "operation": operation, "status": "computed", **timing})
        return result
