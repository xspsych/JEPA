"""Version 1 one-message-in, one-response-out interface."""
import json
from math import isfinite
from threading import RLock

from worldmodel.domains import Domain, Temperature
from worldmodel.events import ProtocolError
from worldmodel.process_runtime import ProcessSupervisor
from worldmodel.rollout import capabilities
from worldmodel.stream import ObservationStream


class WorldModel:
    def __init__(self, domain="binary", *, train_every=4, min_validation=2,
                 admission_slack=0.0, max_steps=64, sleep_replay="off", replay_windows=3, replay_seed=0,
                 rotate_on_rejection=False):
        if isinstance(domain, str):
            if domain not in ("binary", "temperature"):
                raise ValueError("Unknown built-in domain")
            domain = Temperature() if domain == "temperature" else None
        elif not isinstance(domain, Domain):
            raise TypeError("domain must be a built-in name or Domain instance")
        if type(max_steps) is not int or max_steps < 1 or type(train_every) is not int or train_every < 1:
            raise ValueError("max_steps and train_every must be positive integers")
        if type(admission_slack) not in (float, int) or not isfinite(admission_slack):
            raise ValueError("admission_slack must be a finite number")
        self._supervisor = ProcessSupervisor(domain=domain, min_validation=min_validation,
                                             max_steps=max_steps, admission_slack=admission_slack,
                                             sleep_replay=sleep_replay, replay_windows=replay_windows,
                                             replay_seed=replay_seed)
        self._stream = ObservationStream(self._supervisor, train_every, rotate_on_rejection=rotate_on_rejection)
        self._domain = domain
        self._lock = RLock()
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._supervisor.close()

    def _forecast(self, law):
        if not law:
            return None
        if self._domain:
            return json.loads(law)
        return {"probabilities": [float(dict(law)[(i,)]) for i in (0, 1)]}

    def _envelope(self, op):
        s = self._supervisor
        return {"v": 1, "domain": self._domain.name if self._domain else "binary", "op": op,
                "serving": s.serving.name, "candidate_phase": s.worker.phase, "epoch": s.epoch,
                "last_step": len(s.log.view()),
                "pending_step": self._stream.pending_plan[0] if self._stream.pending_plan else None}

    def _handle(self, op, message):
        if op == "rollout":
            allowed = {"op", "v", "scenarios", "snapshot_id", "seed"}
            if "scenarios" not in message or set(message) - allowed:
                raise ValueError("rollout expects scenarios and optional snapshot_id and seed")
            return self._supervisor.rollout(message["scenarios"], snapshot_id=message.get("snapshot_id"),
                                            seed=message.get("seed", 0))
        fields = {"describe": set(), "wait": set(), "plan": {"step", "action"},
                  "observe": {"step", "available", "value"}}
        if op not in fields:
            raise ValueError("Unknown operation")
        if set(message) - {"op", "v"} != fields[op]:
            raise ValueError(f"{op} expects exactly {sorted(fields[op])} in addition to op and optional v")
        if op == "describe":
            return {"actions": list(self._supervisor.actions),
                    "rollout": capabilities(self._supervisor.engine),
                    "sleep_replay": self._supervisor.sleep_replay,
                    "replay_windows": self._supervisor.replay_windows, "replay_seed": self._supervisor.replay_seed,
                    "metric": self._domain.metric if self._domain else "negative_log_likelihood",
                    "domain_version": self._domain.version if self._domain else "1",
                    "train_every": self._stream.train_every,
                    "rotate_on_rejection": self._stream.rotate_on_rejection,
                    "min_validation": self._supervisor.min_validation,
                    "admission_slack": self._supervisor.admission_slack,
                    "max_steps": self._supervisor.log.max_steps}
        internal = dict(message)
        if op == "observe":
            internal["symbol"] = internal.pop("value")
            # Fail before ingest on non-JSON input, including nonfinite numbers.
            json.dumps(internal["symbol"], allow_nan=False)
        output = self._stream.handle(internal)
        if op == "wait":
            report = self._stream.last_sleep_report
            return {"sleep_selection": json.loads(json.dumps(report))} if report is not None else {}
        if op == "plan":
            pred = output["prediction"]
            data = {"step": message["step"], "cutoff": pred["cutoff"], "model_version": pred["bundle_id"],
                    "status": pred["status"], "forecast": self._forecast(pred["probabilities"])}
            if "calibration_forecast" in output:
                pair = output["calibration_forecast"]
                data["calibration"] = {"model_version": pair["bundle"],
                                       "forecast": self._forecast(pair["candidate_law"])}
            return data
        data = {"step": message["step"], "missing": message["value"] is None}
        if "handoff" in output:
            data["handoff"] = output["handoff"]
        if "candidate_belief_after_observation" in output:
            state = output["candidate_belief_after_observation"]
            data["corrected_state"] = state if self._domain else {"state_probabilities": list(map(float, state))}
        if "admission" in output:
            decision = output["admission"]
            data["admission"] = {"accepted": decision["accepted"], "model_version": decision["bundle_id"],
                                 "candidate_loss": decision["candidate_nll"],
                                 "incumbent_loss": decision["incumbent_nll"],
                                 "reason": decision["reason"], "scored": decision["scored"],
                                 "missing": decision["missing"],
                                 "metric": self._domain.metric if self._domain else "negative_log_likelihood"}
        return data

    def process(self, message):
        """Process one JSON-compatible request and return a JSON-compatible response."""
        with self._lock:
            op = message.get("op") if isinstance(message, dict) else None
            if not isinstance(op, str):
                op = None
            try:
                if self._closed:
                    raise ProtocolError("Session closed")
                if not isinstance(message, dict):
                    raise ValueError("Request must be a JSON object")
                if type(message.get("v", 1)) is not int or message.get("v", 1) != 1:
                    raise ValueError("Unsupported protocol version")
                data = self._handle(op, message)
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                code = "protocol_error" if isinstance(exc, ProtocolError) else "invalid_input"
                return dict(self._envelope(op), ok=False, error={"code": code, "message": str(exc)})
            except Exception as exc:
                return dict(self._envelope(op), ok=False, error={"code": "computation_error", "message": str(exc)})
            return dict(self._envelope(op), ok=True, data=data)

    def process_line(self, line):
        try:
            parsed = json.loads(line)
        except (TypeError, ValueError) as exc:
            with self._lock:
                return dict(self._envelope(None), ok=False, error={"code": "invalid_json", "message": str(exc)})
        return self.process(parsed)
