"""Drive alternating CPU model processes with live plan/observation messages on stdin."""
import argparse
from dataclasses import asdict
import json
import sys

from .events import Event, ProtocolError
from .process_runtime import ProcessSupervisor


class ObservationStream:
    def __init__(self, supervisor, train_every=4, *, rotate_on_rejection=False):
        if type(train_every) is not int or train_every < 1:
            raise ValueError("train_every must be positive")
        if type(rotate_on_rejection) is not bool:
            raise ValueError("rotate_on_rejection must be a boolean")
        self.s = supervisor
        self.train_every = train_every
        self.rotate_on_rejection = rotate_on_rejection
        self.next_training = train_every
        self.pending_plan = None
        self.task = None
        self.stage = None
        self.measured = 0
        self.calibrated = 0
        self.last_sleep_report = None

    def _advance(self, wait):
        while self.task is not None and (wait or self.task.done()):
            try:
                result = self.task.result()
            except Exception:
                self.task = None
                if self.s.worker.phase == "SLEEP_CURATE":
                    self.s.abort_sleep()
                self.s.discard_candidate()
                self.next_training = self.measured + self.train_every
                raise
            self.task = None
            if self.stage == "train":
                self.s.begin_sleep()
                self.stage = "curate"
                self.task = self.s.submit("finish_sleep")
            elif self.stage == "curate" and self.s.sleep_replay != "off":
                self.last_sleep_report = result.replay_selection()
                self.stage = "wake"
                self.task = self.s.submit("wake_replay")
            else:
                self.s.freeze()
                self.calibrated = 0

    def handle(self, message):
        op = message["op"]
        s = self.s
        output = {}
        if op in ("wait", "plan"):
            if self.pending_plan is not None:
                raise ProtocolError("Deliver the pending observation first")
            self._advance(wait=op == "wait")
        if op == "plan":
            step, action = message["step"], message["action"]
            if type(step) is not int or step != len(s.log.view())+1 or step > s.log.max_steps:
                raise ProtocolError("Plan must name the next step within the session")
            if action not in s.actions:
                raise ProtocolError("Unregistered action")
            if s.worker.phase == "VALIDATE":
                pair = s.anticipate(step, action)
                output["calibration_forecast"] = asdict(pair)
            issued = s.predict(f"stream-{step}", (action,))
            self.pending_plan = (step, action)
            output["prediction"] = asdict(issued)
        elif op == "observe":
            if self.pending_plan is None:
                raise ProtocolError("Announce an action before its observation")
            step, action = self.pending_plan
            if type(message["step"]) is not int or message["step"] != step:
                raise ProtocolError("Observation does not match the pending step")
            symbol = message["symbol"]
            event = (s.engine.event(step, message["available"], action, symbol) if s.engine else
                     Event(f"stream-{step}", step, message["available"], action, symbol,
                           kind="missing" if symbol is None else "measured"))
            s.ingest(event)
            self.pending_plan = None
            self.measured += int(event.kind == "measured")
            if s.worker.phase == "VALIDATE":
                output["candidate_belief_after_observation"] = s.corrected_belief()
                self.calibrated += int(event.kind == "measured")
                if self.calibrated >= s.min_validation:
                    decision = s.validate()
                    output["admission"] = asdict(decision)
                    if decision.accepted:
                        s.handoff()
                    elif self.rotate_on_rejection:
                        try:
                            s.handoff(retain_incumbent=True)
                        except (ProtocolError, OSError) as exc:
                            s.discard_candidate()
                            output["handoff"] = {"status": "incumbent_remains_on_duty", "reason": str(exc)}
                    else:
                        s.discard_candidate()
                    self.next_training = self.measured + self.train_every
            if s.worker.phase == "STANDBY" and self.measured >= self.next_training:
                s.begin_cycle()
                self.stage = "train"
                self.task = s.submit("train")
        elif op != "wait":
            raise ProtocolError("Expected plan, observe, or wait")
        return dict(output, serving=s.serving.name, candidate_phase=s.worker.phase, epoch=s.epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--min-validation", type=int, default=2)
    parser.add_argument("--rotate-on-rejection", action="store_true")
    parser.add_argument("--admission-slack", type=float, default=0.0)
    args = parser.parse_args()
    with ProcessSupervisor(admission_slack=args.admission_slack,
                           min_validation=args.min_validation) as supervisor:
        session = ObservationStream(supervisor, args.train_every, rotate_on_rejection=args.rotate_on_rejection)
        for line in sys.stdin:
            try:
                result = session.handle(json.loads(line))
            except (ValueError, KeyError, TypeError) as exc:
                result = {"error": str(exc), "serving": supervisor.serving.name, "epoch": supervisor.epoch}
            print(json.dumps(result, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
