"""Reproducible protocol checks and a bounded CPU lifecycle trace.

Run: python -B -X utf8 -m worldmodel.verify
No downloads, GPU jobs, external writes, or statistical performance claims.
"""
from dataclasses import asdict, replace
from datetime import datetime, timezone, timedelta
from pathlib import Path
from time import perf_counter, sleep
import argparse
import hashlib
import io
import json
import os
import platform
import sys
import tracemalloc
import unittest

from .backend import provenance
from .events import Event, ProtocolError
from .model import Checkpoint
from .process_runtime import ProcessSupervisor

ROOT = Path(__file__).resolve().parents[1]


def _source_checkout():
    return (ROOT / "pyproject.toml").is_file() and (ROOT / "tests" / "test_protocol.py").is_file()


def source_hashes():
    paths = sorted((ROOT / "worldmodel").glob("*.py")) + sorted((ROOT / "qinmeng_worldmodel").rglob("*.py"))
    if _source_checkout():
        paths.extend(sorted((ROOT / "tests").glob("*.py")))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def diagnostic_cycle(supervisor):
    timings = {}
    def measured(name, call):
        start = perf_counter()
        result = call()
        timings.setdefault(name, []).append(perf_counter()-start)
        return result

    def receive(value, action="hold"):
        step = len(supervisor.log.view())+1
        supervisor.ingest(Event(f"e{step}", step, supervisor.log.now+1, action, value))
    # This fixed valid observation trace is a protocol fixture, not a sampled benchmark.
    for k, value in enumerate((0, 0, 1, 1, 0, 1)):
        receive(value, "hold" if k % 2 else "flip")
    validations, freeze_checks = [], []
    initial_forecast = measured("service", lambda: supervisor.predict("initial"))
    for cycle in range(2):
        supervisor.begin_cycle()
        measured("train_before_sleep", supervisor.train)
        before = supervisor.worker.checkpoint.identity
        serving_memory = supervisor.serving.bundle.memory.identity
        supervisor.begin_sleep()
        try:
            supervisor.train()
        except ProtocolError:
            pass
        else:
            raise AssertionError("Training ran during sleep")
        receive(cycle % 2)
        measured("service_during_sleep", lambda: supervisor.predict(f"sleep_{cycle}"))
        measured("sleep_curate", supervisor.finish_sleep)
        freeze_checks.append(before == supervisor.worker.checkpoint.identity
                             and serving_memory == supervisor.serving.bundle.memory.identity)
        measured("train_after_sleep", supervisor.train)
        measured("compile_and_freeze", supervisor.freeze)
        supervisor.anticipate(len(supervisor.log.view())+1, "hold")
        receive(0)
        measured("service", lambda: supervisor.predict(f"validation_{cycle}_0"))
        supervisor.anticipate(len(supervisor.log.view())+1, "flip")
        receive(1, "flip")
        measured("service", lambda: supervisor.predict(f"validation_{cycle}_1"))
        validation = measured("validate", supervisor.validate)
        if not validation.accepted:
            raise AssertionError("Diagnostic gate rejected the fixed fixture")
        validations.append(asdict(validation))
        receive(1)
        measured("rebuild_and_handoff", supervisor.handoff)
    assert supervisor.epoch == 2 and all(freeze_checks)
    original = supervisor.log.view()[0]
    supervisor.ingest(replace(original, revision=2, available=supervisor.log.now+1,
                              kind="withdrawn", symbol=None))
    degraded = supervisor.predict("source_withdrawn")
    assert degraded.status == "UNDETERMINED_SOURCE_INVALID"
    assert supervisor.issued[0] == initial_forecast
    supervisor.begin_cycle()
    repaired = measured("repair_from_clean", lambda: supervisor.repair_from(Checkpoint()))
    return {
        "fixture": "fixed_visible_observation_trace; no hidden-state supervision",
        "handoffs": 2, "sleep_checkpoint_and_service_memory_unchanged": freeze_checks,
        "retraction_status": degraded.status,
        "repair_candidate": repaired.identity,
        "repair_candidate_promoted_in_this_trace": False,
        "events": [asdict(e) for e in supervisor.log.records],
        "issued": [asdict(item) for item in supervisor.issued],
        "validations": validations,
        "trace": supervisor.trace,
        "timing_seconds": {name: {"calls": len(values), "total": sum(values), "max": max(values)}
                           for name, values in timings.items()},
        "process_trace": supervisor.process_trace,
        "coordinator_pid": supervisor.service_pid,
        "scope": "Two processes alternating physical serving and training roles on a fixed fixture",
    }


def strict_gate_replay(supervisor):
    """Replay the first diagnostic block with a zero tolerated observed NLL increase."""
    def receive(value, action):
        step = len(supervisor.log.view()) + 1
        supervisor.ingest(Event(f"e{step}", step, supervisor.log.now + 1, action, value))

    for k, value in enumerate((0, 0, 1, 1, 0, 1)):
        receive(value, "hold" if k % 2 else "flip")
    before = supervisor.predict("before_candidate")
    supervisor.begin_cycle()
    supervisor.submit("train").result()
    supervisor.begin_sleep()
    receive(0, "hold")
    curating = supervisor.submit("finish_sleep")
    supervisor.predict("during_worker_dispatch")
    curating.result()
    supervisor.submit("train").result()
    supervisor.freeze()
    supervisor.anticipate(8, "hold")
    receive(0, "hold")
    supervisor.anticipate(9, "flip")
    receive(1, "flip")
    decision = supervisor.validate()
    if decision.accepted or decision.candidate_nll <= decision.incumbent_nll:
        raise AssertionError("Expected a worse candidate on this fixed development block")
    try:
        supervisor.handoff()
    except ProtocolError:
        pass
    else:
        raise AssertionError("Rejected candidate took over service")
    after = supervisor.predict("after_rejection")
    if (after.slot, after.epoch, after.bundle_id, after.status) != (
            before.slot, before.epoch, before.bundle_id, "EMPIRICAL_ONLY"):
        raise AssertionError("Incumbent failed to serve after candidate rejection")
    return {"admission_slack": 0, "validation": asdict(decision),
            "active_slot_after_rejection": after.slot, "epoch": after.epoch,
            "prediction_status": after.status, "bundle_id_before": before.bundle_id,
            "bundle_id_after": after.bundle_id}


def measure_process_overlap():
    """Time genuine foreground inference during frozen curation, without pause hooks."""
    with ProcessSupervisor(max_steps=128) as s:
        for step in range(1, 129):
            action = "flip" if step % 3 == 0 else "hold"
            s.ingest(Event(str(step), step, step, action, int(step % 5 < 3)))
        s.begin_cycle()
        s.train()  # Start the child before measuring steady-state work.
        s.begin_sleep()
        job = s.submit("finish_sleep")
        deadline = perf_counter() + 2.0
        k = 0
        while perf_counter() < deadline:
            s.predict(f"overlap-{k}")
            if job.done():
                break
            k += 1
            sleep(0)  # Let local IPC threads dispatch and collect the child request.
        job.result()
        curation = next(item for item in s.process_trace if item["operation"] == "curate")
        predictions = [item for item in s.process_trace if item["operation"] == "serve"]
        overlap = sum(max(0, min(item["finished_ns"], curation["finished_ns"]) -
                          max(item["started_ns"], curation["started_ns"])) for item in predictions)
        return {"fixture_steps": 128, "request_window_seconds_max": 2, "serving_pid": s.service_pid,
                "candidate_pid": curation["worker_pid"], "overlap_ns": overlap,
                "curation": curation, "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "outputs" / "protocol")
    args = parser.parse_args()
    started = datetime.now(timezone(timedelta(hours=8)))
    stamp = started.strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_root / stamp
    output.mkdir(parents=True, exist_ok=False)
    before = provenance()
    source_before = source_hashes()
    stream = io.StringIO()
    # The installed distribution runs its lifecycle and calibration probes below.
    # Only the source checkout has the development test suite.
    suite = (unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
             if _source_checkout() else unittest.TestSuite())
    begin = perf_counter()
    tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    test_seconds = perf_counter()-begin
    (output / "tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    trace, strict_gate, overlap, failure = None, None, None, None
    tracemalloc.start()
    begin = perf_counter()
    if tests.wasSuccessful():
        try:
            with ProcessSupervisor() as supervisor:
                trace = diagnostic_cycle(supervisor)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    cycle_seconds = perf_counter()-begin
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if trace is not None:
        try:
            with ProcessSupervisor(admission_slack=0) as supervisor:
                strict_gate = strict_gate_replay(supervisor)
            permissive = trace["validations"][0]
            for field in ("bundle_id", "freeze_sources", "evaluation_sources",
                          "incumbent_nll", "candidate_nll"):
                if strict_gate["validation"][field] != permissive[field]:
                    raise AssertionError(f"Admission replay differs on {field}")
            overlap = measure_process_overlap()
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    unchanged = before == provenance() and source_before == source_hashes()
    report = {
        "started_at": started.isoformat(),
        "protocol_checks_passed": tests.wasSuccessful() and failure is None and unchanged,
        "tests": {"run": tests.testsRun, "failures": len(tests.failures),
                  "errors": len(tests.errors), "skipped": len(tests.skipped),
                  "seconds": test_seconds},
        "diagnostic_cycle_seconds_instrumented": cycle_seconds,
        "python_allocations_peak_bytes_cycle_only": peak,
        "cycle_error": failure,
        "source_and_dependency_hashes_unchanged": unchanged,
        "code_sha256": source_before,
        "external_dependency_sha256": before,
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "logical_cpu_count": os.cpu_count(), "gpu_used": False},
        "scope": {"neural_jepa_implemented": False, "cross_domain_evaluated": False,
                  "statistical_benefit_established": False,
                  "real_concurrency_tested": overlap is not None,
                  "concurrency_scope": "spawned CPU processes; physical role rotation and observation-gated admission",
                  "learning_run": "small observation-only EM diagnostic updates",
                  "memory_changes_numeric_prediction": False},
        "diagnostic_cycle": trace,
        "strict_gate_replay": strict_gate,
        "process_overlap": overlap,
    }
    (output / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str)+"\n",
                                     encoding="utf-8")
    print(json.dumps({"report": str(output / "run.json"), "passed": report["protocol_checks_passed"],
                      "tests": report["tests"], "handoffs": None if trace is None else trace["handoffs"],
                      "instrumented_cycle_seconds": cycle_seconds, "cycle_error": failure},
                     ensure_ascii=False))
    return 0 if report["protocol_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
