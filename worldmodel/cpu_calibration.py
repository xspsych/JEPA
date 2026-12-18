"""Predict a future local CPU workload measurement, then observe the elapsed time."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json
import os
import platform
import sys
import zlib

from .backend import provenance
from .process_runtime import ProcessSupervisor
from .stream import ObservationStream
from .verify import source_hashes


def timed_workload(data):
    start = perf_counter_ns()
    checksum = 0
    for _ in range(16):
        checksum = zlib.crc32(data, checksum)
    return perf_counter_ns() - start, checksum


def main():
    started = datetime.now(timezone(timedelta(hours=8)))
    root = Path.cwd()
    output = root / "outputs" / "cpu-calibration" / started.strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    buffers = tuple(b"x" * n for n in (65536, 2097152))
    # Set the measurement scale before training or prospective scoring.
    warmup = [[], []]
    for _ in range(5):
        for index, data in enumerate(buffers):
            elapsed, _ = timed_workload(data)
            warmup[index].append(elapsed)
    threshold = int((median(warmup[0]) + median(warmup[1])) / 2)
    actions = ("hold", "flip", "hold", "hold", "flip", "flip", "hold", "flip")
    rounds, observations = [], []
    tier = 0
    with ProcessSupervisor(admission_slack=0, min_validation=4) as s, (
        output / "events.jsonl"
    ).open("x", encoding="utf-8") as ledger:
        session = ObservationStream(s, train_every=8)

        def record(value):
            ledger.write(json.dumps(value, default=str) + "\n")
            ledger.flush()

        record({"type": "contract", "source": "local CPU elapsed wall time",
                "buffers_bytes": list(map(len, buffers)), "crc32_passes": 16,
                "steps": 36, "initial_tier": tier, "action_cycle": actions,
                "warmup_ns": warmup, "threshold_ns": threshold, "train_every": 8,
                "min_validation": 4, "allowed_nll_increase": 0})
        for step in range(1, 37):
            session.handle({"op": "wait"})
            action = actions[(step-1) % len(actions)]
            planned = session.handle({"op": "plan", "step": step, "action": action})
            record({"type": "issued", "step": step, "action": action, **planned})
            if action == "flip":
                tier = 1-tier
            elapsed, checksum = timed_workload(buffers[tier])
            observed = int(elapsed > threshold)
            update = session.handle({"op": "observe", "step": step,
                                     "available": step, "symbol": observed})
            record({"type": "observed", "step": step, "elapsed_ns": elapsed, "checksum": checksum,
                    "bytes_per_pass": len(buffers[tier]), "symbol": observed, **update})
            observations.append(observed)
            if "admission" in update:
                rounds.append({"step": step, "serving": update["serving"], "epoch": update["epoch"],
                               **update["admission"]})
        if len(rounds) != 3 or any(len(r["evaluation_sources"]) != 4 for r in rounds):
            raise RuntimeError("Incomplete prospective calibration ledger")
        report = {"started": started.isoformat(), "source": "measured local CRC32 workload",
                  "platform": platform.platform(), "python": sys.version, "logical_cpus": os.cpu_count(),
                  "observation_count": len(observations), "above_threshold": sum(observations),
                  "threshold_ns": threshold, "candidate_rounds": rounds, "handoffs": s.epoch,
                  "code_sha256": source_hashes(), "backend_sha256": provenance(),
                  "coordinator_pid": s.service_pid, "process_trace": s.process_trace,
                  "ledger": "events.jsonl"}
        (output / "run.json").write_text(json.dumps(report, indent=2, default=str)+"\n", encoding="utf-8")
    print(json.dumps({"report": str(output / "run.json"), "observations": len(observations),
                      "accepted": [r["accepted"] for r in rounds], "handoffs": report["handoffs"]}))


if __name__ == "__main__":
    main()
