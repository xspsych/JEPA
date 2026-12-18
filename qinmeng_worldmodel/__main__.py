import argparse
from contextlib import closing
from importlib import import_module
import json
import sqlite3
import sys
from . import FeedbackLedger, WorldModel


def feedback_stream(ledger, lines):
    for line in lines:
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError("Expected a JSON object with op")
            op = message.pop("op", None)
            if op == "issue":
                data = {"created": ledger.issue(**message)}
            elif op == "settle":
                data = {"created": ledger.settle(**message)}
            elif op == "get":
                data = ledger.get(**message)
            elif op == "pending" and not message:
                data = [{"issue_id": key, "target": due} for key, due in ledger.pending()]
            else:
                raise ValueError("Expected issue, settle, get or pending")
            yield {"ok": True, "data": data}
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            yield {"ok": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description="QinMeng World Model v1: UTF-8 JSON Lines on stdin/stdout")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--domain", choices=("binary", "temperature"), default="binary")
    group.add_argument("--plugin", metavar="MODULE:CLASS", help="Import an installed Domain class at startup")
    group.add_argument("--feedback", metavar="SQLITE", help="Record multi-horizon publications and delayed outcomes")
    parser.add_argument("--stream", help="Independent feedback stream ID")
    parser.add_argument("--clock-unit", help="Integer tick unit for this stream")
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--rotate-on-rejection", action="store_true", help="Hand the approved package to the other process after a rejection")
    parser.add_argument("--min-validation", type=int, default=2)
    parser.add_argument("--admission-slack", type=float, default=0)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--sleep-replay", choices=("off", "random", "counterfactual"), default="off")
    parser.add_argument("--replay-windows", type=int, default=3)
    parser.add_argument("--replay-seed", type=int, default=0)
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf-8-sig")
    sys.stdout.reconfigure(encoding="utf-8")
    if args.feedback is not None:
        if not args.stream or not args.clock_unit:
            parser.error("--feedback requires --stream and --clock-unit")
        with closing(sqlite3.connect(args.feedback)) as db:
            try:
                ledger = FeedbackLedger(db, args.stream, args.clock_unit)
            except ValueError as exc:
                parser.error(str(exc))
            for response in feedback_stream(ledger, sys.stdin):
                print(json.dumps(response, ensure_ascii=False, allow_nan=False), flush=True)
        return
    if args.stream or args.clock_unit:
        parser.error("--stream and --clock-unit apply to --feedback")
    try:
        domain = args.domain
        if args.plugin:
            module, cls = args.plugin.split(":", 1)
            domain = getattr(import_module(module), cls)()
        session = WorldModel(domain, train_every=args.train_every, min_validation=args.min_validation,
                             admission_slack=args.admission_slack, max_steps=args.max_steps,
                             sleep_replay=args.sleep_replay, replay_windows=args.replay_windows,
                             replay_seed=args.replay_seed, rotate_on_rejection=args.rotate_on_rejection)
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    with session:
        for line in sys.stdin:
            print(json.dumps(session.process_line(line), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
