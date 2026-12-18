"""Durable multi-horizon publications and asynchronous real-outcome receipts."""
from contextlib import contextmanager
import json
import sqlite3


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _tick(value):
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError("Times must be signed 64-bit integer ticks")
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class FeedbackLedger:
    """One arrival clock per named stream, on a caller-owned SQLite connection."""

    def __init__(self, db: sqlite3.Connection, stream: str, clock_unit: str):
        self.db = db
        self.stream = _name(stream, "stream")
        self.clock_unit = _name(clock_unit, "clock_unit")
        with self._atomic():
            db.execute("""CREATE TABLE IF NOT EXISTS qm_stream
                          (stream TEXT PRIMARY KEY, unit TEXT NOT NULL, latest INTEGER)""")
            db.execute("""CREATE TABLE IF NOT EXISTS qm_issue
                          (stream TEXT, id TEXT, issued INTEGER NOT NULL, publication TEXT NOT NULL,
                           PRIMARY KEY(stream,id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS qm_target
                          (stream TEXT, id TEXT, due INTEGER, receipt TEXT, PRIMARY KEY(stream,id,due))""")
            db.execute("""CREATE INDEX IF NOT EXISTS qm_pending ON qm_target(stream,due,id)
                          WHERE receipt IS NULL""")
            db.execute("INSERT OR IGNORE INTO qm_stream VALUES(?,?,NULL)", (stream, clock_unit))
            unit, = db.execute("SELECT unit FROM qm_stream WHERE stream=?", (stream,)).fetchone()
            if unit != clock_unit:
                raise ValueError("Clock unit differs from the registered stream")

    @contextmanager
    def _atomic(self):
        # Lock before schema inspection too: two deferred readers cannot both upgrade.
        nested = self.db.in_transaction
        self.db.execute("SAVEPOINT qm_feedback_event" if nested else "BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("RELEASE qm_feedback_event" if nested else "COMMIT")
        except BaseException:
            if self.db.in_transaction:
                if nested:
                    self.db.execute("ROLLBACK TO qm_feedback_event")
                    self.db.execute("RELEASE qm_feedback_event")
                else:
                    self.db.execute("ROLLBACK")
            raise

    def _advance(self, when):
        # Acquire a write lock in caller-owned transactions too. Exact retries
        # can revisit older times. A genuinely new event must follow the arrival clock.
        row = self.db.execute("""UPDATE qm_stream SET latest=max(coalesce(latest,?),?)
                                 WHERE stream=? RETURNING latest""",
                              (when, when, self.stream)).fetchone()
        return row[0]

    def issue(self, issue_id, *, domain, subject, score_unit, cutoff, issued_at, targets, forecasts, context=None):
        _name(issue_id, "issue_id")
        for field, value in (("domain", domain), ("subject", subject), ("score_unit", score_unit)):
            _name(value, field)
        if _tick(cutoff) > _tick(issued_at):
            raise ValueError("Input cutoff follows publication")
        due = [_tick(t) for t in targets]
        if not due or due != sorted(set(due)) or due[0] <= issued_at:
            raise ValueError("Target times must increase strictly after publication")
        if not isinstance(forecasts, dict) or "serving" not in forecasts:
            raise ValueError("A serving forecast is required")
        for role, entry in forecasts.items():
            _name(role, "role")
            if not isinstance(entry, dict) or set(entry) != {"slot", "version", "prediction"}:
                raise ValueError("Each forecast needs slot, version and prediction")
            _name(entry["slot"], "slot")
            _name(entry["version"], "version")
            if entry["prediction"] is None:
                raise ValueError("A published forecast needs a prediction")
        publication = _json(dict(issue_id=issue_id, stream=self.stream, clock_unit=self.clock_unit,
                                 domain=domain, subject=subject, score_unit=score_unit, cutoff=cutoff,
                                 issued_at=issued_at, targets=due, forecasts=forecasts, context=context))
        key = (self.stream, issue_id)
        with self._atomic():
            latest = self._advance(issued_at)
            old = self.db.execute("SELECT publication FROM qm_issue WHERE stream=? AND id=?", key).fetchone()
            if old:
                if old[0] != publication:
                    raise ValueError("Conflicting publication for this issue ID")
                return False
            if issued_at < latest:
                raise ValueError("Cannot backdate a new publication")
            self.db.execute("INSERT INTO qm_issue VALUES(?,?,?,?)", (*key, issued_at, publication))
            self.db.executemany("INSERT INTO qm_target VALUES(?,?,?,NULL)", ((*key, t) for t in due))
        return True

    def settle(self, issue_id, *, target, available_at, status, value=None):
        key = (self.stream, _name(issue_id, "issue_id"), _tick(target))
        _tick(available_at)
        if status not in ("observed", "missing", "censored") or (status == "observed") != (value is not None):
            raise ValueError("Only observed receipts require a non-null measurement")
        receipt = _json(dict(target=target, available_at=available_at, status=status, value=value))
        with self._atomic():
            latest = self._advance(available_at)
            row = self.db.execute("""SELECT i.issued,t.receipt FROM qm_target t
                JOIN qm_issue i USING(stream,id) WHERE t.stream=? AND t.id=? AND t.due=?""", key).fetchone()
            if row is None:
                raise KeyError((issue_id, target))
            issued, old = row
            if old is not None:
                if old != receipt:
                    raise ValueError("Conflicting receipt for this target")
                return False
            if available_at < latest or available_at < issued or (status != "censored" and available_at < target):
                raise ValueError("Receipt precedes the stream clock, publication, or target maturity")
            self.db.execute("UPDATE qm_target SET receipt=? WHERE stream=? AND id=? AND due=?", (receipt, *key))
        return True

    def get(self, issue_id):
        """Return the signed forecast and all target states in a single read snapshot."""
        rows = self.db.execute("""SELECT i.publication,t.due,t.receipt FROM qm_issue i
            JOIN qm_target t USING(stream,id) WHERE i.stream=? AND i.id=? ORDER BY t.due""",
                               (self.stream, issue_id)).fetchall()
        if not rows:
            raise KeyError(issue_id)
        return {**json.loads(rows[0][0]), "outcomes": [
            json.loads(raw) if raw is not None else {"target": due, "status": "pending"}
            for _, due, raw in rows]}

    def pending(self):
        """Outstanding (issue ID, target tick) pairs, including overdue observations."""
        return [tuple(row) for row in self.db.execute("""SELECT id,due FROM qm_target
            WHERE stream=? AND receipt IS NULL ORDER BY due,id""", (self.stream,))]
