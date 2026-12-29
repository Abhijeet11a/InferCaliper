"""Crash-recoverable SQLite journal for a local baseline experiment."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .config import ConfigError, InferCaliperError
from .measurements import Record
from .workloads import Trial

SCHEMA = 1
APPLICATION = 0x494E4652
# Ordered migrations run inside a single explicit transaction, including DDL.
MIGRATIONS = (
    (
        """CREATE TABLE experiments(
            id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
            created TEXT NOT NULL, status TEXT NOT NULL,
            manifest TEXT NOT NULL, summary TEXT)""",
        """CREATE TABLE attempts(
            id INTEGER PRIMARY KEY, experiment TEXT NOT NULL REFERENCES experiments(id),
            position INTEGER NOT NULL, started TEXT NOT NULL, trial TEXT NOT NULL,
            status TEXT NOT NULL, observation TEXT, reason TEXT)""",
        """CREATE UNIQUE INDEX completed_once ON attempts(experiment, position)
            WHERE status='ok'""",
    ),
)


def encode(data: object) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def migrate(db: sqlite3.Connection) -> None:
    with db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        app = db.execute("PRAGMA application_id").fetchone()[0]
        if not 0 <= version <= SCHEMA or (version and app != APPLICATION):
            raise ConfigError("Unknown experiment database or schema version.")
        if not version:
            if app or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise ConfigError("Refusing to initialize an unrelated database.")
            db.execute(f"PRAGMA application_id={APPLICATION}")
        for index in range(version, SCHEMA):
            for sql in MIGRATIONS[index]:
                db.execute(sql)
            db.execute(f"PRAGMA user_version={index + 1}")


@contextmanager
def journal(path: Path) -> Iterator[sqlite3.Connection]:
    """An OS-released SQLite lock on a sidecar spans the short durable commits."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path) + ".writer.db", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise InferCaliperError("Experiment journal busy or unavailable.") from None
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            migrate(db)
            yield db


def start(db: sqlite3.Connection, manifest: Record, resume: str | None) -> str:
    with db:
        if resume is None:
            key = uuid4().hex
            db.execute(
                "INSERT INTO experiments VALUES(?,?,?,'running',?,NULL)",
                (key, SCHEMA, timestamp(), encode(manifest)),
            )
            return key
        record = db.execute(
            "SELECT * FROM experiments WHERE id=?", (resume,)
        ).fetchone()
        if record is None or record["schema_version"] != SCHEMA:
            raise ConfigError("Unknown experiment or schema version.")
        if record["status"] not in ("running", "interrupted"):
            raise ConfigError("Only interrupted experiments can resume.")
        previous = json.loads(record["manifest"])
        if encode(previous["compatibility"]) != encode(manifest["compatibility"]):
            raise ConfigError(
                "Incompatible environment, model, baseline or workload. Start a new experiment."
            )
        db.execute(
            """UPDATE attempts SET status='interrupted', reason='Previous writer stopped'
                      WHERE experiment=? AND status='running'""",
            (resume,),
        )
        db.execute(
            "UPDATE experiments SET status='running', summary=NULL WHERE id=?",
            (resume,),
        )
        return resume


def begin(
    db: sqlite3.Connection,
    key: str,
    position: int,
    trial: Trial,
    *,
    design: Record | None = None,
) -> int:
    with db:
        cursor = db.execute(
            """INSERT INTO attempts(experiment,position,started,trial,status)
                              VALUES(?,?,?,?,'running')""",
            (key, position, timestamp(), encode({**asdict(trial), **(design or {})})),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid


def finish(
    db: sqlite3.Connection,
    key: str,
    attempt: int,
    status: str,
    observation: Record,
    reason: str | None,
    *,
    terminal: bool = True,
) -> None:
    with db:
        cursor = db.execute(
            """UPDATE attempts SET status=?, observation=?, reason=?
                      WHERE id=? AND experiment=? AND status='running'""",
            (status, encode(observation), reason, attempt, key),
        )
        if cursor.rowcount != 1:
            raise InferCaliperError("Attempt is no longer active.")
        if status != "ok" and terminal:
            db.execute("UPDATE experiments SET status=? WHERE id=?", (status, key))


def attempts(db: sqlite3.Connection, key: str) -> list[Record]:
    rows = db.execute("SELECT * FROM attempts WHERE experiment=? ORDER BY id", (key,))
    return [
        {
            **json.loads(row["trial"]),
            **json.loads(row["observation"] or "{}"),
            "id": row["id"],
            "position": row["position"],
            "started": row["started"],
            "status": row["status"],
            "reason": row["reason"],
        }
        for row in rows
    ]


def finalize(db: sqlite3.Connection, key: str, summary: Record) -> None:
    with db:
        db.execute(
            "UPDATE experiments SET status=?, summary=? WHERE id=?",
            (summary["status"], encode(summary), key),
        )


@contextmanager
def reader(path: Path) -> Iterator[sqlite3.Connection]:
    """Use a consistent read-only snapshot, even while a writer is active."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        if (
            db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA
            or db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION
        ):
            raise ConfigError("Unknown experiment database or schema version.")
        yield db


def read(path: Path, key: str) -> Record:
    with reader(path) as db:
        row = db.execute("SELECT * FROM experiments WHERE id=?", (key,)).fetchone()
        if row is None or row["schema_version"] != SCHEMA:
            raise ConfigError("Unknown experiment or schema version.")
        return {
            **json.loads(row["manifest"]),
            "id": key,
            "created": row["created"],
            "schema_version": SCHEMA,
            "status": row["status"],
            "summary": json.loads(row["summary"] or "null"),
            "attempts": attempts(db, key),
        }
