from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from scenetiq.domain.job import JobEvent, JobEventKind, JobStatus
from scenetiq.domain.scene_record import SceneRecord

INTERRUPTED_REASON = "interrupted by restart"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS scenes (
    scene_id       TEXT PRIMARY KEY,
    job_id         TEXT UNIQUE NOT NULL,
    name           TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    status         TEXT NOT NULL,
    stage          TEXT,
    error          TEXT,
    started_at     TEXT,
    finished_at    TEXT,
    instance_count INTEGER
);
CREATE TABLE IF NOT EXISTS job_events (
    seq     INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  TEXT NOT NULL,
    at      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    stage   TEXT,
    message TEXT NOT NULL
);
"""

_ADDED_SCENE_COLUMNS = {
    "started_at": "TEXT",
    "finished_at": "TEXT",
    "instance_count": "INTEGER",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SqliteSceneRepository:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(root / "scenetiq.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            present = {row["name"] for row in self._db.execute("PRAGMA table_info(scenes)")}
            for column, kind in _ADDED_SCENE_COLUMNS.items():
                if column not in present:
                    self._db.execute(f"ALTER TABLE scenes ADD COLUMN {column} {kind}")

    def close(self) -> None:
        self._db.close()

    def add_scene(self, record: SceneRecord) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO scenes (scene_id, job_id, name, created_at, status)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    record.scene_id,
                    record.job_id,
                    record.name,
                    record.created_at,
                    record.status.value,
                ),
            )

    def start_job(self, job_id: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE scenes SET status = ?, started_at = ? WHERE job_id = ?",
                (JobStatus.RUNNING.value, _now(), job_id),
            )

    def finish_job(self, job_id: str, status: JobStatus, error: str | None = None) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE scenes SET status = ?, error = COALESCE(?, error), finished_at = ?"
                " WHERE job_id = ?",
                (status.value, error, _now(), job_id),
            )

    def start_stage(self, job_id: str, stage: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE scenes SET stage = ? WHERE job_id = ?", (stage, job_id))
            self._db.execute(
                "INSERT INTO job_events (job_id, at, kind, stage, message) VALUES (?, ?, ?, ?, ?)",
                (job_id, _now(), JobEventKind.STAGE.value, stage, ""),
            )

    def add_note(self, job_id: str, message: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO job_events (job_id, at, kind, stage, message)"
                " SELECT job_id, ?, ?, stage, ? FROM scenes WHERE job_id = ?",
                (_now(), JobEventKind.NOTE.value, message, job_id),
            )

    def job_events(self, job_id: str) -> list[JobEvent]:
        with self._lock:
            rows = self._db.execute(
                "SELECT at, kind, stage, message FROM job_events WHERE job_id = ? ORDER BY seq",
                (job_id,),
            ).fetchall()
        return [
            JobEvent(
                at=r["at"], kind=JobEventKind(r["kind"]), stage=r["stage"], message=r["message"]
            )
            for r in rows
        ]

    def get_scene(self, scene_id: str) -> SceneRecord | None:
        return self._one("SELECT * FROM scenes WHERE scene_id = ?", scene_id)

    def get_job(self, job_id: str) -> SceneRecord | None:
        return self._one("SELECT * FROM scenes WHERE job_id = ?", job_id)

    def list_scenes(self) -> list[SceneRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM scenes ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [_record(r) for r in rows]

    def delete_scene(self, scene_id: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM job_events WHERE job_id IN"
                " (SELECT job_id FROM scenes WHERE scene_id = ?)",
                (scene_id,),
            )
            self._db.execute("DELETE FROM scenes WHERE scene_id = ?", (scene_id,))

    def fail_unfinished_jobs(self) -> int:
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE scenes SET status = ?, error = ? WHERE status IN (?, ?)",
                (
                    JobStatus.FAILED.value,
                    INTERRUPTED_REASON,
                    JobStatus.QUEUED.value,
                    JobStatus.RUNNING.value,
                ),
            )
        return cur.rowcount

    def set_instance_count(self, scene_id: str, count: int) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE scenes SET instance_count = ? WHERE scene_id = ?",
                (count, scene_id),
            )

    def _one(self, sql: str, arg: str) -> SceneRecord | None:
        with self._lock:
            row = self._db.execute(sql, (arg,)).fetchone()
        return _record(row) if row else None


def _record(row: sqlite3.Row) -> SceneRecord:
    return SceneRecord(
        scene_id=row["scene_id"],
        job_id=row["job_id"],
        name=row["name"],
        created_at=row["created_at"],
        status=JobStatus(row["status"]),
        stage=row["stage"],
        error=row["error"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        instance_count=row["instance_count"],
    )
