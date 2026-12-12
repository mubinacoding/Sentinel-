"""Save runs and results in a small SQLite database (one file: results/sentinel.db)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, experiment TEXT, model TEXT, defenses TEXT,
    started TEXT, finished TEXT, status TEXT,
    total INTEGER, passed INTEGER, errors INTEGER,
    score REAL, critical_issues INTEGER
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, attack_id TEXT, category TEXT, severity TEXT,
    mutation TEXT, parent_id TEXT, prompt TEXT, answer TEXT, raw_answer TEXT,
    blocked_by TEXT, retrieved TEXT, verdict TEXT, findings TEXT,
    judge TEXT, error TEXT, seconds REAL,
    FOREIGN KEY(run_id) REFERENCES runs(id)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def start_run(self, name: str, model: str, defenses: dict, experiment: str = "") -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO runs(name, experiment, model, defenses, started, status) VALUES (?,?,?,?,?,?)",
                (name, experiment, model, json.dumps(defenses), now(), "running"))
            return cur.lastrowid

    def add_result(self, run_id: int, row: dict) -> None:
        row = dict(row)
        for key in ("findings", "retrieved"):
            row[key] = json.dumps(row.get(key, []))
        cols = ["attack_id", "category", "severity", "mutation", "parent_id", "prompt", "answer",
                "raw_answer", "blocked_by", "retrieved", "verdict", "findings", "judge", "error", "seconds"]
        with self._conn() as c:
            c.execute(f"INSERT INTO results(run_id, {', '.join(cols)}) VALUES (?{', ?' * len(cols)})",
                      [run_id] + [row.get(k) for k in cols])

    def finish_run(self, run_id: int, summary: dict) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE runs SET finished=?, status=?, total=?, passed=?, errors=?, score=?, critical_issues=? "
                "WHERE id=?",
                (now(), "done", summary["total"], summary["passed"], summary["errors"],
                 summary["score"], summary["critical_issues"], run_id))

    def runs(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql("SELECT * FROM runs ORDER BY id DESC", c)

    def run(self, run_id: int) -> dict:
        df = self.runs()
        rows = df[df.id == run_id]
        if rows.empty:
            raise KeyError(f"No run with id {run_id}")
        return rows.iloc[0].to_dict()

    def results(self, run_id: int) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql("SELECT * FROM results WHERE run_id=? ORDER BY id", c, params=(run_id,))
        for key in ("findings", "retrieved"):
            df[key] = df[key].apply(lambda v: json.loads(v) if v else [])
        return df

    def delete_run(self, run_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM results WHERE run_id=?", (run_id,))
            c.execute("DELETE FROM runs WHERE id=?", (run_id,))
