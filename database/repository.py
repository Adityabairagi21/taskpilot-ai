"""All reads and writes of the app tables. Every query uses bound parameters."""
from __future__ import annotations

import json
import uuid
from typing import Any

from database.db import execute, query, query_one, transaction

ACTIVE_STATUSES = ("planning", "running")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# --- objectives -----------------------------------------------------------------

def create_objective(objective: str, provider: str, model: str) -> str:
    oid = uuid.uuid4().hex[:12]
    title = " ".join(objective.split())
    title = title[:80] + ("…" if len(title) > 80 else "")
    execute("INSERT INTO objectives (id, title, objective, provider, model) VALUES (?,?,?,?,?)",
            (oid, title, objective, provider, model))
    return oid


def get_objective(oid: str) -> dict | None:
    return query_one("SELECT * FROM objectives WHERE id=?", (oid,))


def list_objectives(limit: int = 200) -> list[dict]:
    return query("SELECT * FROM objectives ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))


def stale_active_objectives(minutes: int = 5) -> list[dict]:
    """Workflows marked as running that nobody has updated recently (their process is gone)."""
    return query("SELECT * FROM objectives WHERE status IN ('planning','running')"
                 " AND updated_at < datetime('now','localtime', ?)", (f"-{int(minutes)} minutes",))


def set_objective_status(oid: str, status: str, final_summary: str | None = None) -> None:
    finished = status in ("completed", "partial", "failed", "cancelled")
    execute(
        "UPDATE objectives SET status=?, final_summary=COALESCE(?, final_summary), updated_at=datetime('now','localtime'),"
        " finished_at=CASE WHEN ? THEN datetime('now','localtime') ELSE finished_at END WHERE id=?",
        (status, final_summary, 1 if finished else 0, oid),
    )


def clear_summary(oid: str) -> None:
    execute("UPDATE objectives SET final_summary=NULL, finished_at=NULL WHERE id=?", (oid,))


def bump_steps(oid: str, count: int) -> None:
    execute("UPDATE objectives SET step_count=?, updated_at=datetime('now','localtime') WHERE id=?", (count, oid))


def delete_objective(oid: str) -> None:
    execute("DELETE FROM objectives WHERE id=?", (oid,))


# --- plan / subtasks -------------------------------------------------------------

def save_plan(oid: str, tasks: list[dict]) -> None:
    with transaction() as conn:
        conn.execute("DELETE FROM subtasks WHERE objective_id=?", (oid,))
        for i, t in enumerate(tasks):
            conn.execute(
                "INSERT INTO subtasks (objective_id, task_key, order_idx, title, description, depends_on,"
                " suggested_tools, status) VALUES (?,?,?,?,?,?,?,?)",
                (oid, t["id"], i, t["title"], t["description"], _json(t.get("depends_on", [])),
                 _json(t.get("suggested_tools", [])), t.get("status", "pending")),
            )


def sync_task(oid: str, task: dict) -> None:
    execute(
        "UPDATE subtasks SET status=?, result=?, attempts=?, steps=?, description=?,"
        " started_at=COALESCE(started_at, CASE WHEN ?='running' THEN datetime('now','localtime') END),"
        " finished_at=CASE WHEN ? IN ('completed','failed','skipped') THEN datetime('now','localtime') ELSE NULL END"
        " WHERE objective_id=? AND task_key=?",
        (task["status"], task.get("result"), task.get("attempts", 0), task.get("steps", 0), task["description"],
         task["status"], task["status"], oid, task["id"]),
    )


def get_subtasks(oid: str) -> list[dict]:
    rows = query("SELECT * FROM subtasks WHERE objective_id=? ORDER BY order_idx", (oid,))
    for r in rows:
        r["depends_on"] = json.loads(r["depends_on"])
        r["suggested_tools"] = json.loads(r["suggested_tools"])
    return rows


# --- tool calls, errors, events, messages ------------------------------------------

def log_tool_call(oid: str, task_key: str | None, call_id: str, tool: str, args: dict, *, status: str,
                  output: str | None = None, error: str | None = None, attempt: int = 1, duration_ms: int = 0) -> int:
    return execute(
        "INSERT INTO tool_calls (objective_id, task_key, call_id, tool_name, arguments, output, status, error, attempt,"
        " duration_ms) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (oid, task_key, call_id, tool, _json(args), output, status, error, attempt, duration_ms),
    )


def get_tool_calls(oid: str | None = None, limit: int = 500) -> list[dict]:
    if oid:
        return query("SELECT * FROM tool_calls WHERE objective_id=? ORDER BY id DESC LIMIT ?", (oid, limit))
    return query("SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,))


def log_error(oid: str, task_key: str | None, tool: str | None, error_type: str, message: str,
              attempt: int = 1, recovery_action: str | None = None) -> None:
    execute(
        "INSERT INTO errors (objective_id, task_key, tool_name, error_type, message, attempt, recovery_action)"
        " VALUES (?,?,?,?,?,?,?)",
        (oid, task_key, tool, error_type, message[:2000], attempt, recovery_action),
    )


def get_errors(oid: str | None = None, limit: int = 500) -> list[dict]:
    if oid:
        return query("SELECT * FROM errors WHERE objective_id=? ORDER BY id DESC LIMIT ?", (oid, limit))
    return query("SELECT e.*, o.title AS objective_title FROM errors e JOIN objectives o ON o.id=e.objective_id"
                 " ORDER BY e.id DESC LIMIT ?", (limit,))


def log_event(oid: str, kind: str, message: str, task_key: str | None = None, data: Any = None) -> None:
    execute("INSERT INTO events (objective_id, task_key, kind, message, data) VALUES (?,?,?,?,?)",
            (oid, task_key, kind, message[:2000], _json(data) if data is not None else None))


def get_events(oid: str, after_id: int = 0) -> list[dict]:
    return query("SELECT * FROM events WHERE objective_id=? AND id>? ORDER BY id", (oid, after_id))


def log_message(oid: str, task_key: str | None, role: str, content: str) -> None:
    if content and content.strip():
        execute("INSERT INTO messages (objective_id, task_key, role, content) VALUES (?,?,?,?)",
                (oid, task_key, role, content[:8000]))


def get_messages(oid: str) -> list[dict]:
    return query("SELECT * FROM messages WHERE objective_id=? ORDER BY id", (oid,))


# --- approvals ---------------------------------------------------------------------

def create_approval(oid: str, task_key: str | None, call_id: str, tool: str, args: dict, reason: str) -> dict:
    """Idempotent: a graph node that is re-run after resuming must not create a second request."""
    existing = query_one("SELECT * FROM approvals WHERE objective_id=? AND call_id=?", (oid, call_id))
    if existing:
        return existing
    execute("INSERT INTO approvals (objective_id, task_key, call_id, tool_name, arguments, reason) VALUES (?,?,?,?,?,?)",
            (oid, task_key, call_id, tool, _json(args), reason))
    return query_one("SELECT * FROM approvals WHERE objective_id=? AND call_id=?", (oid, call_id))  # type: ignore


def decide_approval(approval_id: int, approved: bool, comment: str = "", decided_by: str = "user") -> dict | None:
    with transaction() as conn:
        row = conn.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
        if row is None or row["status"] != "pending":
            return None
        conn.execute("UPDATE approvals SET status=?, comment=?, decided_by=?, decided_at=datetime('now','localtime')"
                     " WHERE id=?", ("approved" if approved else "rejected", comment[:1000], decided_by, approval_id))
    return query_one("SELECT * FROM approvals WHERE id=?", (approval_id,))


def get_approval(approval_id: int) -> dict | None:
    return query_one("SELECT * FROM approvals WHERE id=?", (approval_id,))


def get_approvals(status: str | None = None, oid: str | None = None) -> list[dict]:
    sql = "SELECT a.*, o.title AS objective_title FROM approvals a JOIN objectives o ON o.id=a.objective_id WHERE 1=1"
    params: list = []
    if status:
        sql += " AND a.status=?"
        params.append(status)
    if oid:
        sql += " AND a.objective_id=?"
        params.append(oid)
    return query(sql + " ORDER BY a.id DESC", params)


# --- artifacts ---------------------------------------------------------------------

def add_artifact(oid: str, kind: str, title: str, path: str) -> None:
    execute("INSERT INTO artifacts (objective_id, kind, title, path) VALUES (?,?,?,?)", (oid, kind, title, path))


def get_artifacts(oid: str | None = None) -> list[dict]:
    if oid:
        return query("SELECT * FROM artifacts WHERE objective_id=? ORDER BY id", (oid,))
    return query("SELECT a.*, o.title AS objective_title FROM artifacts a JOIN objectives o ON o.id=a.objective_id"
                 " ORDER BY a.id DESC")


# --- analytics ---------------------------------------------------------------------

def stats() -> dict:
    one = lambda sql, p=(): (query_one(sql, p) or {}).get("n", 0) or 0  # noqa: E731
    return {
        "objectives": one("SELECT COUNT(*) n FROM objectives"),
        "completed": one("SELECT COUNT(*) n FROM objectives WHERE status='completed'"),
        "running": one("SELECT COUNT(*) n FROM objectives WHERE status IN ('planning','running')"),
        "awaiting": one("SELECT COUNT(*) n FROM approvals WHERE status='pending'"),
        "failed": one("SELECT COUNT(*) n FROM objectives WHERE status='failed'"),
        "tool_calls": one("SELECT COUNT(*) n FROM tool_calls"),
        "tool_success": one("SELECT COUNT(*) n FROM tool_calls WHERE status='success'"),
        "errors": one("SELECT COUNT(*) n FROM errors"),
        "recovered": one("SELECT COUNT(*) n FROM errors WHERE recovery_action IS NOT NULL AND recovery_action!='none'"),
        "subtasks_done": one("SELECT COUNT(*) n FROM subtasks WHERE status='completed'"),
        "subtasks_total": one("SELECT COUNT(*) n FROM subtasks"),
        "approvals_approved": one("SELECT COUNT(*) n FROM approvals WHERE status='approved'"),
        "approvals_rejected": one("SELECT COUNT(*) n FROM approvals WHERE status='rejected'"),
        "reports": one("SELECT COUNT(*) n FROM artifacts WHERE kind='report_pdf'"),
    }


def tool_usage() -> list[dict]:
    return query("SELECT tool_name, COUNT(*) AS calls, SUM(status='success') AS ok, SUM(status='error') AS failed,"
                 " CAST(AVG(duration_ms) AS INTEGER) AS avg_ms FROM tool_calls GROUP BY tool_name ORDER BY calls DESC")


def status_breakdown() -> list[dict]:
    return query("SELECT status, COUNT(*) AS n FROM objectives GROUP BY status")
