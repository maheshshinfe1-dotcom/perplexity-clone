import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

DB_PATH = Path("threads.db")


def _load_database_url() -> str:
    """Reads DATABASE_URL from local .env first, then cloud environment variables."""
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "DATABASE_URL":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val

    url = (os.getenv("DATABASE_URL") or "").strip().strip('"').strip("'")
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


DATABASE_URL = _load_database_url()
USE_POSTGRES = bool(DATABASE_URL and psycopg is not None)


def get_storage_backend() -> str:
    return "postgres" if USE_POSTGRES else "sqlite"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_sqlite_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _get_pg_conn():
    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
        connect_timeout=10,
    )


def init_db() -> None:
    """Initializes tables and migrates images_json on PostgreSQL or SQLite."""
    global USE_POSTGRES
    if USE_POSTGRES:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS threads (
                            id TEXT PRIMARY KEY,
                            title TEXT NOT NULL,
                            focus TEXT NOT NULL DEFAULT 'web',
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS turns (
                            id SERIAL PRIMARY KEY,
                            thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                            query TEXT NOT NULL,
                            focus TEXT NOT NULL DEFAULT 'web',
                            sources_json TEXT NOT NULL DEFAULT '[]',
                            images_json TEXT NOT NULL DEFAULT '[]',
                            answer TEXT NOT NULL,
                            followups_json TEXT NOT NULL DEFAULT '[]',
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        "ALTER TABLE turns ADD COLUMN IF NOT EXISTS images_json TEXT NOT NULL DEFAULT '[]'"
                    )
                conn.commit()
            print("[DB] Connected to Cloud PostgreSQL")
            return
        except Exception as e:
            print(f"[DB WARN] PostgreSQL init failed ({type(e).__name__}: {e}). Falling back to SQLite.")
            USE_POSTGRES = False

    with _get_sqlite_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS threads (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                focus TEXT NOT NULL DEFAULT 'web',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                query TEXT NOT NULL,
                focus TEXT NOT NULL DEFAULT 'web',
                sources_json TEXT NOT NULL DEFAULT '[]',
                images_json TEXT NOT NULL DEFAULT '[]',
                answer TEXT NOT NULL,
                followups_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
            )
            """
        )
        cols = [row["name"] for row in conn.execute("PRAGMA table_info(turns)").fetchall()]
        if "images_json" not in cols:
            conn.execute("ALTER TABLE turns ADD COLUMN images_json TEXT NOT NULL DEFAULT '[]'")
        conn.commit()
    print("[DB] Using local SQLite (threads.db)")


def create_thread(title: str, focus: str = "web") -> dict:
    thread_id = uuid.uuid4().hex[:12]
    clean_title = (title.strip()[:80] + ("..." if len(title.strip()) > 80 else "")) or "Untitled Thread"
    now = _now_iso()

    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO threads (id, title, focus, created_at, updated_at) VALUES (%s, %s, %s, %s, %s)",
                    (thread_id, clean_title, focus, now, now),
                )
            conn.commit()
    else:
        with _get_sqlite_conn() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, focus, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (thread_id, clean_title, focus, now, now),
            )
            conn.commit()

    return {
        "id": thread_id,
        "title": clean_title,
        "focus": focus,
        "created_at": now,
        "updated_at": now,
    }


def thread_exists(thread_id: str) -> bool:
    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM threads WHERE id = %s", (thread_id,))
                return cur.fetchone() is not None

    with _get_sqlite_conn() as conn:
        row = conn.execute("SELECT 1 FROM threads WHERE id = ?", (thread_id,)).fetchone()
        return row is not None


def save_turn(
    thread_id: str,
    query: str,
    focus: str,
    sources: list[dict],
    answer: str,
    followups: list[str],
    images: list[dict] | None = None,
) -> None:
    now = _now_iso()
    sources_str = json.dumps(sources or [])
    images_str = json.dumps(images or [])
    followups_str = json.dumps(followups or [])

    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO turns (thread_id, query, focus, sources_json, images_json, answer, followups_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (thread_id, query, focus, sources_str, images_str, answer, followups_str, now),
                )
                cur.execute(
                    "UPDATE threads SET updated_at = %s, focus = %s WHERE id = %s",
                    (now, focus, thread_id),
                )
            conn.commit()
    else:
        with _get_sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO turns (thread_id, query, focus, sources_json, images_json, answer, followups_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (thread_id, query, focus, sources_str, images_str, answer, followups_str, now),
            )
            conn.execute(
                "UPDATE threads SET updated_at = ?, focus = ? WHERE id = ?",
                (now, focus, thread_id),
            )
            conn.commit()


def list_threads(limit: int = 40) -> list[dict]:
    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, focus, created_at, updated_at FROM threads ORDER BY updated_at DESC LIMIT %s",
                    (limit,),
                )
                return [dict(row) for row in cur.fetchall()]

    with _get_sqlite_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, focus, created_at, updated_at FROM threads ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_thread(thread_id: str) -> dict | None:
    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, focus, created_at, updated_at FROM threads WHERE id = %s",
                    (thread_id,),
                )
                thread_row = cur.fetchone()
                if not thread_row:
                    return None
                cur.execute(
                    """
                    SELECT id, query, focus, sources_json, images_json, answer, followups_json, created_at
                    FROM turns
                    WHERE thread_id = %s
                    ORDER BY id ASC
                    """,
                    (thread_id,),
                )
                turn_rows = cur.fetchall()
    else:
        with _get_sqlite_conn() as conn:
            thread_row = conn.execute(
                "SELECT id, title, focus, created_at, updated_at FROM threads WHERE id = ?",
                (thread_id,),
            ).fetchone()
            if not thread_row:
                return None
            turn_rows = conn.execute(
                """
                SELECT id, query, focus, sources_json, images_json, answer, followups_json, created_at
                FROM turns
                WHERE thread_id = ?
                ORDER BY id ASC
                """,
                (thread_id,),
            ).fetchall()

    turns = []
    for r in turn_rows:
        row_dict = dict(r)
        turns.append({
            "id": row_dict["id"],
            "query": row_dict["query"],
            "focus": row_dict["focus"],
            "sources": json.loads(row_dict.get("sources_json") or "[]"),
            "images": json.loads(row_dict.get("images_json") or "[]"),
            "answer": row_dict["answer"],
            "followups": json.loads(row_dict.get("followups_json") or "[]"),
            "created_at": row_dict["created_at"],
        })

    result = dict(thread_row)
    result["turns"] = turns
    return result


def delete_thread(thread_id: str) -> bool:
    if USE_POSTGRES:
        with _get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM threads WHERE id = %s", (thread_id,))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    with _get_sqlite_conn() as conn:
        cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
        conn.commit()
        return cur.rowcount > 0
