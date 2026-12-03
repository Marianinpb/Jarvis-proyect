from contextlib import contextmanager
import csv
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


TELEMETRY_COLUMNS = [
    "id",
    "timestamp",
    "linux_user",
    "mode",
    "query_preview",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "usage_exact",
    "llm_calls",
    "peak_prompt_tokens",
    "tools_injected_count",
    "tools_called_count",
    "laya_tool_ms",
    "laya_ctx_ms",
    "planner_ms",
    "llm_ms",
    "total_ms",
    "history_msgs_before",
    "history_msgs_after",
    "memory_chars_injected",
    "plan_steps_count",
    "command_kb_hits",
    "status",
]


class TelemetryStore:
    """
    Registro ligero de métricas por turno en SQLite (shared_dir / telemetry.db)
    para evaluación experimental de consumo de tokens, compresión Laya y latencia.
    """

    def __init__(self, shared_dir: Path):
        self.shared_dir = Path(shared_dir)
        try:
            self.shared_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self.db_path = self.shared_dir / "telemetry.db"
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS turn_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        linux_user TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        query_preview TEXT,
                        prompt_tokens INTEGER DEFAULT 0,
                        completion_tokens INTEGER DEFAULT 0,
                        total_tokens INTEGER DEFAULT 0,
                        usage_exact INTEGER DEFAULT 0,
                        llm_calls INTEGER DEFAULT 0,
                        peak_prompt_tokens INTEGER DEFAULT 0,
                        tools_injected_count INTEGER DEFAULT 0,
                        tools_called_count INTEGER DEFAULT 0,
                        laya_tool_ms REAL DEFAULT 0.0,
                        laya_ctx_ms REAL DEFAULT 0.0,
                        planner_ms REAL DEFAULT 0.0,
                        llm_ms REAL DEFAULT 0.0,
                        total_ms REAL DEFAULT 0.0,
                        history_msgs_before INTEGER DEFAULT 0,
                        history_msgs_after INTEGER DEFAULT 0,
                        memory_chars_injected INTEGER DEFAULT 0,
                        plan_steps_count INTEGER DEFAULT 0,
                        command_kb_hits INTEGER DEFAULT 0,
                        status TEXT DEFAULT 'ok'
                    );
                    CREATE INDEX IF NOT EXISTS idx_turn_metrics_user_ts
                        ON turn_metrics(linux_user, timestamp DESC);
                    """
                )
        except Exception as e:
            print(f"⚠️ [TELEMETRY] Error inicializando SQLite en {self.db_path}: {e}")

    def record_turn(self, metrics: Dict[str, Any]) -> None:
        """Inserta una fila de métricas de turno de forma defensiva."""
        try:
            prompt_tok = int(metrics.get("prompt_tokens", 0) or 0)
            comp_tok = int(metrics.get("completion_tokens", 0) or 0)
            total_tok = int(metrics.get("total_tokens", 0) or (prompt_tok + comp_tok))
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO turn_metrics (
                        timestamp, linux_user, mode, query_preview,
                        prompt_tokens, completion_tokens, total_tokens, usage_exact,
                        llm_calls, peak_prompt_tokens,
                        tools_injected_count, tools_called_count,
                        laya_tool_ms, laya_ctx_ms, planner_ms, llm_ms, total_ms,
                        history_msgs_before, history_msgs_after, memory_chars_injected,
                        plan_steps_count, command_kb_hits, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        float(metrics.get("timestamp", time.time())),
                        str(metrics.get("linux_user", "unknown")),
                        str(metrics.get("mode", "direct")),
                        str(metrics.get("query_preview", ""))[:160],
                        prompt_tok,
                        comp_tok,
                        total_tok,
                        1 if metrics.get("usage_exact") else 0,
                        int(metrics.get("llm_calls", 0) or 0),
                        int(metrics.get("peak_prompt_tokens", 0) or 0),
                        int(metrics.get("tools_injected_count", 0) or 0),
                        int(metrics.get("tools_called_count", 0) or 0),
                        round(float(metrics.get("laya_tool_ms", 0.0) or 0.0), 2),
                        round(float(metrics.get("laya_ctx_ms", 0.0) or 0.0), 2),
                        round(float(metrics.get("planner_ms", 0.0) or 0.0), 2),
                        round(float(metrics.get("llm_ms", 0.0) or 0.0), 2),
                        round(float(metrics.get("total_ms", 0.0) or 0.0), 2),
                        int(metrics.get("history_msgs_before", 0) or 0),
                        int(metrics.get("history_msgs_after", 0) or 0),
                        int(metrics.get("memory_chars_injected", 0) or 0),
                        int(metrics.get("plan_steps_count", 0) or 0),
                        int(metrics.get("command_kb_hits", 0) or 0),
                        str(metrics.get("status", "ok")),
                    ),
                )
        except Exception as e:
            print(f"⚠️ [TELEMETRY] Error registrando métricas de turno: {e}")

    def get_recent(self, linux_user: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                if linux_user:
                    rows = conn.execute(
                        "SELECT * FROM turn_metrics WHERE linux_user = ? ORDER BY id DESC LIMIT ?",
                        (linux_user, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM turn_metrics ORDER BY id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []

    def get_summary(self, linux_user: Optional[str] = None) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "total_turns": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "peak_prompt_tokens": 0,
            "avg_total_ms": 0.0,
            "avg_laya_ms": 0.0,
            "avg_llm_ms": 0.0,
            "total_kb_hits": 0,
            "context_compression_ratio": 0.0,
            "modes": {},
        }
        try:
            with self._connect() as conn:
                where = "WHERE linux_user = ?" if linux_user else ""
                params = (linux_user,) if linux_user else ()
                row = conn.execute(
                    f"""
                    SELECT
                        COUNT(*) AS total_turns,
                        COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                        COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
                        COALESCE(AVG(prompt_tokens), 0.0) AS avg_prompt_tokens,
                        COALESCE(AVG(completion_tokens), 0.0) AS avg_completion_tokens,
                        COALESCE(MAX(peak_prompt_tokens), 0) AS peak_prompt_tokens,
                        COALESCE(AVG(total_ms), 0.0) AS avg_total_ms,
                        COALESCE(AVG(laya_tool_ms + laya_ctx_ms), 0.0) AS avg_laya_ms,
                        COALESCE(AVG(llm_ms), 0.0) AS avg_llm_ms,
                        COALESCE(SUM(command_kb_hits), 0) AS total_kb_hits,
                        COALESCE(SUM(history_msgs_before), 0) AS sum_msgs_before,
                        COALESCE(SUM(history_msgs_after), 0) AS sum_msgs_after
                    FROM turn_metrics {where}
                    """,
                    params,
                ).fetchone()
                if row:
                    summary["total_turns"] = int(row["total_turns"])
                    summary["total_prompt_tokens"] = int(row["total_prompt_tokens"])
                    summary["total_completion_tokens"] = int(row["total_completion_tokens"])
                    summary["avg_prompt_tokens"] = round(float(row["avg_prompt_tokens"]), 1)
                    summary["avg_completion_tokens"] = round(float(row["avg_completion_tokens"]), 1)
                    summary["peak_prompt_tokens"] = int(row["peak_prompt_tokens"])
                    summary["avg_total_ms"] = round(float(row["avg_total_ms"]), 1)
                    summary["avg_laya_ms"] = round(float(row["avg_laya_ms"]), 1)
                    summary["avg_llm_ms"] = round(float(row["avg_llm_ms"]), 1)
                    summary["total_kb_hits"] = int(row["total_kb_hits"])
                    before_sum = int(row["sum_msgs_before"])
                    after_sum = int(row["sum_msgs_after"])
                    if before_sum > 0:
                        summary["context_compression_ratio"] = round(1.0 - (after_sum / before_sum), 3)

                mode_rows = conn.execute(
                    f"SELECT mode, COUNT(*) AS cnt FROM turn_metrics {where} GROUP BY mode",
                    params,
                ).fetchall()
                summary["modes"] = {r["mode"]: int(r["cnt"]) for r in mode_rows}
        except Exception as e:
            print(f"⚠️ [TELEMETRY] Error generando resumen: {e}")
        return summary

    def export_csv(self, out_path: Path, linux_user: Optional[str] = None) -> int:
        rows = self.get_recent(linux_user=linux_user, limit=100000)
        rows.reverse()  # Orden cronológico ascendente para gráficas de avances
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TELEMETRY_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        return len(rows)
