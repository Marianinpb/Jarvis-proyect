from contextlib import contextmanager
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


_SECRET_PATTERNS = [
    re.compile(
        r"(\b[A-Za-z0-9_]*(?:API_KEY|TOKEN|PASSWORD|PASSWD|SECRET|AUTH_KEY)[A-Za-z0-9_]*\s*=\s*)([^\s\"';]+|\"[^\"]*\"|'[^']*')",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(--?(?:api[-_]?key|token|password|secret)\s+)([^\s\"';]+|\"[^\"]*\"|'[^']*')",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", flags=re.IGNORECASE),
]

_HOME_PATH_PATTERN = re.compile(r"/home/[a-zA-Z0-9._-]+")


def sanitize_command(cmd: str) -> str:
    """Limpia credenciales y rutas personales (/home/<user>) antes de guardar en la DB compartida."""
    if not cmd or not isinstance(cmd, str):
        return ""
    cleaned = cmd.strip()
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub(r"\1<REDACTED>", cleaned)
    cleaned = _HOME_PATH_PATTERN.sub("/home/<user>", cleaned)
    return cleaned


def normalize_command(cmd: str) -> str:
    """Normaliza un comando sanitizado para comparaciones consistentes en command_kb.db."""
    cleaned = sanitize_command(cmd)
    if not cleaned:
        return ""
    collapsed = re.sub(r"\s+", " ", cleaned).strip().rstrip(";").strip()
    parts = collapsed.split(" ", 1)
    if len(parts) == 1:
        return parts[0].lower()
    return f"{parts[0].lower()} {parts[1]}"


def extract_error_signature(stderr: str, stdout: str = "") -> str:
    """Extrae la primera línea significativa de error (sanitizada) de stderr/stdout."""
    source = (stderr or "").strip() or (stdout or "").strip()
    if not source:
        return "command failed with non-zero exit code"

    lines = [ln.strip() for ln in source.splitlines() if ln.strip()]
    chosen = lines[0] if lines else source
    for ln in lines:
        low = ln.lower()
        if any(kw in low for kw in ("error", "fatal", "exception", "permission denied", "no such file", "not found", "traceback")):
            chosen = ln
            break

    chosen = sanitize_command(chosen)
    if len(chosen) > 220:
        chosen = chosen[:217] + "..."
    return chosen


def _extract_cmd_fts_terms(cmd_norm: str, max_terms: int = 8) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9_.\-/]{3,}", cmd_norm.lower())
    stopwords = {"sudo", "usr", "bin", "etc", "tmp", "home", "user", "opt", "var"}
    out: List[str] = []
    seen = set()
    for t in tokens:
        clean_t = t.strip(".-/")
        if len(clean_t) < 3 or clean_t in stopwords or clean_t in seen:
            continue
        seen.add(clean_t)
        out.append(clean_t)
        if len(out) >= max_terms:
            break
    return out


class CommandKnowledgeDB:
    """
    Base de conocimiento compartida del laboratorio en SQLite + FTS5:
    /opt/celab-bot/shared/command_kb.db
    Registra ejecuciones de comandos, fallos y pares verificados (comando fallido -> solución).
    """

    def __init__(self, shared_dir: Path):
        self.shared_dir = Path(shared_dir)
        try:
            self.shared_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self.db_path = self.shared_dir / "command_kb.db"
        self._fts_enabled = False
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
                    CREATE TABLE IF NOT EXISTS command_executions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        linux_user TEXT NOT NULL,
                        command_raw TEXT NOT NULL,
                        command_norm TEXT NOT NULL,
                        returncode INTEGER NOT NULL,
                        error_signature TEXT,
                        stderr_snippet TEXT,
                        created_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_cmd_exec_norm_rc
                        ON command_executions(command_norm, returncode, created_at DESC);

                    CREATE TABLE IF NOT EXISTS command_fixes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        failed_command_norm TEXT NOT NULL,
                        failed_command_example TEXT NOT NULL,
                        error_signature TEXT NOT NULL,
                        working_command TEXT NOT NULL,
                        fix_notes TEXT DEFAULT '',
                        success_count INTEGER DEFAULT 1,
                        created_at REAL NOT NULL,
                        last_used REAL NOT NULL,
                        UNIQUE(failed_command_norm, working_command)
                    );
                    CREATE INDEX IF NOT EXISTS idx_cmd_fixes_norm
                        ON command_fixes(failed_command_norm, success_count DESC);
                    """
                )

                try:
                    conn.executescript(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS command_fixes_fts USING fts5(
                            failed_command_example,
                            error_signature,
                            working_command,
                            fix_notes,
                            content='command_fixes',
                            content_rowid='id'
                        );

                        CREATE TRIGGER IF NOT EXISTS command_fixes_ai AFTER INSERT ON command_fixes BEGIN
                            INSERT INTO command_fixes_fts(rowid, failed_command_example, error_signature, working_command, fix_notes)
                            VALUES (new.id, new.failed_command_example, new.error_signature, new.working_command, COALESCE(new.fix_notes, ''));
                        END;

                        CREATE TRIGGER IF NOT EXISTS command_fixes_ad AFTER DELETE ON command_fixes BEGIN
                            INSERT INTO command_fixes_fts(command_fixes_fts, rowid, failed_command_example, error_signature, working_command, fix_notes)
                            VALUES ('delete', old.id, old.failed_command_example, old.error_signature, old.working_command, COALESCE(old.fix_notes, ''));
                        END;

                        CREATE TRIGGER IF NOT EXISTS command_fixes_au AFTER UPDATE ON command_fixes BEGIN
                            INSERT INTO command_fixes_fts(command_fixes_fts, rowid, failed_command_example, error_signature, working_command, fix_notes)
                            VALUES ('delete', old.id, old.failed_command_example, old.error_signature, old.working_command, COALESCE(old.fix_notes, ''));
                            INSERT INTO command_fixes_fts(rowid, failed_command_example, error_signature, working_command, fix_notes)
                            VALUES (new.id, new.failed_command_example, new.error_signature, new.working_command, COALESCE(new.fix_notes, ''));
                        END;
                        """
                    )
                    self._fts_enabled = True
                except sqlite3.OperationalError:
                    self._fts_enabled = False
        except Exception as e:
            print(f"⚠️ [COMMAND KB] Error inicializando SQLite en {self.db_path}: {e}")

    def record_execution(
        self,
        linux_user: str,
        command: str,
        returncode: int,
        stderr: str = "",
        stdout: str = "",
    ) -> str:
        """Registra una ejecución sanitizada en command_executions y retorna error_signature si falló."""
        cmd_sanitized = sanitize_command(command)
        cmd_norm = normalize_command(command)
        if not cmd_norm:
            return ""

        rc = int(returncode)
        sig = extract_error_signature(stderr, stdout) if rc != 0 else ""
        snippet = sanitize_command((stderr or "")[:600]) if rc != 0 else ""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO command_executions (
                        linux_user, command_raw, command_norm, returncode,
                        error_signature, stderr_snippet, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (linux_user, cmd_sanitized, cmd_norm, rc, sig, snippet, time.time()),
                )
        except Exception as e:
            print(f"⚠️ [COMMAND KB] Error registrando ejecución: {e}")
        return sig

    def record_fix(
        self,
        failed_command: str,
        error_signature: str,
        working_command: str,
        fix_notes: str = "",
    ) -> bool:
        """Guarda o incrementa un par verificado (comando fallido -> comando funcional)."""
        failed_norm = normalize_command(failed_command)
        working_norm = normalize_command(working_command)
        if not failed_norm or not working_norm or failed_norm == working_norm:
            return False

        failed_example = sanitize_command(failed_command)
        working_clean = sanitize_command(working_command)
        sig_clean = sanitize_command(error_signature or "command error")[:220]
        now = time.time()

        try:
            with self._connect() as conn:
                existing = conn.execute(
                    """
                    SELECT id, success_count FROM command_fixes
                    WHERE failed_command_norm = ? AND working_command = ?
                    """,
                    (failed_norm, working_clean),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE command_fixes
                        SET success_count = ?, last_used = ?, error_signature = ?,
                            fix_notes = COALESCE(NULLIF(?, ''), fix_notes)
                        WHERE id = ?
                        """,
                        (int(existing["success_count"]) + 1, now, sig_clean, fix_notes, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO command_fixes (
                            failed_command_norm, failed_command_example, error_signature,
                            working_command, fix_notes, success_count, created_at, last_used
                        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (failed_norm, failed_example, sig_clean, working_clean, fix_notes, now, now),
                    )
                return True
        except Exception as e:
            print(f"⚠️ [COMMAND KB] Error guardando fix: {e}")
            return False

    def check_command(self, command: str) -> Dict[str, Any]:
        """
        Consulta command_kb.db antes de pedir confirmación o ejecutar un comando:
        - 'has_fix': existe una solución verificada previa.
        - 'known_failure': el comando exacto falló sin un éxito posterior.
        - 'ok': sin alertas conocidas.
        """
        cmd_norm = normalize_command(command)
        if not cmd_norm:
            return {"status": "ok"}

        base_bin = cmd_norm.split(" ", 1)[0]
        now = time.time()

        try:
            with self._connect() as conn:
                # 1. Coincidencia exacta en command_fixes
                row = conn.execute(
                    """
                    SELECT id, failed_command_example, error_signature, working_command, fix_notes, success_count
                    FROM command_fixes
                    WHERE failed_command_norm = ?
                    ORDER BY success_count DESC, last_used DESC
                    LIMIT 1
                    """,
                    (cmd_norm,),
                ).fetchone()

                # 2. Búsqueda FTS5 filtrada estrictamente al mismo binario base
                if not row and self._fts_enabled:
                    terms = _extract_cmd_fts_terms(cmd_norm)
                    if terms:
                        fts_q = " OR ".join(f'"{t}"' for t in terms)
                        try:
                            candidates = conn.execute(
                                """
                                SELECT cf.id, cf.failed_command_norm, cf.failed_command_example,
                                       cf.error_signature, cf.working_command, cf.fix_notes, cf.success_count
                                FROM command_fixes_fts f
                                JOIN command_fixes cf ON cf.id = f.rowid
                                WHERE command_fixes_fts MATCH ?
                                ORDER BY bm25(command_fixes_fts), cf.success_count DESC
                                LIMIT 5
                                """,
                                (fts_q,),
                            ).fetchall()
                            for cand in candidates:
                                cand_bin = (cand["failed_command_norm"] or "").split(" ", 1)[0]
                                if cand_bin == base_bin and normalize_command(cand["working_command"]) != cmd_norm:
                                    row = cand
                                    break
                        except sqlite3.OperationalError:
                            pass

                if row:
                    conn.execute("UPDATE command_fixes SET last_used = ? WHERE id = ?", (now, row["id"]))
                    return {
                        "status": "has_fix",
                        "id": row["id"],
                        "failed_command": row["failed_command_example"],
                        "error_signature": row["error_signature"],
                        "working_command": row["working_command"],
                        "fix_notes": row["fix_notes"] or "",
                        "success_count": int(row["success_count"] or 1),
                    }

                # 3. Revisar fallos previos exactos sin éxito posterior
                last_ok = conn.execute(
                    """
                    SELECT MAX(created_at) AS ts FROM command_executions
                    WHERE command_norm = ? AND returncode = 0
                    """,
                    (cmd_norm,),
                ).fetchone()
                last_ok_ts = float(last_ok["ts"]) if last_ok and last_ok["ts"] is not None else 0.0

                fail_rows = conn.execute(
                    """
                    SELECT error_signature, created_at FROM command_executions
                    WHERE command_norm = ? AND returncode != 0 AND created_at > ?
                    ORDER BY created_at DESC
                    """,
                    (cmd_norm, last_ok_ts),
                ).fetchall()

                if fail_rows:
                    return {
                        "status": "known_failure",
                        "error_signature": fail_rows[0]["error_signature"] or "non-zero exit code",
                        "fail_count": len(fail_rows),
                    }

        except Exception as e:
            print(f"⚠️ [COMMAND KB] Error consultando comando: {e}")

        return {"status": "ok"}

    def list_fixes(self, limit: int = 30) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, failed_command_example, error_signature, working_command,
                           fix_notes, success_count, created_at, last_used
                    FROM command_fixes
                    ORDER BY success_count DESC, last_used DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []

    def list_recent_executions(self, limit: int = 20) -> List[Dict[str, Any]]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, linux_user, command_norm, returncode, error_signature, created_at
                    FROM command_executions
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []

    def delete_fix(self, fix_id: int) -> bool:
        try:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM command_fixes WHERE id = ?", (fix_id,))
                return cur.rowcount > 0
        except Exception:
            return False

    def get_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "db_path": str(self.db_path),
            "fts_enabled": self._fts_enabled,
            "total_executions": 0,
            "total_failures": 0,
            "total_fixes": 0,
        }
        try:
            with self._connect() as conn:
                stats["total_executions"] = conn.execute("SELECT COUNT(*) FROM command_executions").fetchone()[0]
                stats["total_failures"] = conn.execute("SELECT COUNT(*) FROM command_executions WHERE returncode != 0").fetchone()[0]
                stats["total_fixes"] = conn.execute("SELECT COUNT(*) FROM command_fixes").fetchone()[0]
        except Exception:
            pass
        return stats
