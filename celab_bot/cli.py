#!/usr/bin/env python3
"""
Módulo CLI de administración y servicio para celab-bot.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from celab_bot.command_kb import CommandKnowledgeDB
from celab_bot.config import load_config
from celab_bot.memory import UserMemoryStore
from celab_bot.telemetry import TelemetryStore
from celab_bot.users import is_admin_user, link_user, load_users, unlink_user


def cmd_link(args):
    ok, msg = link_user(args.openwebui_user, args.linux_user)
    if ok:
        print(f"✅ {msg}")
        admin_tag = " (ADMIN)" if is_admin_user(args.linux_user) else ""
        print(f"   Identidad asignada: OpenWebUI '{args.openwebui_user}' ➔ Linux '{args.linux_user}'{admin_tag}")
    else:
        print(f"❌ {msg}")
        sys.exit(1)


def cmd_unlink(args):
    ok, msg = unlink_user(args.openwebui_user)
    if ok:
        print(f"✅ {msg}")
    else:
        print(f"❌ {msg}")
        sys.exit(1)


def cmd_users(args):
    users = load_users()
    if not users:
        print("ℹ️ No hay usuarios vinculados todavía.")
        print("   Usa: sudo celab-bot link <openwebui_user> <linux_user>")
        return

    print("📋 Vinculaciones OpenWebUI ➔ Linux:")
    print("-" * 55)
    print(f"{'OpenWebUI User / Email':<30} {'Linux User':<15} {'Rol':<10}")
    print("-" * 55)
    for ow, lx in sorted(users.items()):
        role = "ADMIN" if is_admin_user(lx) else "user"
        print(f"{ow:<30} {lx:<15} {role:<10}")
    print("-" * 55)


def cmd_memory(args):
    store = UserMemoryStore(args.linux_user)
    stats = store.get_stats()
    print(f"🧠 Base de Datos de Memoria SQLite — Usuario: {args.linux_user}")
    print(f"   Ruta DB: {stats['db_path']} (FTS5: {'ON' if stats['fts_enabled'] else 'OFF'})")
    print(f"   Mensajes clasificados: {stats['total_messages']} | Traducciones cacheadas: {stats['total_translations']}")
    print("   Recuerdos activos por categoría:")
    for cat, count in stats["memories_by_category"].items():
        print(f"     • {cat}: {count}")

    if args.show_all:
        all_mems = store.get_all()
        print("\n📚 Recuerdos guardados:")
        for cat, items in all_mems.items():
            if items:
                print(f"\n  [{cat}]")
                for idx, item in enumerate(items, 1):
                    print(f"    {idx}. {item[:180]}")

    if args.recent:
        recent = store.get_recent_messages(limit=args.recent)
        print(f"\n🕒 Últimos {len(recent)} mensajes clasificados por Laya:")
        for m in recent:
            rel = f"{m['is_relevant_score']:.2f}" if m["is_relevant_score"] is not None else "-"
            st = f"{m['should_store_score']:.2f}" if m["should_store_score"] is not None else "-"
            print(f"  #{m['id']} [{m['category'] or 'n/a'} | rel={rel} store={st}] {m['content'][:120]}")


def cmd_fixes(args):
    cfg = load_config()
    kb = CommandKnowledgeDB(cfg.shared_dir)
    if args.delete_id is not None:
        ok = kb.delete_fix(args.delete_id)
        if ok:
            print(f"✅ Solución #{args.delete_id} eliminada de command_kb.db.")
        else:
            print(f"❌ No se encontró la solución #{args.delete_id}.")
        return

    stats = kb.get_stats()
    print(f"🛠️ Base de Conocimiento de Comandos (Compartida): {stats['db_path']}")
    print(
        f"   FTS5: {'ON' if stats['fts_enabled'] else 'OFF'} | "
        f"Ejecuciones: {stats['total_executions']} | "
        f"Fallos: {stats['total_failures']} | "
        f"Soluciones aprendidas: {stats['total_fixes']}"
    )

    fixes = kb.list_fixes(limit=args.limit)
    if fixes:
        print("\n✅ Pares verificados (comando fallido -> solución):")
        for fx in fixes:
            print(f"  #{fx['id']} (x{fx['success_count']}) FAIL: {fx['failed_command_example']}")
            print(f"     ERR: {fx['error_signature']}")
            print(f"     FIX: {fx['working_command']}")
    else:
        print("\nℹ️ Aún no hay soluciones registradas automáticamente.")

    if args.recent > 0:
        recent = kb.list_recent_executions(limit=args.recent)
        print(f"\n🕒 Últimas {len(recent)} ejecuciones de terminal:")
        for ex in recent:
            tag = "OK" if ex["returncode"] == 0 else f"ERR({ex['returncode']})"
            err = f" | {ex['error_signature']}" if ex["error_signature"] else ""
            print(f"  #{ex['id']} [{tag}] ({ex['linux_user']}) {ex['command_norm']}{err}")


def cmd_stats(args):
    cfg = load_config()
    tel = TelemetryStore(cfg.shared_dir)

    if args.csv:
        count = tel.export_csv(Path(args.csv), linux_user=args.user)
        print(f"📁 Exportadas {count} filas de telemetría a: {args.csv}")
        return

    summary = tel.get_summary(linux_user=args.user)
    scope = args.user or "todos los usuarios"
    print(f"📊 Telemetría CELab Bot ({scope}) — {summary['db_path']}")
    print(
        f"   Turnos: {summary['total_turns']} | Modos: {summary['modes']}\n"
        f"   Tokens Prompt (Total / Promedio / Pico): {summary['total_prompt_tokens']} / {summary['avg_prompt_tokens']} / {summary['peak_prompt_tokens']}\n"
        f"   Tokens Respuesta (Total / Promedio): {summary['total_completion_tokens']} / {summary['avg_completion_tokens']}\n"
        f"   Latencia promedio -> Total: {summary['avg_total_ms']} ms | LLM: {summary['avg_llm_ms']} ms | Laya: {summary['avg_laya_ms']} ms\n"
        f"   Compresión promedio historial Laya: {summary['context_compression_ratio'] * 100:.1f}% | Aciertos Command KB: {summary['total_kb_hits']}"
    )

    recent = tel.get_recent(linux_user=args.user, limit=args.limit)
    if recent:
        print(f"\n🕒 Últimos {len(recent)} turnos:")
        for r in recent:
            exact_flag = "exact" if r["usage_exact"] else "est"
            print(
                f"  #{r['id']} [{r['mode']}/{r['status']}] user={r['linux_user']} | "
                f"in={r['prompt_tokens']} out={r['completion_tokens']} ({exact_flag}) | "
                f"tools={r['tools_injected_count']}/{r['tools_called_count']} | "
                f"laya={r['laya_tool_ms'] + r['laya_ctx_ms']:.0f}ms total={r['total_ms']:.0f}ms | "
                f"{r['query_preview'][:50]}"
            )


def cmd_status(args):
    subprocess.run(["systemctl", "status", "celab-bot.service"])


def cmd_logs(args):
    subprocess.run(["journalctl", "-u", "celab-bot.service", "-f", "-n", "50"])


def cmd_restart(args):
    print("🔄 Reiniciando celab-bot.service...")
    subprocess.run(["systemctl", "restart", "celab-bot.service"])


def cmd_update(args):
    root_dir = Path(__file__).resolve().parent.parent
    print("🚀 Actualizando CELab bot desde GitHub...")
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", str(root_dir)], cwd=str(root_dir))
    subprocess.run(["git", "fetch", "origin"], cwd=str(root_dir))
    res = subprocess.run(["git", "reset", "--hard", "origin/master"], cwd=str(root_dir))
    if res.returncode != 0:
        subprocess.run(["git", "reset", "--hard", "origin/main"], cwd=str(root_dir))

    venv_dir = root_dir / "venv"
    import shutil
    uv_bin = None
    for cand in ["uv", str(Path.home() / ".local" / "bin" / "uv"), "/root/.local/bin/uv"]:
        if shutil.which(cand) or Path(cand).is_file():
            uv_bin = cand
            break

    if uv_bin and venv_dir.is_dir():
        subprocess.run([uv_bin, "pip", "install", "--python", str(venv_dir), "-e", "."], cwd=str(root_dir))
    elif venv_dir.is_dir() and (venv_dir / "bin" / "pip").is_file():
        subprocess.run([str(venv_dir / "bin" / "pip"), "install", "-e", "."], cwd=str(root_dir))

    if os.name == "posix":
        subprocess.run(["chown", "-R", "celab-bot:celab-users", str(root_dir)])

    print("🔄 Reiniciando servicio...")
    subprocess.run(["systemctl", "restart", "celab-bot.service"])
    print("✅ Actualización completada con éxito.")


def cmd_serve(args):
    import uvicorn
    from celab_bot.server import create_app
    config = load_config(args.config)
    app = create_app(config)
    print(f"🚀 Iniciando CELab Bot API en {config.server_host}:{config.server_port}...")
    uvicorn.run(app, host=config.server_host, port=config.server_port, log_level="info")


def main():
    parser = argparse.ArgumentParser(description="CELab Bot CLI de administración y servicio")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Link
    p_link = subparsers.add_parser("link", help="Vincular usuario de OpenWebUI con usuario Linux")
    p_link.add_argument("openwebui_user", help="Nombre o email que aparece en OpenWebUI")
    p_link.add_argument("linux_user", help="Nombre de usuario real en Linux")
    p_link.set_defaults(func=cmd_link)

    # Unlink
    p_unlink = subparsers.add_parser("unlink", help="Eliminar vinculación de usuario")
    p_unlink.add_argument("openwebui_user", help="Nombre o email en OpenWebUI a desvincular")
    p_unlink.set_defaults(func=cmd_unlink)

    # Users
    p_users = subparsers.add_parser("users", help="Listar usuarios vinculados")
    p_users.set_defaults(func=cmd_users)

    # Memory DB Inspector
    p_mem = subparsers.add_parser("memory", help="Inspeccionar base de datos SQLite de memoria de un usuario")
    p_mem.add_argument("linux_user", help="Usuario Linux cuya memoria SQLite deseas inspeccionar")
    p_mem.add_argument("--all", dest="show_all", action="store_true", help="Mostrar todos los recuerdos guardados")
    p_mem.add_argument("--recent", type=int, default=0, help="Mostrar los últimos N mensajes clasificados por Laya")
    p_mem.set_defaults(func=cmd_memory)

    # Command KB Inspector
    p_fixes = subparsers.add_parser("fixes", help="Inspeccionar soluciones y fallos aprendidos en command_kb.db")
    p_fixes.add_argument("--limit", type=int, default=25, help="Máximo de soluciones a mostrar")
    p_fixes.add_argument("--recent", type=int, default=0, help="Mostrar las últimas N ejecuciones registradas")
    p_fixes.add_argument("--delete", dest="delete_id", type=int, default=None, help="Eliminar una solución por ID")
    p_fixes.set_defaults(func=cmd_fixes)

    # Telemetry Inspector
    p_stats = subparsers.add_parser("stats", help="Ver métricas de tokens/latencia o exportar CSV para reporte")
    p_stats.add_argument("--user", default=None, help="Filtrar por usuario Linux")
    p_stats.add_argument("--limit", type=int, default=15, help="Últimos N turnos a mostrar")
    p_stats.add_argument("--csv", default=None, help="Ruta de salida para exportar telemetría a CSV")
    p_stats.set_defaults(func=cmd_stats)

    # Systemctl wrappers
    p_status = subparsers.add_parser("status", help="Ver estado del servicio systemd")
    p_status.set_defaults(func=cmd_status)

    p_logs = subparsers.add_parser("logs", help="Ver logs en tiempo real")
    p_logs.set_defaults(func=cmd_logs)

    p_restart = subparsers.add_parser("restart", help="Reiniciar el servicio")
    p_restart.set_defaults(func=cmd_restart)

    p_update = subparsers.add_parser("update", help="Actualizar código desde git y reiniciar")
    p_update.set_defaults(func=cmd_update)

    # Serve
    p_serve = subparsers.add_parser("serve", help="Ejecutar servidor FastAPI")
    p_serve.add_argument("--config", help="Ruta al archivo de configuración toml", default=None)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
