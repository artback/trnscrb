"""CLI entry point.

trnscrb install   — smart dependency checker / installer
trnscrb start     — launch the menu bar app
trnscrb server    — start MCP server (OpenCode calls this)
trnscrb list      — list saved transcripts
trnscrb show <id> — print a transcript
trnscrb enrich <id> — run LLM enrichment pass on a transcript
trnscrb watch     — headless auto-record watcher
trnscrb devices   — list audio input devices
trnscrb models    — model catalog: what trnscrb downloads, its state, and the
                    pick for this machine
trnscrb dictation — speak a short note: to the clipboard (message) or as a
                    brain-dump note, optionally drafted by an LLM afterwards
"""

import importlib.util
import json
import re
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import click

import trnscrb
from trnscrb.log import get_logger

_log = get_logger("trnscrb.cli")

# Path to OpenCode's config file (the mcp section trnscrb manages lives here)
_OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"
_DEFAULT_PARAKEET_MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v3"


# ── CLI group ─────────────────────────────────────────────────────────────────


def _ensure_tool_path() -> None:
    """Make Homebrew/local tool dirs visible on PATH.

    launchd and LaunchServices launches get a bare PATH (/usr/bin:/bin:…), but
    external tools live in the Homebrew prefixes: ffmpeg (audio decoding for
    Parakeet/Qwen3) and the claude CLI (note integration). Appended, not
    prepended, so user-configured paths keep priority.
    """
    import os

    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for extra in ("/opt/homebrew/bin", "/usr/local/bin"):
        if extra not in parts and Path(extra).is_dir():
            parts.append(extra)
    os.environ["PATH"] = os.pathsep.join(parts)


@click.group()
@click.version_option(version=trnscrb.__version__, prog_name="trnscrb")
def cli():
    """Trnscrb — lightweight offline meeting transcription for OpenCode.

    ``trnscrb --version`` prints the version of the install the binary
    resolves to — the rollout self-check (trnscrb/rollout.py) compares it
    against the running app's version to decide whether to restart.
    """
    _ensure_tool_path()


# ── install ───────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--force", is_flag=True, help="Re-install packages even if already present.")
def install(force: bool):
    """Smart installer — checks each dependency and skips what's already installed."""
    click.echo()
    click.echo(click.style("Trnscrb Setup", bold=True))
    click.echo("=" * 42)

    # ── 1. Python version ────────────────────────────────────────────────────
    py_ok = sys.version_info >= (3, 11)
    _row("Python 3.11+", py_ok, sys.version.split()[0])
    if not py_ok:
        click.echo(click.style("  Python 3.11+ is required. Install from python.org.", fg="red"))
        sys.exit(1)
    click.echo()

    # ── 2. Python packages ───────────────────────────────────────────────────
    click.echo("  Python packages:")
    packages = {
        "rumps": "rumps>=0.4.0",
        "sounddevice": "sounddevice>=0.4.6",
        "parakeet_mlx": "parakeet-mlx>=0.5.1",
        "mlx_qwen3_asr": "mlx-qwen3-asr>=0.3.5",
        "faster_whisper": "faster-whisper>=1.0.0",
        "pyannote.audio": "pyannote.audio>=3.1",
        "sentence_transformers": "sentence-transformers>=3.0",
        # mcp 2.0 introduced the MCPServer API the server is built on; 1.x
        # satisfies ">=1.0.0" but crashes trnscrb.server at import time.
        "mcp": "mcp>=2.0.0",
        "anthropic": "anthropic>=0.25",
        "openai": "openai>=2.24.0",
        "scipy": "scipy>=1.11",
        "numpy": "numpy>=1.24",
        "ScreenCaptureKit": "pyobjc-framework-ScreenCaptureKit>=10.3",
        "CoreMedia": "pyobjc-framework-CoreMedia>=10.3",
        "Quartz": "pyobjc-framework-Quartz>=10.3",
        "libdispatch": "pyobjc-framework-libdispatch>=10.3",
    }
    to_install = []
    for import_name, pkg_spec in packages.items():
        installed = _pkg_installed(import_name) and not force
        _row(f"  {pkg_spec.split('>=')[0]}", installed, "  ", indent=4)
        if not installed:
            to_install.append(pkg_spec)

    if to_install:
        click.echo()
        if click.confirm(f"  Install {len(to_install)} missing package(s)?", default=True):
            _run([sys.executable, "-m", "pip", "install", "--quiet", *to_install])
    click.echo()

    # ── 3. Audio setup ───────────────────────────────────────────────────────
    sa_ok, sa_source = _system_audio_ready()
    _row(
        "System audio capture",
        sa_ok,
        "captures other participants' audio (ScreenCaptureKit)"
        + ("" if sa_source == "app" else " — checked from this terminal"),
    )
    if not sa_ok:
        from trnscrb.sck_helper import helper_path
        from trnscrb.system_audio import SystemAudioCapture

        if not SystemAudioCapture.is_supported():
            click.echo("  Requires macOS 13+ — recording will use the microphone only.")
        elif helper_path() is None:
            click.echo("  The bundled capture helper is missing, so only the microphone can")
            click.echo("  be recorded. It is built by `trnscrb install` and needs Swift")
            click.echo("  (xcode-select --install), then re-run this command.")
        elif sa_source == "terminal":
            click.echo("  The app isn't running, so only this terminal's permission could be")
            click.echo("  checked. Grant 'Trnscrb' under System Settings → Privacy & Security →")
            click.echo("  Screen & System Audio Recording, then start the app and re-run.")
        else:
            click.echo("  Grant 'Trnscrb' under System Settings → Privacy & Security →")
            click.echo("  Screen & System Audio Recording, then restart the app")
            click.echo("  (launchctl kickstart -k gui/$UID/io.trnscrb.app).")
            click.echo("  Until then, recording uses the microphone only.")
    click.echo()

    # ── 3½. ffmpeg — audio decoding for Parakeet/Qwen3 ───────────────────────
    import shutil as _sh_ffmpeg

    ffmpeg_ok = bool(_sh_ffmpeg.which("ffmpeg"))
    _row("ffmpeg", ffmpeg_ok, "audio decoding for transcription")
    if not ffmpeg_ok:
        click.echo("  Install it with: brew install ffmpeg")
    click.echo()

    # ── 4. Transcription model ───────────────────────────────────────────────
    from trnscrb.settings import load as load_settings
    from trnscrb.settings import save as save_settings

    settings = load_settings()
    # Whether any branch below saved new settings. Every assignment sits in a
    # conditional, so a fully configured machine (re-run of install, e.g.
    # after an upgrade) skips them all and must start from False.
    changed = False
    backend = _normalize_backend(settings.get("transcription_backend"))
    if backend == "whisper":
        model_size = str(settings.get("model_size") or "small")
        model_ok = _whisper_model_cached(model_size)
        _row(f"Whisper '{model_size}' model", model_ok)
        if not model_ok and click.confirm("  Download now? (~500 MB)", default=True):
            try:
                from faster_whisper import WhisperModel  # noqa: PLC0415

                WhisperModel(model_size, device="cpu")
                click.echo(click.style("  Model ready.", fg="green"))
            except Exception as e:
                click.echo(click.style(f"  Download failed: {e}", fg="yellow"))
    else:
        model_id = str(settings.get("parakeet_model_id") or _DEFAULT_PARAKEET_MODEL_ID)
        model_ok = _parakeet_model_cached(model_id)
        _row("Parakeet model", model_ok)
        if not model_ok and click.confirm("  Download now?", default=True):
            try:
                from parakeet_mlx import from_pretrained  # noqa: PLC0415

                from_pretrained(model_id)
                click.echo(click.style("  Model ready.", fg="green"))
            except Exception as e:
                click.echo(click.style(f"  Download failed: {e}", fg="yellow"))
    click.echo()

    # ── 4½. Model recommendation ────────────────────────────────────────────
    # Surface the catalog's pick for this machine where the models are first
    # needed, so a constrained machine sees why it should not run the default.
    from trnscrb import catalog

    facts = catalog.machine_facts()
    rec = catalog.recommend(facts)
    hw = "Apple Silicon" if facts["apple_silicon"] else "Intel"
    size = f" (size {rec['model_size']})" if rec.get("model_size") else ""
    click.echo(f"  Recommended for this machine ({hw}, {facts['ram_gb']:.0f} GB):")
    click.echo(f"  {rec['backend']}{size} — {rec['model']}: {rec['reason']}")
    click.echo("  `trnscrb models` lists the full catalog and download state")
    click.echo()

    # ── 5. Speaker diarization (optional) ────────────────────────────────────
    hf_ok = bool(_get_hf_token())
    _row("Speaker labels", hf_ok, "optional — requires free HuggingFace token")
    if not hf_ok:
        click.echo("  Get a token at https://hf.co/settings/tokens")
        click.echo("  Accept terms at https://hf.co/pyannote/speaker-diarization-community-1")
        token = click.prompt(
            "  Paste token (or Enter to skip)",
            default="",
            show_default=False,
        )
        if token.strip():
            _save_hf_token(token.strip())
            click.echo(click.style("  Token saved.", fg="green"))
    click.echo()

    # ── 6. Permissions ───────────────────────────────────────────────────────
    click.echo("  Permissions (macOS will prompt if needed):")
    _request_mic_permission()
    _request_calendar_permission()
    click.echo()

    # ── 7. Notes directory ───────────────────────────────────────────────────
    from trnscrb.storage import ensure_notes_dir

    folder = ensure_notes_dir()
    click.echo(f"  Transcripts saved to: {folder}")
    click.echo()

    # ── 8. Optional integrations ─────────────────────────────────────────────
    # OpenCode MCP — only offer if OpenCode is installed
    import shutil

    if shutil.which("opencode") or _OPENCODE_CONFIG.exists():
        mcp_ok = _mcp_configured()
        healthy = mcp_ok and _mcp_config_healthy()
        _row("OpenCode integration", healthy)
        if mcp_ok and not healthy:
            # Configured, but the command path is dead (typically a stale
            # ~/.local/bin path after moving to Homebrew) — repair silently.
            _write_mcp_config()
            click.echo("  Fixed a stale command path. Restart OpenCode to apply.")
        elif not mcp_ok:
            if click.confirm("  Register trnscrb with OpenCode?", default=True):
                _write_mcp_config()
                click.echo(click.style("  Done. Restart OpenCode to apply.", fg="green"))
        click.echo()

    # App bundle wrapper — makes macOS permission prompts say "Trnscrb"
    # instead of the terminal (or a bare python binary under launchd).
    import shutil as _shutil

    from trnscrb.app_bundle import bundle_path, ensure_bundle, is_installed

    _binary = _shutil.which("trnscrb") or sys.executable
    bundle_ok = is_installed(_binary)
    _row("Trnscrb.app wrapper", bundle_ok, "permission prompts show 'Trnscrb'")
    if not bundle_ok:
        if ensure_bundle(_binary):
            click.echo(f"  Created {bundle_path()}")
        else:
            click.echo(click.style("  Could not build app bundle (see logs).", fg="yellow"))
    click.echo()

    # Launch at login
    login_ok = _login_item_exists()
    _row("Launch at login", login_ok)
    if login_ok and _login_item_needs_update():
        import shutil

        binary = shutil.which("trnscrb") or sys.executable
        if _setup_login_item(binary):
            click.echo("  Launch agent refreshed (app bundle + restart policy).")
    if not login_ok:
        if click.confirm("  Start trnscrb automatically on login?", default=False):
            import shutil

            binary = shutil.which("trnscrb") or sys.executable
            if _setup_login_item(binary):
                click.echo(click.style("  Enabled.", fg="green"))
            else:
                click.echo(click.style("  Could not set up login item.", fg="yellow"))

    # ── Push-to-talk ─────────────────────────────────────────────────────────
    # Offer to configure the PTT key during install. The default is
    # "ctrl+alt+f8", so only ask if the stored settings file has no PTT
    # key yet — which is true on a fresh install.
    from trnscrb.settings import _SETTINGS_FILE

    try:
        stored = (
            json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
            if _SETTINGS_FILE.exists()
            else {}
        )
        ptt_has_it = (
            "dictation_ptt_key" in stored and str(stored["dictation_ptt_key"]).strip() != ""
        )
    except Exception:
        ptt_has_it = True
    if not ptt_has_it:
        if click.confirm(
            "  Push-to-talk: hold a key to dictate, release to stop and paste "
            "into the focused field? (ctrl+alt+F8)",
            default=True,
        ):
            from trnscrb import hotkey

            ptt_key, valid = "", False
            for _attempt in range(3):
                ptt_key = click.prompt(
                    "  Key combo (e.g. ctrl+alt+f8, cmd+shift+d, caps+t, empty to disable)",
                    default="ctrl+alt+f8",
                    show_default=False,
                ).strip()
                # A non-empty combo must parse: an unparseable spec would be
                # stored fine, then the menu bar would quietly show
                # "PTT: off" with no trace of why.
                valid = not ptt_key or hotkey.parse(ptt_key) is not None
                if valid:
                    break
                click.echo(
                    click.style(
                        f"  '{ptt_key}' is not a valid combo — type it as in "
                        "the examples, or leave it empty to disable.",
                        fg="yellow",
                    )
                )
            if valid and ptt_key:
                settings["dictation_ptt_key"] = ptt_key
                changed = True
                click.echo(click.style("  PTT key set.", fg="green"))
            else:
                settings["dictation_ptt_key"] = ""
                changed = True
                click.echo(click.style("  PTT disabled.", fg="yellow"))
        click.echo()

    if settings.get("auto_record") is not True:
        settings["auto_record"] = True
        changed = True
    configured_backend = str(settings.get("meeting_backend") or "").strip().lower()
    if configured_backend not in {"parakeet", "whisper"}:
        settings["meeting_backend"] = "parakeet"
        changed = True
    if not settings.get("parakeet_model_id"):
        settings["parakeet_model_id"] = _DEFAULT_PARAKEET_MODEL_ID
        changed = True
    if changed:
        save_settings(settings)

    click.echo()
    click.echo("=" * 42)
    click.echo(click.style("Setup complete!", fg="green", bold=True))
    click.echo()
    click.echo("  trnscrb start    launch menu bar app")
    click.echo("  trnscrb watch    headless auto-record")
    click.echo("  trnscrb list     list saved transcripts")
    click.echo()


# ── start ──────────────────────────────────────────────────────────────────────


@cli.command()
def start():
    """Launch the menu bar app."""
    import os

    from trnscrb.app_bundle import bundle_path

    # Relaunch through the app bundle when available: macOS then attributes
    # permission prompts (Screen Recording, mic, Automation) to "Trnscrb"
    # instead of the invoking terminal. TRNSCRB_IN_BUNDLE is set by the
    # bundle's launcher; TRNSCRB_NO_BUNDLE=1 forces a direct launch.
    if (
        not os.environ.get("TRNSCRB_IN_BUNDLE")
        and not os.environ.get("TRNSCRB_NO_BUNDLE")
        and bundle_path().exists()
    ):
        subprocess.run(["open", "-g", str(bundle_path())], check=False)
        click.echo(f"Launched via {bundle_path()}")
        return

    from trnscrb.menu_bar import main

    main()


# ── server ────────────────────────────────────────────────────────────────────


@cli.command()
def server():
    """Start the MCP server (used internally by OpenCode)."""
    from trnscrb.mcp_server import main

    main()


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
@click.option("--port", default=8765, type=int, help="Bind port (default 8765).")
@click.option("--token", default=None, help="Bearer token for auth. Auto-generates if unset.")
@click.option("--insecure", is_flag=True, help="Allow binding to non-loopback without a token.")
def serve(host, port, token, insecure):
    """Start the network server — transcripts + MCP over Streamable HTTP."""
    from trnscrb import settings
    from trnscrb.server_http import (
        BindPolicyError,
        check_bind_policy,
        client_setup_snippet,
        generate_token,
        resolve_token,
        start,
    )

    # Resolve token: flag > env > settings.
    resolved = resolve_token(token)
    if not resolved:
        resolved = generate_token()
        settings.put("server_token", resolved)
        click.echo(f"Generated and saved a new token: {resolved}")

    try:
        check_bind_policy(host, resolved, insecure=insecure)
    except BindPolicyError as e:
        raise click.ClickException(str(e))

    url = f"http://{host}:{port}"
    snippet = client_setup_snippet(url, resolved)
    click.echo(snippet)
    click.echo()

    start(host=host, port=port, token=resolved, insecure=insecure)


@cli.command()
@click.option("--status", is_flag=True, help="Show remote status instead of pushing.")
@click.option("--all", "all_files", is_flag=True, help="Push every transcript, not just pending.")
def sync(status, all_files):
    """Push local transcripts to the configured remote server.

    By default only the pending transcripts — never successfully pushed, or
    changed since — are sent.  Use --all to force a full re-push of
    everything (the behaviour of older versions).
    """
    from trnscrb import push

    if status:
        _print_remote_status()
        return

    if not push.is_configured():
        raise click.ClickException(
            "remote_url is not set — configure it with `trnscrb config set remote_url …`"
        )

    if all_files:
        ok, failed = push.sync_all(
            progress=lambda name, ok: click.echo(
                f"  {'✓' if ok else '✗'} {name}" + ("" if ok else " (unreachable)")
            )
        )
    else:
        pending = push.pending_count()
        if pending == 0:
            click.echo("Nothing pending — every local transcript has been pushed.")
            return
        ok, failed = push.resync(
            progress=lambda name, ok: click.echo(
                f"  {'✓' if ok else '✗'} {name}" + ("" if ok else " (unreachable)")
            )
        )
    click.echo(f"\nPushed {ok} transcript(s), {failed} failed.")


# ── remote ────────────────────────────────────────────────────────────────────


def _print_remote_status() -> None:
    """Reachability, server-side count, and how much is still pending locally.

    Shared by `trnscrb remote status` and `trnscrb sync --status`.  The
    pending count and last-push line come from the local ledger, so they are
    correct even when the server is down — the network call is only there to
    say whether the server itself is.
    """
    from trnscrb import push

    if not push.is_configured():
        click.echo(click.style("  ✗ Remote: not configured", fg="yellow"))
        click.echo(
            "    set `trnscrb config set remote_url …` and "
            "`trnscrb config set remote_token …` (printed by `trnscrb serve`)"
        )
        return

    health = push.status()
    pending = push.pending_count()
    last = push.last_push()
    if health is None:
        click.echo(
            click.style("  ✗ Remote: unreachable", fg="red") + f"  ({push.configured_url()})"
        )
    else:
        click.echo(
            click.style("  ✓ Remote: reachable", fg="green")
            + f"  — {health.get('transcript_count', '?')} transcript(s) on server "
            f"(v{health.get('version', '?')})"
        )
    if pending:
        click.echo(f"    {pending} transcript(s) pending locally — pushed on next resync")
    else:
        click.echo("    nothing pending — every local transcript has been pushed")
    if last:
        click.echo(f"    last push: {last[0]} at {last[1]}")


@cli.group()
def remote():
    """Inspect and work with the configured remote transcript server."""


@remote.command(name="status")
def remote_status():
    """Reachability, server transcript count, and how much is pending locally."""
    _print_remote_status()


@remote.command(name="list")
@click.option("--limit", default=30, show_default=True, help="Max entries to show (newest first).")
def remote_list(limit):
    """List transcripts on the remote server (✓ = also exists locally)."""
    from trnscrb import push, storage

    if not push.is_configured():
        raise click.ClickException("remote_url is not set — see `trnscrb remote status`.")
    entries = push.remote_transcripts()
    if entries is None:
        raise click.ClickException(
            f"Remote at {push.configured_url()} is unreachable (or rejected the token)."
        )
    local_names = {e["name"] for e in storage.list_transcripts()}
    entries = sorted(entries, key=lambda e: str(e.get("modified") or ""), reverse=True)
    for e in entries[:limit]:
        mark = click.style("✓", fg="green") if e.get("name") in local_names else "−"
        click.echo(f"  {mark} {e.get('id', e.get('name'))}  ({str(e.get('modified'))[:16]})")
    if len(entries) > limit:
        click.echo(
            click.style(f"  … {len(entries) - limit} more — use --limit {len(entries)}", dim=True)
        )
    click.echo(f"\n{len(entries)} transcript(s) on the remote server.")


@remote.command(name="pull")
@click.argument("transcript_id")
@click.option("--show", is_flag=True, help="Print the transcript instead of saving it.")
@click.option("--force", is_flag=True, help="Overwrite a local file of the same name that differs.")
def remote_pull(transcript_id, show, force):
    """Fetch a transcript from the remote server (dictated on another machine?).

    By default saves it into the local notes directory as <id>.txt.  A local
    file of the same name is left alone unless --force is given.
    """
    from trnscrb import push, storage

    if not push.is_configured():
        raise click.ClickException("remote_url is not set — see `trnscrb remote status`.")
    text = push.fetch_transcript(transcript_id)
    if text is None:
        raise click.ClickException(
            f"Transcript '{transcript_id}' not found on {push.configured_url()} (or unreachable)."
        )

    if show:
        click.echo(text)
        return

    storage.ensure_notes_dir()
    name = transcript_id[:-4] if transcript_id.endswith(".txt") else transcript_id
    path = storage.NOTES_DIR / f"{name}.txt"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        if not force:
            raise click.ClickException(
                f"{path.name} already exists locally with different content — "
                "use --force to overwrite it."
            )
        _log.warning("pull: overwriting local %s", path.name)
    path.write_text(text, encoding="utf-8")
    click.echo(f"Saved: {path}")


# ── watch ─────────────────────────────────────────────────────────────────────


@cli.command()
def watch():
    """Watch for mic activity and auto-record meetings (headless, no menu bar)."""
    import signal

    from trnscrb import diarizer, storage, transcriber
    from trnscrb import recorder as rec_module
    from trnscrb.recorder import cleanup_stale_temp_files
    from trnscrb.process_reaper import reap_stale
    from trnscrb.single_instance import SingleInstance
    from trnscrb.watcher import GRACE_SECS, WARMUP_SECS, MicWatcher

    # Shares the menu bar app's lock — running both would double-record.
    # Clean up stale trnscrb processes first: a stale holder would wedge the
    # lock and make this startup refuse forever.
    try:
        reap_stale()
    except Exception:
        _log.warning("Stale process cleanup failed — continuing")
    _instance_lock = SingleInstance()
    if not _instance_lock.acquire():
        pid = _instance_lock.holder_pid()
        suffix = f" (pid {pid})" if pid else ""
        raise click.ClickException(
            f"trnscrb is already running{suffix} — quit it first (menu bar → Quit)."
        )

    cleanup_stale_temp_files()
    from trnscrb.calendar_integration import get_current_or_upcoming_event

    _recorder_ref: list = [None]
    _started_ref: list = [None]

    def on_start(meeting_name: str):
        _log.info("watch: recording started, meeting=%s", meeting_name)
        click.echo(f"  🔴 Meeting detected: {meeting_name} — recording started")
        r = rec_module.Recorder()
        r.start()
        _recorder_ref[0] = r
        _started_ref[0] = datetime.now()

    def on_stop():
        r = _recorder_ref[0]
        started_at = _started_ref[0] or datetime.now()
        _recorder_ref[0] = None
        if not r:
            return
        _log.info("watch: recording stopped, transcribing")
        click.echo("  ⏹  Meeting ended — transcribing…")
        audio_path = r.stop()
        if not audio_path:
            click.echo("  ⚠️  No audio captured.")
            return

        evt = get_current_or_upcoming_event()
        meeting_name = evt["title"] if evt else f"meeting-{started_at.strftime('%H%M')}"

        from trnscrb.settings import load as _load_settings

        _backend = _normalize_backend(_load_settings().get("transcription_backend"))
        try:
            segments = transcriber.transcribe(audio_path)
        except Exception as e:
            _log.error(
                "Transcription failed: backend=%s file=%s err=%s",
                _backend,
                audio_path.name,
                e,
            )
            click.echo(f"  ✗ Transcription failed ({_backend}, {audio_path.name}): {e}")
            saved = storage.preserve_audio(audio_path, meeting_name, started_at)
            if saved:
                click.echo(f"  ⚠  Audio preserved for retry: {saved}")
            return

        from trnscrb import health as _health
        from trnscrb.settings import read_hf_token

        hf_token = read_hf_token()
        if hf_token and segments:
            try:
                diar = diarizer.diarize(audio_path, hf_token)
                segments = diarizer.merge(segments, diar)
                _health.record_ok(
                    _health.DIARIZATION,
                    f"{len({t['speaker'] for t in diar})} speaker(s)",
                    meeting_name,
                )
            except Exception as e:
                _health.record_failure(_health.DIARIZATION, e, meeting_name)
                click.echo(f"  ⚠  Speaker diarization skipped: {e}")

        if segments:
            from trnscrb import attribution

            attribution.label_segments(segments, r.attribution_timeline())

        audio_path.unlink(missing_ok=True)
        text = storage.format_transcript(segments, started_at, meeting_name)
        path = storage.get_transcript_path(meeting_name, started_at)
        storage.save_transcript(path, text)
        click.echo(f"  ✓ Saved: {path.name}")

        from trnscrb.settings import get as _get_setting

        if _get_setting("auto_enrich"):
            click.echo("  🔄 Enriching transcript…")
            try:
                from trnscrb.enricher import enrich_transcript

                result = enrich_transcript(text, calendar_event=evt)
                enriched = result["enriched_transcript"]
                updated = enriched + "\n\n" + "=" * 60 + "\n\n" + result["enrichment"]
                storage.save_transcript(path, updated)
                click.echo(f"  ✓ Enriched: summary + action items added ({result['provider']})")
            except Exception as e:
                _log.warning("Auto-enrich failed: %s", e)
                click.echo(f"  ⚠  Enrichment skipped: {e}")

    from trnscrb import attribution as _attribution

    watcher = MicWatcher(
        on_start=on_start,
        on_stop=on_stop,
        speech_ratio=lambda secs: _attribution.live_speech_ratio(_recorder_ref[0], secs),
    )
    watcher.start()

    # Missed pushes (remote down at save time) get retried on a timer — the
    # same loop the menu-bar app runs; this process holds the same lock, so
    # at most one resync loop exists.
    from trnscrb import push as _push

    _push.start_resync_loop()

    click.echo(f"Watching for mic activity (warmup={WARMUP_SECS}s, grace={GRACE_SECS}s).")
    click.echo("Press Ctrl-C to stop.\n")

    def _shutdown(sig, frame):
        click.echo("\nStopping watcher…")
        watcher.stop()
        if _recorder_ref[0]:
            on_stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    import time

    while watcher.is_watching:
        time.sleep(1)


# ── list ──────────────────────────────────────────────────────────────────────


@cli.command(name="list")
def list_cmd():
    """List all saved meeting transcripts."""
    from trnscrb import storage

    transcripts = storage.list_transcripts()
    if not transcripts:
        click.echo("No transcripts found in ~/meeting-notes/")
        return
    for t in transcripts:
        size_kb = t["size"] // 1024 or 1
        click.echo(f"  {t['id']}  ({t['modified'][:16]})  {size_kb} KB")


# ── search ────────────────────────────────────────────────────────────────────


@cli.command()
@click.argument("query")
@click.option("-n", "--context", default=1, help="Number of context lines around each match.")
@click.option(
    "-s",
    "--semantic",
    is_flag=True,
    help="Search by meaning (on-device embeddings) instead of exact keywords.",
)
def search(query: str, context: int, semantic: bool):
    """Search across all transcripts for a keyword or phrase (or by meaning)."""
    import re

    from trnscrb import storage

    if semantic:
        _semantic_search(query)
        return

    files = sorted(storage.NOTES_DIR.glob("*.txt"), reverse=True)
    if not files:
        click.echo("No transcripts found in ~/meeting-notes/")
        return

    pattern = re.compile(re.escape(query), re.IGNORECASE)
    total_matches = 0

    for f in files:
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue

        hits = [i for i, line in enumerate(lines) if pattern.search(line)]
        if not hits:
            continue

        total_matches += len(hits)
        click.echo(click.style(f"\n{f.name}", fg="cyan", bold=True))

        shown = set()
        for hit in hits:
            start = max(0, hit - context)
            end = min(len(lines), hit + context + 1)
            for i in range(start, end):
                if i in shown:
                    continue
                shown.add(i)
                line = lines[i]
                if i == hit:
                    # Highlight matches
                    highlighted = pattern.sub(
                        lambda m: click.style(m.group(), fg="yellow", bold=True),
                        line,
                    )
                    click.echo(f"  {i + 1:4d}  {highlighted}")
                else:
                    click.echo(click.style(f"  {i + 1:4d}  {line}", dim=True))

    if total_matches:
        click.echo(f"\n{total_matches} match(es) across {len(files)} transcript(s).")
    else:
        click.echo(f"No matches for '{query}'.")


def _semantic_search(query: str) -> None:
    from trnscrb import semantic_search as sem

    if not sem.available():
        raise click.ClickException(
            "Semantic search needs `sentence-transformers`. Reinstall/upgrade trnscrb, "
            "or use plain keyword search (drop --semantic)."
        )
    click.echo("  Indexing (first run downloads a ~90 MB model)…")
    hits = sem.search(query, k=8)
    if not hits:
        click.echo(f"No relevant passages for '{query}'.")
        return
    for h in hits:
        loc = (
            f"{h['transcript_id']} @ {h['timestamp']}" if h.get("timestamp") else h["transcript_id"]
        )
        click.echo(click.style(f"\n[{h['score']:.2f}]  {loc}", fg="cyan", bold=True))
        click.echo(f"  {h['text']}")


# ── warm-search ───────────────────────────────────────────────────────────────


@cli.command()
def warm_search():
    """Warm the on-device embedding model so search is fast.

    Downloads and loads the ~90 MB model (~30 s cold start). Subsequent
    search queries use the cached model (~8 s warm path). The model is
    auto-warmed at dashboard start, but this command is useful for CLI
    sessions or when you want to verify the model is available.
    """
    from trnscrb import semantic_search as sem

    if not sem.available():
        raise click.ClickException(
            "Semantic search needs `sentence-transformers`. Reinstall/upgrade trnscrb."
        )
    click.echo("Warming semantic search model (first run downloads ~90 MB)…")
    if sem.preload():
        click.echo(click.style("  Model warmed — search is fast now.", fg="green"))
    else:
        click.echo(
            click.style(
                "  Model failed to load; search will fall back to keyword mode.",
                fg="yellow",
            )
        )


# ── show ──────────────────────────────────────────────────────────────────────


@cli.command()
@click.argument("transcript_id")
def show(transcript_id: str):
    """Print a transcript to stdout."""
    from trnscrb import storage

    text = storage.read_transcript(transcript_id)
    if text is None:
        click.echo(f"Transcript '{transcript_id}' not found.", err=True)
        sys.exit(1)
    click.echo(text)


# ── live ──────────────────────────────────────────────────────────────────────


_LIVE_FRESHNESS_SECS = 15 * 60


def _is_live_file(path: Path) -> bool:
    """Return True if the file contains a live-recording marker."""
    from trnscrb.storage import LIVE_MARKERS

    try:
        text = path.read_text(encoding="utf-8")
        return any(marker in text for marker in LIVE_MARKERS)
    except Exception:
        return False


def _find_live_file(notes_dir: Path) -> Path | None:
    """Return the active live-recording file, or None."""
    import time

    from trnscrb import storage

    # Authoritative: the recorder registers its live file and is checked to
    # still be alive — covers battery mode, where the file itself goes stale.
    session = storage.get_live_session()
    if session is not None:
        return session

    # Fallback heuristic: newest marker file, but only if recently touched.
    # Orphans from crashed sessions keep their markers forever and must not
    # resurface as "live" months later.
    now = time.time()
    for f in sorted(notes_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
        if now - f.stat().st_mtime > _LIVE_FRESHNESS_SECS:
            break  # sorted newest-first — everything after is older
        if _is_live_file(f):
            return f
    return None


@cli.command()
def live():
    """Tail the live transcript of the current recording."""
    import time

    from trnscrb import storage

    click.echo("Watching for live transcript in ~/meeting-notes/…")
    click.echo("Press Ctrl-C to stop.\n")

    last_content = ""
    last_file = None
    was_active = False
    printed_idle = False
    try:
        while True:
            active = _find_live_file(storage.NOTES_DIR)

            if active is None:
                if was_active:
                    click.echo(click.style("\nRecording ended.", dim=True))
                    was_active = False
                    printed_idle = False
                    last_file = None
                    last_content = ""
                elif not printed_idle:
                    click.echo(click.style("No active recording.", dim=True))
                    printed_idle = True
                time.sleep(3)
                continue

            printed_idle = False

            was_active = True
            content = active.read_text(encoding="utf-8")

            if active != last_file:
                last_file = active
                last_content = ""
                click.echo(click.style(f"\n── {active.name} ──", fg="cyan", bold=True))

            if content != last_content:
                new_part = content[len(last_content) :]
                if new_part.strip():
                    click.echo(new_part, nl=False)
                last_content = content

            time.sleep(3)
    except KeyboardInterrupt:
        click.echo("\n")


# ── enrich ────────────────────────────────────────────────────────────────────


@cli.command()
@click.argument("transcript_id")
def enrich(transcript_id: str):
    """Run an LLM pass on a transcript: summary, action items, speaker names."""
    from trnscrb import storage
    from trnscrb.calendar_integration import get_current_or_upcoming_event
    from trnscrb.enricher import (
        enrich_transcript,
        get_active_provider_config,
        provider_label,
    )

    text = storage.read_transcript(transcript_id)
    if text is None:
        click.echo(f"Transcript '{transcript_id}' not found.", err=True)
        sys.exit(1)

    provider, config = get_active_provider_config()
    model_name = str(config.get("model") or "<not selected>")
    click.echo(f"Running enrichment with {provider_label(provider)} ({model_name})…")
    evt = get_current_or_upcoming_event()
    try:
        result = enrich_transcript(text, calendar_event=evt)
    except Exception as e:
        click.echo(f"Enrichment failed: {e}", err=True)
        sys.exit(1)

    # Overwrite file with resolved speaker names + enrichment appended
    path = storage.NOTES_DIR / f"{transcript_id}.txt"
    updated = result["enriched_transcript"] + "\n\n" + "=" * 60 + "\n\n" + result["enrichment"]
    storage.save_transcript(path, updated)

    click.echo(result["enrichment"])
    click.echo(f"\nTranscript updated at {path}")


# ── weekly / annual ──────────────────────────────────────────────────────────


@cli.command()
@click.option("--week", default=None, help="ISO week (e.g. 2026-W13). Defaults to last week.")
@click.option(
    "--prompt",
    "prompt_file",
    default=None,
    type=click.Path(exists=True),
    help="Custom prompt template file. Use {week_start}, {week_end}, {transcripts}.",
)
@click.option("--save/--no-save", default=True, help="Save summary to ~/meeting-notes/")
def weekly(week: str | None, prompt_file: str | None, save: bool):
    """Generate a weekly summary from all transcripts in a given week.

    Prompt templates are loaded from (in order):
      1. --prompt flag (explicit file)
      2. ~/.config/trnscrb/prompts/weekly.md (custom default)
      3. Built-in default
    """
    from datetime import date, timedelta

    from trnscrb import storage
    from trnscrb.enricher import (
        generate_weekly_summary,
        get_active_provider_config,
        provider_label,
    )

    if week:
        try:
            year, w = week.split("-W")
            monday = date.fromisocalendar(int(year), int(w), 1)
        except (ValueError, TypeError):  # fmt: skip
            click.echo(
                f"Invalid week format: '{week}'. Use YYYY-WNN (e.g. 2026-W13).",
                err=True,
            )
            sys.exit(1)
    else:
        today = date.today()
        monday = today - timedelta(days=today.weekday() + 7)  # last Monday

    friday = monday + timedelta(days=4)
    week_start = monday.strftime("%Y-%m-%d")
    week_end = friday.strftime("%Y-%m-%d")
    iso_week = monday.strftime("%G-W%V")

    click.echo(f"Collecting transcripts for {iso_week} ({week_start} to {week_end})…")

    files = sorted(storage.NOTES_DIR.glob("*.txt"))
    transcripts = []
    for f in files:
        try:
            file_date = date.fromisoformat(f.name[:10])
        except ValueError:
            continue
        if monday <= file_date <= friday:
            text = f.read_text(encoding="utf-8")
            if text.strip():
                transcripts.append({"name": f.name, "text": text})

    if not transcripts:
        click.echo(f"No transcripts found for {iso_week}.")
        return

    # Load custom prompt if provided via --prompt flag
    prompt_override = None
    if prompt_file:
        prompt_override = Path(prompt_file).read_text(encoding="utf-8")
        click.echo(f"Using prompt template: {prompt_file}")

    provider, profile = get_active_provider_config()
    model_name = str(profile.get("model") or "default")
    prov = provider_label(provider)
    click.echo(f"Found {len(transcripts)} transcript(s). Summarizing with {prov} ({model_name})…")

    try:
        summary = generate_weekly_summary(
            transcripts,
            week_start,
            week_end,
            prompt_override=prompt_override,
        )
    except Exception as e:
        click.echo(f"Summary generation failed: {e}", err=True)
        sys.exit(1)

    click.echo()
    click.echo(summary)

    if save:
        path = storage.NOTES_DIR / f"weekly-{iso_week}.txt"
        storage.save_transcript(path, summary)
        click.echo(f"\nSaved to {path}")


@cli.command()
@click.option(
    "--year",
    default=None,
    help="Year to summarize (e.g. 2026). Defaults to current year.",
)
@click.option(
    "--prompt",
    "prompt_file",
    default=None,
    type=click.Path(exists=True),
    help="Custom prompt template file. Use {summaries} and {year} as placeholders.",
)
@click.option("--save/--no-save", default=True, help="Save summary to ~/meeting-notes/")
def annual(year: str | None, prompt_file: str | None, save: bool):
    """Generate an annual summary from all weekly summaries.

    Prompt templates are loaded from (in order):
      1. --prompt flag (explicit file)
      2. ~/.config/trnscrb/prompts/annual.md (custom default)
      3. Built-in default
    """
    from datetime import date

    from trnscrb import storage
    from trnscrb.enricher import (
        generate_annual_summary,
        get_active_provider_config,
        provider_label,
    )

    target_year = year or str(date.today().year)
    click.echo(f"Collecting weekly summaries for {target_year}…")

    files = sorted(storage.NOTES_DIR.glob(f"weekly-{target_year}-W*.txt"))
    if not files:
        click.echo(f"No weekly summaries found for {target_year}. Run `trnscrb weekly` first.")
        return

    combined = ""
    for f in files:
        text = f.read_text(encoding="utf-8")
        combined += f"\n{'=' * 40}\n{f.stem}\n{'=' * 40}\n{text}\n"

    prompt_override = None
    if prompt_file:
        prompt_override = Path(prompt_file).read_text(encoding="utf-8")
        click.echo(f"Using prompt template: {prompt_file}")

    provider, profile = get_active_provider_config()
    model_name = str(profile.get("model") or "default")
    prov = provider_label(provider)
    click.echo(f"Found {len(files)} weekly summary(ies). Summarizing with {prov} ({model_name})…")

    try:
        summary = generate_annual_summary(combined, target_year, prompt_override=prompt_override)
    except Exception as e:
        click.echo(f"Annual summary failed: {e}", err=True)
        sys.exit(1)

    click.echo()
    click.echo(summary)

    if save:
        path = storage.NOTES_DIR / f"annual-{target_year}.txt"
        storage.save_transcript(path, summary)
        click.echo(f"\nSaved to {path}")


# ── devices ───────────────────────────────────────────────────────────────────


@cli.command()
def icons():
    """Generate menu bar icons (mic PNG). Run once after install."""
    from trnscrb.icon import generate_icons_cli

    generate_icons_cli()


@cli.command(name="mic-status")
def mic_status():
    """Check live mic activity and which meeting app is detected."""
    import time

    from trnscrb.watcher import GRACE_SECS, WARMUP_SECS, detect_meeting, is_mic_in_use

    active = is_mic_in_use()
    status = click.style("IN USE 🔴", fg="red") if active else click.style("idle  ⚪", fg="white")
    click.echo(f"\n  Microphone: {status}")

    if active:
        click.echo(f"  Detected app: {detect_meeting()}")
    click.echo(
        f"\n  Watcher thresholds: warmup={WARMUP_SECS}s  grace={GRACE_SECS}s  min_save={30}s"
    )
    click.echo()
    click.echo("  Watching for 10 seconds (press Ctrl-C to stop early)…")
    for i in range(10):
        time.sleep(1)
        active = is_mic_in_use()
        mark = "🔴" if active else "⚪"
        click.echo(f"  {i + 1:2d}s  {mark}", nl=True)
    click.echo()


@cli.command(name="transcribe")
@click.argument("audio_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--name", "meeting_name", default="", help="Meeting name (default: from filename).")
def transcribe_cmd(audio_file: Path, meeting_name: str):
    """Transcribe a WAV file (e.g. audio preserved after a failed transcription)."""
    from trnscrb import backlog

    click.echo(f"Transcribing {audio_file.name} …")
    out, count = backlog.transcribe_file(audio_file, meeting_name)
    click.echo(f"  ✓ {count} segments → {out}")


@cli.command(name="vault-sync")
@click.option("--dry-run", is_flag=True, help="Show what would be written, change nothing.")
@click.option(
    "--all", "include_all", is_flag=True, help="Also mirror transcripts with no note yet."
)
def vault_sync_cmd(dry_run: bool, include_all: bool):
    """Refresh Obsidian notes with the current graph properties.

    Only notes already in the vault are rewritten by default, so this cannot
    quietly add a hundred notes to a personal vault; --all mirrors every
    transcript. Worth re-running after the glossary changes, since topics are
    derived from it.
    """
    from trnscrb import obsidian
    from trnscrb.storage import NOTES_DIR

    directory = obsidian.meetings_dir()
    if obsidian.vault_path() is None or directory is None:
        click.echo("No Obsidian vault found. Set `obsidian_vault` to its path.", err=True)
        sys.exit(1)

    transcripts = sorted(NOTES_DIR.glob("*.txt"))
    if not transcripts:
        click.echo("No transcripts to mirror.")
        return

    click.echo(f"\n  Vault: {directory}\n")
    taken: set[str] = set()
    written = skipped = 0
    for path in transcripts:
        header = _transcript_header(path)
        name = header.get("Meeting") or path.stem
        started = header.get("_started")
        if started is None:
            click.echo(click.style(f"  ?  {path.name} — unreadable date, skipped", fg="yellow"))
            continue

        note = obsidian.note_name(name, started)
        # Two meetings can share a day and a title ("Google Meet"), which would
        # silently overwrite one with the other. The first keeps the plain name
        # so existing action-item backlinks stay valid.
        if note in taken:
            note = f"{note} {started.strftime('%H-%M')}"
        taken.add(note)

        exists = (directory / f"{note}.md").exists()
        if not exists and not include_all:
            skipped += 1
            continue

        text = path.read_text(encoding="utf-8")
        people = obsidian.speakers_in(text)
        topics = obsidian.topics_in(text)
        click.echo(
            f"  {'✓' if exists else '+'}  {note}  "
            f"({len(people)} attendee(s), {len(topics)} topic(s))"
        )
        if not dry_run:
            obsidian.write_note(
                f"{note}.md",
                obsidian.build_note(name, started, text, header.get("Duration", "")),
            )
        written += 1

    click.echo(f"\n  {'Would refresh' if dry_run else 'Refreshed'} {written} note(s).")
    if skipped:
        click.echo(f"  {skipped} transcript(s) have no note yet — add them with --all.")
    click.echo()


def _transcript_header(path: Path) -> dict:
    """Meeting/Date/Duration from a transcript's header block.

    The name is read from the header rather than the filename: the filename
    has had spaces replaced, and mirroring under a different name would
    orphan the note that action items already link to.
    """
    out: dict = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines()[:8]:
            key, sep, value = line.partition(":")
            if sep and key.strip() in ("Meeting", "Date", "Duration"):
                out[key.strip()] = value.strip()
    except OSError:
        return out
    try:
        out["_started"] = datetime.strptime(out.get("Date", ""), "%Y-%m-%d %H:%M")
    except ValueError:
        from trnscrb import storage

        try:
            out["_started"] = storage.meeting_from_filename(path)[1]
        except Exception:
            out["_started"] = None
    return out


@cli.command(name="import-meet")
@click.argument("meet_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--transcript",
    "transcript_id",
    default="",
    help="Transcript to name (default: newest matching).",
)
@click.option("--apply-glossary", is_flag=True, help="Also add the suggested vocabulary terms.")
def import_meet_cmd(meet_file: Path, transcript_id: str, apply_glossary: bool):
    """Name speakers in a transcript from an exported Google Meet transcript.

    Export the Meet doc as plain text (Docs → File → Download → Plain text).
    Names learned here also attach to the stored voiceprints, so they carry
    into meetings Google never transcribed.
    """
    from trnscrb import glossary, meet, storage, voiceprints

    theirs = meet.parse(meet_file)
    if not theirs:
        click.echo("No speaker turns found in that file.", err=True)
        sys.exit(1)

    path = _resolve_transcript(transcript_id, meet_file)
    if path is None:
        click.echo("Could not work out which transcript this belongs to.", err=True)
        click.echo("Pass one explicitly with --transcript <id>.", err=True)
        sys.exit(1)

    text = path.read_text(encoding="utf-8")
    ours = meet.parse_transcript(text)
    mapping = meet.map_speakers(ours, theirs)
    if not mapping:
        click.echo(f"Matched {path.name}, but no speaker could be identified confidently.")
        return

    storage.save_transcript(path, meet.apply_names(text, mapping))
    click.echo(f"\n  {path.name}\n")
    for label, name in sorted(mapping.items()):
        voice_id = _voice_for(label, path.stem)
        named = voiceprints.name_voice(voice_id, name) if voice_id else False
        extra = f"  → also named {voice_id}" if named else ""
        click.echo(f"  {label:<12} → {name}{extra}")

    suggestions = meet.glossary_candidates(ours, theirs)
    if suggestions:
        click.echo("\n  Vocabulary Meet heard differently:")
        for heard, actual in suggestions[:12]:
            click.echo(f"    {heard:<20} → {actual}")
        if apply_glossary:
            glossary.add_terms(
                [{"term": actual, "aliases": [heard]} for heard, actual in suggestions]
            )
            click.echo(f"\n  Added {len(suggestions)} term(s) to the glossary.")
        else:
            click.echo("\n  Re-run with --apply-glossary to add them.")
    click.echo()


_playing: subprocess.Popen | None = None


def _stop_playing() -> None:
    """Silence whatever clip is still playing.

    Two clips at once is not two pieces of information, it is neither — and
    starting one without stopping the last is the easiest way to make a
    single voice sound like two.
    """
    global _playing
    if _playing is None:
        return
    try:
        if _playing.poll() is None:
            _playing.terminate()
            _playing.wait(timeout=2)
    except (OSError, subprocess.SubprocessError):
        pass
    _playing = None


def _play_voice(voice_id: str, wait: bool = True) -> bool:
    """Play a voice's saved clip through the system player.

    ``wait=False`` returns as soon as playback starts, for the case where
    something is about to ask a question about what is playing: identifying a
    voice is a listening task, and holding the prompt back until the clip has
    finished means answering from memory instead of from the sound.
    """
    global _playing
    from trnscrb import voiceprints

    path = voiceprints.sample_path(voice_id)
    if not path.is_file():
        return False
    _stop_playing()
    try:
        if wait:
            subprocess.run(["afplay", str(path)], check=False, timeout=30)
        else:
            _playing = subprocess.Popen(
                ["afplay", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except (OSError, subprocess.SubprocessError):
        click.echo(f"Could not play it; the clip is at {path}", err=True)
    return True


def _label_voices() -> None:
    """Play each unnamed voice and ask who it is."""
    from trnscrb import voiceprints

    # A voice without a clip cannot be told apart by ear, so asking is
    # pointless; it gets a clip the next time it is heard.
    unnamed = [r for r in voiceprints.summary() if not r["name"] and r["clip"]]
    if not unnamed:
        click.echo("Every voice with a clip already has a name.")
        return

    click.echo(f"\n  {len(unnamed)} voice(s) to identify. Enter to skip, 'r' to replay.\n")
    for row in unnamed:
        meetings = ", ".join(dict.fromkeys(row["meetings"]))[:70] or "unknown"
        click.echo(
            f"  {row['id']}  {row['observations']} meeting(s), "
            f"{row['speech_secs'] / 60:.1f} min — {meetings}"
        )
        while True:
            # Not blocking: the question goes up while the voice is still in
            # the listener's ear, which is when they can answer it.
            _play_voice(row["id"], wait=False)
            answer = click.prompt("     who is this?", default="", show_default=False).strip()
            if answer.lower() != "r":
                break
        _stop_playing()
        if answer:
            voiceprints.name_voice(row["id"], answer)
            click.echo(click.style(f"     ✓ named {answer}", fg="green"))
        click.echo()


def _resolve_transcript(transcript_id: str, meet_file: Path) -> Path | None:
    """The transcript this Meet export belongs to."""
    from trnscrb.storage import NOTES_DIR

    if transcript_id:
        matches = sorted(NOTES_DIR.glob(f"*{transcript_id}*.txt"))
        return matches[-1] if matches else None
    # Meet names its export after the meeting and its date; both appear in
    # our filename too, so the date is usually enough to pin it down.
    dates = re.findall(r"(\d{4})[-/](\d{2})[-/](\d{2})", meet_file.stem)
    candidates = sorted(NOTES_DIR.glob("*.txt"))
    if dates:
        stamp = "-".join(dates[0])
        candidates = [c for c in candidates if c.name.startswith(stamp)] or candidates
    return candidates[-1] if candidates else None


def _voice_for(label: str, meeting_stem: str) -> str | None:
    """The stored voice observed under this diarizer label in this meeting."""
    from trnscrb import voiceprints

    for voice in voiceprints.load().get("voices", {}).items():
        voice_id, entry = voice
        for seen in entry.get("seen") or []:
            if seen.get("label") == label and seen.get("meeting", "") in meeting_stem:
                return voice_id
    return None


@cli.command(name="voices")
@click.option(
    "--name", "naming", nargs=2, default=None, help="Name an identity: <voice-id> <name>."
)
@click.option("--forget", "forget_id", default="", help="Delete an identity by voice id.")
@click.option("--verbose", is_flag=True, help="List the meetings each voice appeared in.")
@click.option("--play", "play_id", default="", help="Play this voice's saved clip.")
@click.option("--label", "interactive", is_flag=True, help="Play each unnamed voice and name it.")
@click.option("--merge", is_flag=True, help="Fold identities that are really the same voice.")
@click.option(
    "--similarity",
    type=click.FloatRange(0.5, 1.0),
    default=None,
    help="With --merge: how alike two voices must be to fold (default 0.90).",
)
@click.option(
    "--prune",
    is_flag=True,
    help="Forget unnamed voices heard once and not again in the last 30 days.",
)
@click.option("--dry-run", is_flag=True, help="With --merge/--prune: show, don't save.")
def voices_cmd(
    naming,
    forget_id: str,
    verbose: bool,
    play_id: str,
    interactive: bool,
    merge: bool,
    similarity: float | None,
    prune: bool,
    dry_run: bool,
):
    """List the voice identities learned across meetings, or name one.

    Naming applies to every meeting that voice has appeared in, not just the
    most recent one.
    """
    from trnscrb import voiceprints
    from trnscrb.settings import get as get_setting

    if prune:
        before = len(voiceprints.load().get("voices") or {})
        gone = voiceprints.prune(dry_run=dry_run)
        if not gone:
            click.echo("Nothing to prune — every unnamed voice recurred or is recent.")
            return
        click.echo("  " + ", ".join(gone))
        verb = "would leave" if dry_run else "left"
        click.echo(f"\nPruning {len(gone)} {verb} {before - len(gone)} of {before} voices.")
        return

    if merge:
        before = len(voiceprints.load().get("voices") or {})
        bar = voiceprints.DUPLICATE_SIMILARITY if similarity is None else similarity
        merged = voiceprints.merge_duplicates(bar, dry_run=dry_run)
        if not merged:
            click.echo("No duplicates — every stored voice is clearly distinct.")
            return
        for kept, absorbed, score in merged:
            click.echo(f"  {absorbed:<10} → {kept:<10} ({score:.3f})")
        verb = "would leave" if dry_run else "left"
        click.echo(f"\n{len(merged)} merge(s) {verb} {before - len(merged)} of {before} voices.")
        return

    if play_id:
        if not _play_voice(play_id):
            click.echo(f"No saved clip for {play_id}.", err=True)
            sys.exit(1)
        return

    if interactive:
        _label_voices()
        return

    if forget_id:
        if voiceprints.forget(forget_id):
            click.echo(f"Forgot {forget_id}.")
        else:
            click.echo(f"No voice stored as {forget_id}.", err=True)
            sys.exit(1)
        return

    if naming:
        voice_id, name = naming
        if not voiceprints.name_voice(voice_id, name):
            click.echo(f"No voice stored as {voice_id}.", err=True)
            sys.exit(1)
        seen = next((r for r in voiceprints.summary() if r["id"] == voice_id), None)
        meetings = len(seen["meetings"]) if seen else 0
        click.echo(f"{voice_id} is now {name} — applies to {meetings} past meeting(s).")
        return

    rows = voiceprints.summary()
    if not rows:
        click.echo("No voices learned yet — identities accumulate as you record meetings.")
        click.echo(f"Stored at {voiceprints.STORE} once there is something to store.")
        if not get_setting("cluster_voices"):
            click.echo("\nOnly your own voice is learned. To cluster other people's voices:")
            click.echo("  trnscrb config set cluster_voices true")
        return

    data = voiceprints.load()
    click.echo(f"\n  Pipeline: {data.get('model') or 'unknown'}")
    click.echo(f"  Stored at {voiceprints.STORE}\n")
    for row in rows:
        label = row["name"] or click.style("unnamed", dim=True)
        click.echo(
            f"  {row['id']:<10} {label:<20} {row['observations']:>3} meeting(s)  "
            f"{row['speech_secs'] / 60:>6.1f} min  dim {row['dimension']}"
            + ("" if row["clip"] else click.style("  no clip", dim=True))
        )
        if verbose:
            for meeting in dict.fromkeys(row["meetings"]):
                click.echo(f"             ↳ {meeting}")
    click.echo()


@cli.command(name="retry")
def retry_cmd():
    """Transcribe every preserved recording that has no transcript yet."""
    from trnscrb import backlog, storage

    pending = storage.pending_audio()
    if not pending:
        click.echo("Nothing pending — every preserved recording has a transcript.")
        return

    click.echo(f"{len(pending)} recording(s) waiting to be transcribed.\n")
    for audio_file in pending:
        click.echo(f"Transcribing {audio_file.name} …")
        try:
            out, count = backlog.transcribe_file(audio_file)
            click.echo(f"  ✓ {count} segments → {out.name}")
        except Exception as e:
            click.echo(click.style(f"  ✗ {e}", fg="red"))


@cli.command()
def models():
    """List the model catalog: what trnscrb downloads, its state, and the pick for this machine."""
    from trnscrb import catalog

    facts = catalog.machine_facts()
    rec = catalog.recommend(facts)
    hw = "Apple Silicon" if facts["apple_silicon"] else "Intel"

    click.echo()
    click.echo(f"  Model catalog — {hw}, {facts['ram_gb']:.0f} GB RAM")
    click.echo()
    for entry in catalog.CATALOG:
        v = catalog.verify(entry)
        on_disk = _human_size(v["size_bytes"]) if v["size_bytes"] else "—"
        status = {
            catalog.MISSING: click.style("missing", fg="yellow"),
            catalog.OK: click.style("verified", fg="green"),
            catalog.MISMATCH: click.style("CHECKSUM MISMATCH", fg="red"),
            catalog.NOT_VERIFIABLE: "downloaded",
        }[v["status"]]
        star = click.style("  ← recommended", fg="green") if entry["id"] == rec["entry_id"] else ""
        extra = f" ({entry['model_size']})" if entry.get("model_size") else ""
        click.echo(
            f"  {entry['id']:<20}{extra:<9}{entry['backend']:<16}"
            f"{entry['approx_size_gb']:>7.2f} GB {on_disk:>9}  {status}{star}"
        )
    click.echo()
    click.echo(f"  Recommended: {rec['backend']} — {rec['model']}")
    click.echo(f"  {rec['reason']}")
    click.echo()


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


@cli.command()
def status():
    """Show what trnscrb is doing right now and whether it's healthy."""
    import shutil as _sh

    import trnscrb
    from trnscrb import storage
    from trnscrb.app_bundle import is_installed
    from trnscrb.settings import load as load_settings
    from trnscrb.single_instance import SingleInstance
    from trnscrb.storage import NOTES_DIR

    click.echo()
    click.echo(click.style(f"Trnscrb {trnscrb.__version__}", bold=True))
    click.echo("=" * 42)

    lock = SingleInstance()
    if lock.acquire():
        lock.release()
        app_running = False
        _row("App running", False, "start with `trnscrb start`")
    else:
        app_running = True
        _row("App running", True, f"pid {lock.holder_pid()}")

    # A running app whose install was replaced looks healthy from the outside
    # but has lost every module it had not yet imported.
    app_state = storage.read_app_state() or {}
    stale_root = str(app_state.get("install_root") or "")
    if stale_root and not Path(stale_root).is_dir():
        _row(
            "App up to date",
            False,
            "running a deleted install — restart Trnscrb to finish the upgrade",
        )

    info = storage.get_live_session_info()
    if info:
        detail = Path(str(info["path"])).name
        started = info.get("started_at")
        if started:
            secs = int((datetime.now() - datetime.fromisoformat(started)).total_seconds())
            detail += f" — {secs // 60}m{secs % 60:02d}s"
        _row("Recording", True, detail)
    else:
        _row("Recording", False, "idle")

    settings = load_settings()
    _row("Auto-transcribe", bool(settings.get("auto_record")), "")

    from trnscrb import transcriber as _transcriber

    for ctx in ("dictation", "meeting"):
        try:
            _row(f"Backend ({ctx})", True, _transcriber._backend(ctx))
        except RuntimeError:
            _row(f"Backend ({ctx})", False, f"invalid: {settings.get(ctx + '_backend')}")
    # A missing model is where first-run guidance pays off: name it and point
    # at the catalog's pick for this machine instead of a generic download.
    from trnscrb import catalog

    missing = [
        e
        for e in catalog.configured_entries(settings)
        if catalog.verify(e)["status"] == catalog.MISSING
    ]
    if missing:
        rec = catalog.recommend()
        size = f" (size {rec['model_size']})" if rec.get("model_size") else ""
        click.echo(
            click.style(
                f"  ⚠ transcription model(s) not downloaded: {', '.join(e['id'] for e in missing)}",
                fg="yellow",
            )
        )
        click.echo(
            f"  Recommended for this machine: {rec['backend']}{size} — {rec['model']}; "
            "`trnscrb models` for the full catalog"
        )
    if settings.get("denoise"):
        from trnscrb import denoise as _denoise

        if _denoise.available():
            _row("Noise filter", True, "on (denoise local audio)")
        else:
            _row(
                "Noise filter",
                False,
                "on but noisereduce missing — run `uv add noisereduce`",
            )
    else:
        _row("Noise filter", False, "off (opt-in)")

    if settings.get("auto_enrich_dictation"):
        _row("Auto-enrich dictation", True, "drafts brain-dump notes")
    else:
        _row("Auto-enrich dictation", False, "off — use ``trnscrb dictation enrich``")

    # Push-to-talk: where the hold-to-dictate combo stands.
    from trnscrb import hotkey

    ptt_spec = str(settings.get("dictation_ptt_key") or "").strip()
    ptt_key = hotkey.parse(ptt_spec) if ptt_spec else None
    if ptt_key:
        display = hotkey.display_spec(ptt_key.key_code, ptt_key.flags)
        detail = f"{display} — hold to dictate, release to stop"
        if app_running:
            # Live from the running app's published state: the last PTT key
            # press and its verdict. Freshness-capped so a stale state file
            # never reads as current activity.
            last = ((app_state or {}).get("ptt") or {}).get("last_event") or {}
            if last:
                import time as _time

                age = _time.time() - float(last.get("t") or 0)
                if 0 <= age < 300:
                    verdict = "matched" if last.get("matched") else "no modifiers"
                    detail += f" · last press {age:.0f}s ago ({verdict})"
        _row("Push-to-talk", True, detail)
    elif ptt_spec:
        _row("Push-to-talk", False, f"unrecognized key spec '{ptt_spec}'")
    else:
        _row(
            "Push-to-talk",
            False,
            "off — `trnscrb config set dictation_ptt_key ctrl+alt+f8`",
        )
    click.echo()

    binary = _sh.which("trnscrb") or sys.executable
    _row("Trnscrb.app wrapper", is_installed(binary), "permission identity")
    sa_ok, sa_source = _system_audio_ready()
    _row(
        "System audio permission",
        sa_ok,
        "Screen Recording" + ("" if sa_source == "app" else " (this terminal — app not running)"),
    )
    _row("ffmpeg", bool(_sh.which("ffmpeg")), "audio decoding")
    diar_ok, diar_detail = _diarization_ready()
    _row("Speaker labels", diar_ok, diar_detail)
    # Only shown once it has something to report: a restart loop that stopped
    # itself leaves no other trace the user would go looking for.
    from trnscrb import health as _health

    if _health.get(_health.APP_START):
        entry = _health.get(_health.APP_START) or {}
        _row("App startup", bool(entry.get("ok")), _health.describe(_health.APP_START))
    if _OPENCODE_CONFIG.exists() and _mcp_configured():
        detail = (
            "OpenCode" if _mcp_config_healthy() else "stale command path — run `trnscrb install`"
        )
        _row("MCP server", _mcp_config_healthy(), detail)
    # Remote push state from the local ledger — no network call, so this
    # command stays fast and works while the server is down.
    from trnscrb import push as _push

    if _push.is_configured():
        pending = _push.pending_count()
        last = _push.last_push()
        detail = (f"{pending} pending" if pending else "in sync") + (
            f", last push {last[1][11:19]}" if last else ", never pushed"
        )
        _row("Remote", pending == 0, detail)
    else:
        _row("Remote", False, "off (no remote_url)")
    click.echo()

    # Sort by the filename's date prefix, not mtime — maintenance passes
    # (orphan finalization) touch old files and would skew "latest".
    transcripts = sorted(NOTES_DIR.glob("*.txt"), key=lambda p: p.name)
    if transcripts:
        click.echo(f"  Transcripts: {len(transcripts)} in {NOTES_DIR}")
        click.echo(f"  Latest:      {transcripts[-1].name}")
    else:
        click.echo(f"  Transcripts: none yet ({NOTES_DIR})")
    preserved = list(NOTES_DIR.glob("*.wav"))
    if preserved:
        total_mb = sum(w.stat().st_size for w in preserved) / 1_000_000
        days = int(settings.get("retention_audio_days") or 0)
        note = f"deleted after {days} days" if days else "kept forever"
        click.echo(f"  Preserved audio: {len(preserved)} file(s), {total_mb:.0f} MB ({note})")
    pending = storage.pending_audio()
    if pending:
        click.echo(
            click.style(
                f"  ⚠  {len(pending)} recording(s) not transcribed — run `trnscrb retry`",
                fg="yellow",
            )
        )
    click.echo()


def _synthetic_clip(seconds: float = 12.0) -> Path:
    """A throwaway WAV to push through the real pipeline.

    Two alternating tone patterns, not speech: the probe is asking whether
    the machinery turns over end to end — decode, model load, inference,
    embeddings — not how well it separates voices. Real audio would make the
    speaker count meaningful and the check non-deterministic, and the count
    is not what has ever broken.
    """
    import math
    import struct
    import tempfile
    import wave

    rate = 16_000
    frames = []
    for i in range(int(seconds * rate)):
        t = i / rate
        base = 120 if int(t / 3) % 2 == 0 else 210
        value = sum(math.sin(2 * math.pi * base * h * t) / h for h in (1, 2, 3, 4, 5))
        frames.append(struct.pack("<h", int(max(-1.0, min(1.0, value / 2.3)) * 9000)))

    path = Path(tempfile.mkstemp(suffix=".wav")[1])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(frames))
    return path


@cli.command()
@click.option("--quick", is_flag=True, help="Skip the model load and inference (seconds, not ~2m).")
def doctor(quick: bool):
    """Run the speaker-labelling stack end to end and report where it breaks.

    `trnscrb status` can only tell you the parts are present. This actually
    decodes audio, loads the pipeline and diarizes a clip, which is the only
    way to catch the failures that leave every transcript looking fine.
    """
    from trnscrb import diarizer, health
    from trnscrb.settings import read_hf_token

    click.echo("\n  Diagnosing speaker labels\n")
    # Two independent verdicts. Speaker labels can work perfectly on a machine
    # with no system-audio permission, and saying "broken" about the first
    # because of the second would be wrong in both directions.
    failures: list[str] = []
    audio_failures: list[str] = []

    def _check(label: str, fn, fix: str = "", bucket: list[str] | None = None):
        try:
            detail = fn() or "ok"
        except Exception as e:
            _row(label, False, click.style(str(e)[:120], fg="red"))
            if fix:
                click.echo(f"    → {fix}")
            (failures if bucket is None else bucket).append(label)
            return False
        _row(label, True, detail)
        return True

    def _torch():
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        return f"{torch.__version__} on {device}"

    def _decode():
        clip = _synthetic_clip(1.0)
        try:
            audio = diarizer._audio_input(clip)
            if not isinstance(audio, dict):
                raise RuntimeError("fell back to the pipeline's own decoder")
            return f"soundfile, {audio['waveform'].shape[1]} frames @ {audio['sample_rate']} Hz"
        finally:
            clip.unlink(missing_ok=True)

    token = read_hf_token()
    ok = _check(
        "HuggingFace token",
        lambda: "found" if token else _fail("no token in HF_TOKEN or ~/.cache/huggingface/token"),
        "https://hf.co/settings/tokens, then `huggingface-cli login`",
    )
    _check("torch", _torch, "reinstall trnscrb — the upgrade may have replaced its tree")
    _check(
        "audio decoding",
        _decode,
        "install soundfile; without it pyannote falls back to torchcodec/FFmpeg",
    )

    candidates = diarizer.pipeline_candidates()
    downloaded = next((m for m in candidates if diarizer.is_downloaded(m)), None)
    _check(
        "pipeline downloaded",
        lambda: downloaded or _fail(f"none of {', '.join(candidates)} is in the local cache"),
        f"accept the model terms at hf.co/{candidates[0]}",
    )

    if quick or not ok or not downloaded:
        if quick:
            click.echo("\n  (--quick: model load and inference not tested)")
    else:
        clip = _synthetic_clip()
        try:
            loaded = _check(
                "pipeline loads",
                lambda: diarizer._get_pipeline(token) and diarizer.pipeline_id(),
                "delete ~/.cache/huggingface/hub/models--pyannote--* and let it re-download",
            )
            if loaded:
                result: dict = {}

                def _run():
                    turns, embeddings = diarizer.diarize_with_embeddings(clip, token)
                    result["turns"], result["embeddings"] = turns, embeddings
                    return f"{len(turns)} turn(s), {len({t['speaker'] for t in turns})} speaker(s)"

                if _check("diarizes a clip", _run):
                    dims = ", ".join(
                        str(d) for d in sorted({len(v) for v in result["embeddings"].values()})
                    )
                    _check(
                        "voice embeddings",
                        lambda: (
                            f"{len(result['embeddings'])} × dim {dims or '—'} "
                            f"in {diarizer.embedding_space()} space"
                        ),
                    )
                    state, comparable = _voiceprint_store_state(diarizer.embedding_space())
                    if comparable:
                        _row("voiceprint store", True, state)
                    else:
                        # Not a broken stack — the next enrolment will work.
                        # It is the stored voices that are about to go.
                        click.echo(
                            f"  {click.style('!', fg='yellow')} {'voiceprint store':<30} "
                            f"{click.style('warning', fg='yellow')}  {state}"
                        )
        finally:
            clip.unlink(missing_ok=True)

    click.echo("\n  Diagnosing system audio\n")
    _check(
        "capture helper",
        _capture_helper_state,
        "run `trnscrb install` to rebuild the app bundle",
        bucket=audio_failures,
    )
    _check("screen recording", _screen_recording_state, _TCC_RESET_HINT, bucket=audio_failures)

    click.echo("\n  Diagnosing model integrity\n")
    from trnscrb import catalog

    integrity = catalog.verify_all()
    mismatches = [v for v in integrity if v["status"] == catalog.MISMATCH]
    if mismatches:
        # A corrupted download passes every "is it there?" check and only
        # blows up at load time; the checksum is the check that sees it.
        for v in mismatches:
            _row(
                f"model {v['id']}",
                False,
                "checksum mismatch — delete the cache copy and re-download",
            )
        click.echo(
            click.style(f"  Model integrity broken: {len(mismatches)} mismatch(es)", fg="red")
        )
    else:
        click.echo(
            "  No checksum mismatches (pinned entries only — `trnscrb models` for download state)"
        )

    click.echo()
    for component in sorted(health.LABELS):
        if health.get(component):
            entry = health.get(component) or {}
            _row(health.LABELS[component], bool(entry.get("ok")), health.describe(component))

    if not failures and not quick and downloaded and token:
        # A green probe is evidence the stack works now, so a stale failure
        # from last week should stop being reported as the current state.
        health.record_ok(health.DIARIZATION, "verified by `trnscrb doctor`")
        click.echo(click.style("\n  Speaker labels work end to end.", fg="green"))
    elif failures:
        click.echo(click.style(f"\n  Broken: {', '.join(failures)}", fg="red"))

    if audio_failures:
        click.echo(
            click.style(f"  System audio unavailable: {', '.join(audio_failures)}", fg="red")
        )
        click.echo("  Recordings will capture your microphone only.")
    click.echo()


def _fail(message: str):
    raise RuntimeError(message)


# The failure this exists for: the app bundle is ad-hoc signed, so macOS can
# only pin the Screen Recording grant to the binary's exact hash. Replacing
# the capture binary — which every launcher change does — invalidates the
# record while leaving the entry in System Settings looking enabled. The
# checkbox says yes, the capture says no, and nothing on screen explains it.
_TCC_RESET_HINT = (
    "the entry in System Settings is stale — the capture binary changed and "
    "an ad-hoc signature cannot carry the grant across it. Clear it and let "
    "macOS ask again:\n"
    "      tccutil reset ScreenCapture io.trnscrb.app\n"
    "      then quit and reopen Trnscrb, and start a recording to get the prompt"
)


def _capture_helper_state() -> str:
    """Where the capture helper is, and whether the installed bundle is current."""
    import shutil

    from trnscrb import sck_helper
    from trnscrb.app_bundle import _bundle_marker, _packaged_bundle, bundle_path

    helper = sck_helper.helper_path()
    if helper is None:
        _fail("not found in the app bundle")

    installed = _bundle_marker(bundle_path())
    try:
        packaged = _bundle_marker(_packaged_bundle(Path(shutil.which("trnscrb") or "")))
    except Exception:
        packaged = None
    if installed and packaged and installed != packaged:
        _fail(
            f"the installed bundle is older than the packaged one "
            f"({installed.splitlines()[0]} vs {packaged.splitlines()[0]}) — run `trnscrb install`"
        )
    version = (installed or "?").splitlines()[0]
    return f"launcher v{version}"


def _screen_recording_state() -> str:
    """Whether the helper can actually capture, which is the only thing that counts."""
    from trnscrb import sck_helper

    granted = sck_helper.has_permission()
    if granted is None:
        _fail("could not ask the helper — is the app bundle installed?")
    if not granted:
        _fail("denied: system audio will not be recorded, only your microphone")
    return "granted"


def _voiceprint_store_state(space: str) -> tuple[str, bool]:
    """(description, still comparable) for the stored voices.

    A pipeline or projection change makes every stored vector incomparable
    with new ones, and the store is silently discarded on the next enrolment.
    Worth knowing the meeting before it happens rather than the meeting after.
    """
    from trnscrb import voiceprints

    data = voiceprints.load()
    voices = data.get("voices") or {}
    if not voices:
        return "empty — voices accumulate as you record", True
    stored = data.get("space") or "unknown"
    named = sum(1 for v in voices.values() if v.get("name"))
    state = f"{len(voices)} voice(s), {named} named"
    if stored != space:
        return (
            f"{state} — stored in {stored} space, pipeline now produces {space}; "
            "they will be discarded on the next enrolment",
            False,
        )
    return state, True


@cli.command()
@click.argument("label", required=False, default="")
def bookmark(label: str):
    """Mark this moment in the running recording (optionally with a note).

    Bind it to a hotkey via Raycast/Shortcuts for one-key marking — no
    Accessibility permission needed, unlike a built-in global hotkey.
    """
    from trnscrb import storage

    offset = storage.add_bookmark(label)
    if offset is None:
        raise click.ClickException("Nothing is recording right now.")
    stamp = f"{int(offset) // 60:02d}:{int(offset) % 60:02d}"
    click.echo(f"  ⭐ Bookmarked at {stamp}" + (f" — {label}" if label else ""))


@cli.command()
@click.option("--all", "show_all", is_flag=True, help="Include completed items.")
def tasks(show_all: bool):
    """List your tracked action items across all meetings."""
    from trnscrb import action_items

    action_items.sync_from_obsidian()
    items = action_items.load()
    if not show_all:
        items = [i for i in items if i.get("status") == "open"]
    if not items:
        click.echo("No open action items." if not show_all else "No action items yet.")
        return
    for i in items:
        box = "[x]" if i.get("status") == "done" else "[ ]"
        refs = ""
        if i.get("jira"):
            refs += click.style(f"  {', '.join(i['jira'])}", fg="magenta")
        if i.get("github"):
            refs += click.style("  gh", fg="blue")
        meeting = i.get("meeting_title", "")
        click.echo(
            f"  {box} {i['text']}"
            + click.style(f"  ({i['id']})", dim=True)
            + refs
            + (click.style(f"  — {meeting}", dim=True) if meeting else "")
        )


@cli.group()
def config():
    """Get or set trnscrb settings (e.g. `trnscrb config set user_name Jonathan`)."""


@config.command(name="list")
def config_list():
    """Show all settable settings and their current values."""
    from trnscrb import settings

    current = settings.load()
    for key in settings.scalar_keys():
        click.echo(f"  {key} = {json.dumps(current.get(key, settings.default_for(key)))}")


@config.command(name="get")
@click.argument("key")
def config_get(key):
    """Print the current value of KEY."""
    from trnscrb import settings

    if key not in settings.scalar_keys():
        raise click.ClickException(f"Unknown setting '{key}'. See `trnscrb config list`.")
    click.echo(json.dumps(settings.get(key)))


@config.command(name="set")
@click.argument("key")
@click.argument("value")
def config_set(key, value):
    """Set KEY to VALUE (type inferred from the setting's default)."""
    from trnscrb import settings

    if key not in settings.scalar_keys():
        raise click.ClickException(f"Unknown setting '{key}'. See `trnscrb config list`.")
    if key == "dictation_ptt_key":
        # Validate the PTT spec here: an unparseable value would be stored
        # fine, then the menu bar would quietly show "PTT: off" with no
        # trace of why.
        from trnscrb import hotkey

        if value and hotkey.parse(value) is None:
            raise click.ClickException(
                f"'{value}' is not a valid PTT combo — e.g. ctrl+alt+f8 or "
                "caps+t; empty turns PTT off."
            )
    coerced = _coerce_setting(value, settings.default_for(key))
    settings.put(key, coerced)
    click.echo(f"  {key} = {json.dumps(coerced)}")


def _coerce_setting(value: str, default):
    """Coerce a CLI string to the type of the setting's default."""
    if isinstance(default, bool):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise click.ClickException(f"Expected a boolean (true/false), got '{value}'.")
    if isinstance(default, int):
        try:
            return int(value)
        except ValueError as e:
            raise click.ClickException(f"Expected an integer, got '{value}'.") from e
    return value


def _running_app_pid() -> int | None:
    """PID of the running menu-bar app, or None if it isn't running."""
    import os

    from trnscrb.single_instance import SingleInstance

    pid = SingleInstance().holder_pid()
    if not pid:
        return None
    try:
        os.kill(pid, 0)  # probe liveness without signalling
    except OSError:
        return None
    return pid


@cli.command()
def toggle():
    """Start or stop recording in the running app.

    Sends the app a signal to flip recording on/off. Bind it to a hotkey via
    macOS Shortcuts or Raycast for one-key start/stop — no Accessibility or
    Input-Monitoring permission needed, unlike a built-in global hotkey.
    """
    import os
    import signal

    pid = _running_app_pid()
    if pid is None:
        raise click.ClickException("Trnscrb isn't running. Start it first.")
    try:
        os.kill(pid, signal.SIGUSR1)
    except OSError as e:
        raise click.ClickException(f"Could not signal the app: {e}") from e
    click.echo("  ⏺  Toggled recording (start/stop).")


@cli.command()
def devices():
    """List available audio input devices."""
    from trnscrb.recorder import Recorder

    devs = Recorder.list_input_devices()
    if not devs:
        click.echo("No input devices found.")
        return
    for d in devs:
        click.echo(f"  [{d['index']}] {d['name']}  {d['channels']}ch")


@cli.command()
@click.option(
    "--no-save",
    is_flag=True,
    default=False,
    help="Do not save a note — the text only lands on the clipboard / active field "
    "(honored by the menu-bar app too, not just the fallback child).",
)
@click.argument("preset", type=click.Choice(("message", "brain-dump")))
def dictate(preset, no_save):
    """Signal the menu-bar app to start a dictation of the given preset.

    Bind this to a hotkey (Shortcuts, Raycast, Skim) for quick access. Sends
    SIGUSR2 to the running app along with the preset — the menu-bar app
    records in-process, so you can stop it from the menu bar. With
    ``--no-save`` nothing is written: the text only lands in the focused
    app (and the dictation auto-stops when you stop talking).

    If the menu-bar app is not running, falls back to ``trnscrb dictation start``
    which launches a detached child process.
    """
    from trnscrb import dictation as d

    pid = _running_app_pid()
    if pid:
        # Try the signal-channel first.
        d.write_start_request(preset, save_note=not no_save)
        try:
            import os
            import signal

            os.kill(pid, signal.SIGUSR2)
        except OSError as e:
            click.echo(f"Could not signal the app: {e}", err=True)
            d.clear_start_request()
            return
        click.echo(f"  🎙  {d.preset_label(preset)} dictation started via the menu bar app.")
        return

    # App isn't running — fall back to the detached-child path.
    reason = d.refusing_reason()
    if reason:
        click.echo(reason, err=True)
        sys.exit(1)

    d.clear_result()
    child_cmd = [sys.executable, "-m", "trnscrb.dictation", preset]
    if no_save:
        child_cmd.append("--no-save")
    try:
        subprocess.Popen(
            child_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        click.echo(f"Could not start the dictation process: {e}", err=True)
        sys.exit(1)

    pid = d.wait_for_pid(timeout=5.0)
    if not pid:
        click.echo("The dictation process did not start.", err=True)
        sys.exit(1)
    click.echo(
        f"  🎙  {d.preset_label(preset)} recording (pid {pid}). "
        "Finish it with ``trnscrb dictation stop``."
    )


# ── dictation ────────────────────────────────────────────────────────────────

_DICTATION_PRESETS = ("message", "brain-dump")


@cli.group()
def dictation():
    """Dictate short voice notes — to the clipboard, or as brain-dump notes.

    message    verbatim dictation → clipboard + a `message-<HHMM>` note
    brain-dump raw capture saved as a `brain-dump-<HHMM>` note, optionally
               turned into a draft with `trnscrb dictation draft <id>`

    No filler removal, no AI summary, no diarization — your phrasing stays
    yours. Refuses to start while a meeting is recording.
    """


@dictation.command(name="record")
@click.option(
    "--preset",
    type=click.Choice(_DICTATION_PRESETS),
    default="message",
    show_default=True,
    help="message copies the spoken text to the clipboard (and saves a note).",
)
@click.option(
    "--no-save",
    is_flag=True,
    default=False,
    help="Do not save a note — the text only lands on the clipboard / active field.",
)
def dictation_record(preset, no_save):
    """Record a dictation in the foreground; press Enter when you are done.

    Words appear on the screen as you speak (live transcription). The saved
    note is still produced from the full recording when you stop. Ctrl+C
    cancels without saving (the captured audio is discarded).
    """
    from trnscrb import dictation as d
    from trnscrb import settings

    reason = d.refusing_reason()
    if reason:
        click.echo(reason, err=True)
        sys.exit(1)

    click.echo(
        f"  🎙  {d.preset_label(preset)} — speak, then press Enter to finish (Ctrl+C cancels)."
    )
    recorder = d.new_recorder()
    started_at = datetime.now()

    def _print_live(text: str) -> None:
        click.echo(click.style("  · ", dim=True) + text)

    stop_event = threading.Event()
    live = threading.Thread(
        target=d.live_transcribe,
        args=(recorder, stop_event),
        kwargs={"on_text": _print_live},
        daemon=True,
    )
    cancelled = False
    try:
        live.start()
        click.pause(info="")
    except (KeyboardInterrupt, click.Abort):
        click.echo("\n  ⏹  Recording stopped early.")
        cancelled = True
    finally:
        stop_event.set()
        live.join(timeout=15)
    audio_path = recorder.stop()
    if not audio_path:
        click.echo("  No audio captured.", err=True)
        sys.exit(1)
    if cancelled:
        audio_path.unlink(missing_ok=True)
        sys.exit(0)

    click.echo("  Transcribing…")
    try:
        result = d.finish(preset, started_at, audio_path, save_note=not no_save)
    except Exception as e:
        click.echo(f"  Dictation failed: {e}", err=True)
        sys.exit(1)

    # Auto-draft brain-dump notes when the setting is on.
    if preset == "brain-dump" and result.get("path"):
        try:
            note_path = Path(result["path"])
            note_text = note_path.read_text(encoding="utf-8")
            body = d.note_body(note_text)
            if body and settings.get("auto_enrich_dictation"):
                from trnscrb.enricher import draft_dictation

                draft = draft_dictation(body)
                draft_path = note_path.parent / (note_path.stem + "-draft.txt")
                draft_path.write_text(draft["draft"], encoding="utf-8")
                click.echo(f"  ✎ Auto-drafted → {draft_path.name}")
        except Exception:
            click.echo("  ⚠  Auto-draft failed (see logs)", err=True)

    _print_dictation_result(result)


@dictation.command(name="start")
@click.option(
    "--preset",
    type=click.Choice(_DICTATION_PRESETS),
    default="message",
    show_default=True,
)
@click.option(
    "--no-save",
    is_flag=True,
    default=False,
    help="Do not save a note — the text only lands on the clipboard / active field.",
)
def dictation_start(preset, no_save):
    """Start a background dictation; finish it with `trnscrb dictation stop`.

    Runs detached, so you can start it from one terminal — or later bind the
    two commands to keyboard shortcuts without any extra plumbing.
    """
    from trnscrb import dictation as d

    reason = d.refusing_reason()
    if reason:
        click.echo(reason, err=True)
        sys.exit(1)
    pid = d.running_pid()
    if pid:
        click.echo(f"A dictation is already running (pid {pid}). Stop it first.", err=True)
        sys.exit(1)

    # A previous run's result must not be mistaken for this one's.
    d.clear_result()

    child_cmd = [sys.executable, "-m", "trnscrb.dictation", preset]
    if no_save:
        child_cmd.append("--no-save")
    try:
        subprocess.Popen(
            child_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        click.echo(f"Could not start the dictation process: {e}", err=True)
        sys.exit(1)

    pid = d.wait_for_pid(timeout=5.0)
    if not pid:
        click.echo("The dictation process did not start.", err=True)
        sys.exit(1)
    click.echo(
        f"  🎙  {d.preset_label(preset)} recording (pid {pid}). "
        "Finish it with `trnscrb dictation stop`."
    )


@dictation.command(name="stop")
def dictation_stop():
    """Stop the running dictation and produce its note / clipboard text."""
    import os
    import signal as _signal

    from trnscrb import dictation as d
    from trnscrb import settings

    pid = d.running_pid()
    if not pid:
        click.echo("No dictation is running.", err=True)
        sys.exit(1)
    try:
        os.kill(pid, _signal.SIGUSR1)
    except OSError as e:
        click.echo(f"Could not signal the dictation process: {e}", err=True)
        sys.exit(1)

    click.echo("  Finishing dictation…")
    result = d.wait_for_stop(timeout=180.0)
    if result is None:
        click.echo(
            "  Still transcribing — check again with `trnscrb dictation status`.",
            err=True,
        )
        sys.exit(1)

    # Auto-draft brain-dump notes when the setting is on.
    preset = result.get("preset", "brain-dump")
    if preset == "brain-dump" and result.get("path"):
        try:
            note_path = Path(result["path"])
            note_text = note_path.read_text(encoding="utf-8")
            body = d.note_body(note_text)
            if body and settings.get("auto_enrich_dictation"):
                from trnscrb.enricher import draft_dictation

                draft = draft_dictation(body)
                draft_path = note_path.parent / (note_path.stem + "-draft.txt")
                draft_path.write_text(draft["draft"], encoding="utf-8")
                click.echo(f"  ✎ Auto-drafted → {draft_path.name}")
        except Exception:
            click.echo("  ⚠  Auto-draft failed (see logs)", err=True)

    _print_dictation_result(result)


@dictation.command(name="status")
def dictation_status():
    """Show whether a background dictation is running and its last result."""
    from trnscrb import dictation as d

    pid = d.running_pid()
    if pid:
        click.echo(f"Dictation running (pid {pid}).")
    else:
        click.echo("No dictation running.")
    result = d.read_result()
    if not result:
        return
    if result.get("error"):
        click.echo(f"Last result: {result['error']}")
        return
    path = result.get("path")
    if not path:
        click.echo("Last result: nothing was said.")
        return
    clip = "on clipboard" if result.get("on_clipboard") else "not on clipboard"
    click.echo(f"Last result: {Path(path).name} ({clip})")


@dictation.command(name="list")
@click.option(
    "--meeting",
    default=None,
    help="Only show dictations from this meeting name (case-insensitive).",
)
def dictation_list(meeting):
    """List saved dictation notes, optionally grouped by meeting.

    Use ``--meeting NAME`` to filter notes for a specific meeting.
    Notes saved during an active meeting go into the meeting's
    subfolder and are auto-grouped.
    """
    from trnscrb import storage

    notes = storage.list_transcripts()
    dictation_ids = [
        n for n in notes if n["id"].startswith("message-") or n["id"].startswith("brain-dump")
    ]

    # Group by folder: notes in a meeting subfolder have the meeting name
    # in their parent directory.
    by_meeting: dict[str, list[dict]] = {}
    by_root: list[dict] = []

    for entry in dictation_ids:
        parts = Path(entry["path"]).parts
        # If note is at NOTES_DIR/<meeting>/note.txt
        if len(parts) >= 2 and parts[0] == "meeting-notes":
            meeting_slug = parts[1]
            # Try to reverse the slug back to a readable name.
            meeting_key = " ".join(w.title() for w in meeting_slug.replace("-", " ").split())
            if meeting_key.lower() == "meeting":
                meeting_key = f"Meeting {meeting_slug}"
            by_meeting.setdefault(meeting_key, []).append(entry)
        else:
            by_root.append(entry)

    if not dictation_ids:
        click.echo("No dictation notes found.")
        return

    if meeting:
        # Filter: match by meeting name or by root-level note ID.
        meeting = meeting.lower()
        hits = []
        for entry in dictation_ids:
            if meeting in entry["id"].lower():
                hits.append(entry)
            elif meeting in str(entry["path"]).lower():
                hits.append(entry)
        dictation_ids = hits

    if not dictation_ids:
        click.echo("No matching dictation notes.")
        return

    # Print grouped by meeting, then root-level notes.
    shown = 0
    for meeting_name in sorted(by_meeting.keys()):
        entries = by_meeting[meeting_name]
        click.echo(f"\n{click.style(meeting_name, bold=True)}")
        for entry in entries:
            click.echo(f"  {Path(entry['name']).stem}  ({entry['modified'][:16]})")
            shown += 1

    if by_root:
        click.echo(f"\n{click.style('Unsorted', bold=True)}")
        for entry in by_root:
            click.echo(f"  {Path(entry['name']).stem}  ({entry['modified'][:16]})")
            shown += 1

    if shown == 0:
        click.echo("(none)")


@dictation.command(name="notes")
@click.argument("meeting_name")
def dictation_notes(meeting_name):
    """Show all dictation notes saved for a meeting.

    Notes saved while a meeting was active are placed in the
    ``~/meeting-notes/<meeting>/`` subfolder — this command lists those.
    """
    from trnscrb import storage

    slug = re.sub(r"[^A-Za-z0-9_-]", "-", meeting_name)[:50]
    notes_dir = storage.NOTES_DIR / slug
    if not notes_dir.is_dir():
        click.echo(f"No dictation notes for ``{meeting_name}``.")
        return

    files = sorted(notes_dir.glob("*.txt"), key=lambda f: f.stat().st_mtime, reverse=True)
    if not files:
        click.echo(f"No dictation notes in ``{slug}/``.")
        return

    click.echo(f"Dictation notes for ``{meeting_name}`` ({len(files)}):")
    for f in files:
        stem = f.stem
        size = f.stat().st_size
        mtime = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        click.echo(f"  {stem:<30} {size:>6} bytes  {mtime}")
    click.echo()


@dictation.command(name="draft")
@click.option(
    "--all/--single",
    default=False,
    help="Run the draft pass on every dictation note instead of one.",
)
@click.argument("transcript_id", required=False, default=None)
def dictation_draft(transcript_id, all):
    """Run the LLM draft pass on a saved dictation note.

    The note id can be a full filename stem or a short suffix such as
    `message-0941` / `brain-dump-0941`. Uses the prompt at
    ~/.config/trnscrb/prompts/draft.md when present, else a built-in
    default.

    With ``--all`` the draft pass runs on every dictation note in the
    notes folder, saving each draft next to the original as
    ``<stem>-draft.txt``.
    """
    from trnscrb import dictation as d
    from trnscrb import storage
    from trnscrb.enricher import (
        draft_dictation,
        get_active_provider_config,
        provider_label,
    )

    if all:
        notes = storage.list_transcripts()
        dictation_notes = [
            n for n in notes if n["id"].startswith("message-") or n["id"].startswith("brain-dump")
        ]
        if not dictation_notes:
            click.echo("No dictation notes found.")
            return
        click.echo(f"Drafting {len(dictation_notes)} dictation note(s)…\n")
        for entry in dictation_notes:
            note_path = Path(entry["path"])
            try:
                note_text = note_path.read_text(encoding="utf-8")
                body = d.note_body(note_text)
                if not body:
                    click.echo(f"  ⏭ {note_path.name} (no spoken content)")
                    continue
                draft = draft_dictation(body)
                draft_path = note_path.parent / (note_path.stem + "-draft.txt")
                draft_path.write_text(draft["draft"], encoding="utf-8")
                provider_name = provider_label(draft["provider"])
                click.echo(f"  ✓ {note_path.name} → {draft_path.name} ({provider_name})")
            except Exception as e:
                click.echo(f"  ✗ {note_path.name}: {e}")
        click.echo()
        return

    if not transcript_id:
        click.echo("Provide a transcript id or use ``--all``.", err=True)
        sys.exit(1)

    path = d.resolve_note(transcript_id)
    if path is None:
        click.echo(f"No dictation note matching '{transcript_id}' found.", err=True)
        sys.exit(1)
    note_text = path.read_text(encoding="utf-8")
    body = d.note_body(note_text)
    if not body:
        click.echo(f"'{path.name}' has no spoken content.", err=True)
        sys.exit(1)

    provider, profile = get_active_provider_config()
    model_name = str(profile.get("model") or "<not selected>")
    click.echo(f"  Drafting with {provider_label(provider)} ({model_name})…")
    try:
        result = draft_dictation(body)
    except Exception as e:
        click.echo(f"  Draft failed: {e}", err=True)
        sys.exit(1)
    click.echo("")
    click.echo(result["draft"])
    click.echo(f"\n  ✓ Draft ready — from {path.name} ({provider_label(provider)})")


@dictation.command(name="command")
def dictation_command():
    """Record a spoken command and execute it.

    Matched commands: stop meeting, start meeting, bookmark, stop
    dictation, start message, start brain-dump.  Say the command and
    press Enter to finish; unmatched input is silently ignored.
    """
    from trnscrb import dictation as d
    from trnscrb import recorder as rec_module
    from trnscrb import storage, transcriber

    click.echo("Listening (press Enter when done)…")
    recorder = rec_module.Recorder(system_audio=False)
    recorder.start()
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        click.echo("")
    audio_path = recorder.stop()
    if not audio_path:
        click.echo("No audio captured.", err=True)
        return
    try:
        segments = transcriber.transcribe(audio_path, context="dictation")
    except Exception as e:
        click.echo(f"Transcription failed: {e}", err=True)
        return
    text = d.plain_text(segments)
    text = storage.clean_filler_words(text).strip()
    match = d.match_command(text)
    if match is None:
        click.echo(f"No command matched: ``{text}``")
        return
    cmd = match["command"]
    label = match.get("label", cmd)
    click.echo(f"  ✓ Matched: {label}")
    import signal as _sig

    if cmd == "stop_meeting":
        pid = _running_app_pid()
        if pid:
            try:
                import os

                os.kill(pid, _sig.SIGUSR1)
                click.echo("  Sent stop signal to menu-bar app.")
            except OSError:
                click.echo("  Could not signal the app.", err=True)
        else:
            click.echo("  No menu-bar app running — nothing to stop.")
    elif cmd == "start_meeting":
        pid = _running_app_pid()
        if pid:
            try:
                import os

                os.kill(pid, _sig.SIGUSR1)
                click.echo("  Sent start signal to menu-bar app.")
            except OSError:
                click.echo("  Could not signal the app.", err=True)
        else:
            click.echo("  No menu-bar app running.", err=True)
    elif cmd == "bookmark":
        offset = storage.add_bookmark()
        if offset is not None:
            click.echo(f"  Bookmark at {offset:.0f}s.")
        else:
            click.echo("  No meeting recording to bookmark.")
    elif cmd == "stop_dictation":
        pid = d.running_pid()
        if pid:
            try:
                import os

                os.kill(pid, _sig.SIGUSR1)
                click.echo(f"  Stopped dictation (pid {pid}).")
            except OSError:
                click.echo("  Could not signal the dictation process.", err=True)
        else:
            click.echo("  No dictation running.")
    elif cmd in ("start_message", "start_brain_dump"):
        sub_preset = "message" if cmd == "start_message" else "brain-dump"
        click.echo(f"  Start it with ``trnscrb dictation start {sub_preset}``.")


@dictation.command(name="enrich")
@click.argument("transcript_id")
def dictation_enrich(transcript_id):
    """Draft a clean version of a brain-dump note.

    The note id can be a full filename stem or a short suffix such as
    `brain-dump-0941`.  Uses the prompt at
    ~/.config/trnscrb/prompts/draft.md when present, else a built-in default.
    The draft is saved next to the original note as ``<stem>-draft.txt``.
    """
    from trnscrb import dictation as d
    from trnscrb.enricher import draft_dictation

    path = d.resolve_note(transcript_id)
    if path is None:
        click.echo(f"No dictation note matching '{transcript_id}' found.", err=True)
        sys.exit(1)
    note_text = path.read_text(encoding="utf-8")
    body = d.note_body(note_text)
    if not body:
        click.echo(f"'{path.name}' has no spoken content.", err=True)
        sys.exit(1)
    try:
        draft = draft_dictation(body)
    except Exception as e:
        click.echo(f"Draft failed: {e}", err=True)
        sys.exit(1)
    draft_path = path.parent / (path.stem + "-draft.txt")
    draft_path.write_text(draft["draft"], encoding="utf-8")
    click.echo(f"  ✓ Draft saved → {draft_path.name} ({draft['provider']})")


def _print_dictation_result(result: dict) -> None:
    if result.get("error"):
        click.echo(f"  ✗ {result['error']}", err=True)
        sys.exit(1)
    preset = result.get("preset") or "message"
    path = result.get("path")
    plain = result.get("plain") or ""
    if not path and not plain:
        click.echo("  Nothing was said.")
        return
    if path:
        click.echo(f"  ✓ Saved → ~/meeting-notes/{Path(path).name}")
    else:
        click.echo("  ✓ No note saved (dictate-without-saving).")
    if preset == "message":
        if result.get("pasted"):
            detail = result.get("paste_detail", "")
            click.echo(f"  ✎ {detail} (verbatim).")
        elif result.get("on_clipboard"):
            click.echo("  📋 Copied to the clipboard (verbatim).")
        elif path:
            click.echo("  ⚠  Clipboard copy failed — the text is in the saved note.")
        else:
            click.echo("  ⚠  Clipboard copy failed — no note was saved either.")
    if plain:
        click.echo("")
        click.echo(plain)


# ── helpers ───────────────────────────────────────────────────────────────────


def _row(label: str, ok: bool, detail: str = "", indent: int = 2):
    mark = click.style("✓", fg="green") if ok else click.style("✗", fg="red")
    status = click.style("ok", fg="green") if ok else click.style("missing", fg="yellow")
    pad = " " * indent
    click.echo(f"{pad}{mark} {label:<30} {status}  {detail}")


def _pkg_installed(import_name: str) -> bool:
    return importlib.util.find_spec(import_name.split(".")[0]) is not None


def _diarization_ready() -> tuple[bool, str]:
    """(ready, detail) for speaker labelling.

    Prefers what happened the last time diarization actually ran. A token and
    a model file on disk are what it takes to *try*; they were both present
    and correct for the six days this reported ✓ while every meeting failed
    on a decoder it could not load. Installed is not working.
    """
    from trnscrb import diarizer, health
    from trnscrb.settings import read_hf_token

    if not read_hf_token():
        return False, "optional — no HF token, transcripts have no speaker names"

    last = health.get(health.DIARIZATION)
    if last and not last.get("ok"):
        return False, health.describe(health.DIARIZATION) + " — run `trnscrb doctor`"

    candidates = diarizer.pipeline_candidates()
    downloaded = next((m for m in candidates if diarizer.is_downloaded(m)), None)
    if not downloaded:
        return False, f"accept the model terms at hf.co/{candidates[0]} — token alone is not enough"
    if last:
        return True, f"{downloaded} — {health.describe(health.DIARIZATION)}"
    return True, f"{downloaded} — never run, `trnscrb doctor` tests it"


def _system_audio_ready() -> tuple[bool, str]:
    """(granted, source) for the Screen Recording permission.

    TCC permissions are per process identity: only the running app can answer
    for Trnscrb.app, so its published state wins; otherwise we can merely
    check this terminal's identity, and say so.
    """
    try:
        from trnscrb.storage import read_app_state

        state = read_app_state()
        if state is not None and "system_audio_permission" in state:
            return bool(state["system_audio_permission"]), "app"
    except Exception:
        pass
    try:
        from trnscrb.recorder import Recorder

        return Recorder.system_audio_available(), "terminal"
    except Exception:
        return False, "terminal"


def _get_hf_token() -> str | None:
    from trnscrb.settings import read_hf_token

    return read_hf_token()


def _save_hf_token(token: str):
    d = Path.home() / ".cache" / "huggingface"
    d.mkdir(parents=True, exist_ok=True)
    (d / "token").write_text(token)


def _whisper_model_cached(size: str) -> bool:
    # faster-whisper stores models under ~/.cache/huggingface/hub/models--Systran--faster-whisper-*
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if any(hf_hub.glob(f"models--Systran--faster-whisper-{size}")):
        return True
    # also check ct2 local cache
    ct2_cache = Path.home() / ".cache" / "faster_whisper"
    return ct2_cache.exists() and any(ct2_cache.glob(f"*{size}*"))


def _parakeet_model_cached(model_id: str) -> bool:
    # huggingface cache paths use models--org--repo naming
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    cache_prefix = "models--" + model_id.replace("/", "--")
    return any(hf_hub.glob(f"{cache_prefix}*"))


def _normalize_backend(value) -> str:
    backend = str(value or "parakeet").strip().lower()
    if backend in {"auto", "parakeet", "whisper", "voxtral", "qwen3", "nemotron"}:
        return backend
    return "auto"


def _mcp_configured() -> bool:
    if not _OPENCODE_CONFIG.exists():
        return False
    try:
        config = json.loads(_OPENCODE_CONFIG.read_text())
        return "trnscrb" in config.get("mcp", {})
    except Exception:
        return False


def _mcp_command_path() -> str | None:
    """The executable OpenCode is configured to spawn for trnscrb, if any.

    OpenCode stores the command as a list (executable first); a bare string
    from an older config is tolerated.
    """
    try:
        config = json.loads(_OPENCODE_CONFIG.read_text())
        cmd = config["mcp"]["trnscrb"].get("command")
    except Exception:
        return None
    if isinstance(cmd, (list, tuple)):
        return cmd[0] if cmd else None
    return cmd


def _mcp_config_healthy() -> bool:
    """True if the configured MCP command exists and is runnable.

    A stale command path (e.g. a ~/.local/bin binary left behind after moving
    to Homebrew) makes OpenCode spawn a missing executable, which it
    reports as the server "disconnecting".
    """
    cmd = _mcp_command_path()
    if not cmd:
        return False
    import os

    return os.path.isfile(cmd) and os.access(cmd, os.X_OK)


def _write_mcp_config():
    config: dict = {}
    if _OPENCODE_CONFIG.exists():
        try:
            config = json.loads(_OPENCODE_CONFIG.read_text())
        except Exception:
            pass
    # Prefer the installed binary on PATH; fall back to python -m
    import shutil

    binary = shutil.which("trnscrb") or sys.executable
    if binary.endswith("trnscrb"):
        command = [binary, "server"]
    else:
        command = [binary, "-m", "trnscrb.mcp_server"]

    entry = config.setdefault("mcp", {}).setdefault("trnscrb", {})
    entry.update({"type": "local", "command": command, "enabled": True})
    _OPENCODE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    _OPENCODE_CONFIG.write_text(json.dumps(config, indent=2))


def _run(cmd: list[str]):
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        click.echo(click.style(f"  Command failed: {e}", fg="yellow"))
    except FileNotFoundError:
        click.echo(click.style(f"  Not found: {cmd[0]}", fg="yellow"))


# ── permission helpers ────────────────────────────────────────────────────────


def _request_mic_permission() -> None:
    """Briefly open the audio input stream to trigger the macOS mic permission dialog."""
    try:
        import time

        import sounddevice as sd

        stream = sd.InputStream(channels=1, samplerate=16000, dtype="float32")
        stream.start()
        try:
            time.sleep(0.3)
        finally:
            stream.stop()
            stream.close()
        click.echo(click.style("    ✓ Microphone access granted", fg="green"))
    except Exception as e:
        click.echo(click.style(f"    ⚠  Microphone: {e}", fg="yellow"))


def _request_calendar_permission() -> None:
    """Call Calendar via AppleScript to trigger the macOS calendar permission dialog."""
    try:
        from trnscrb.calendar_integration import get_current_or_upcoming_event

        get_current_or_upcoming_event()
        click.echo(click.style("    ✓ Calendar access granted (or skipped)", fg="green"))
    except Exception as e:
        click.echo(click.style(f"    ⚠  Calendar: {e}", fg="yellow"))


# ── login item helpers ────────────────────────────────────────────────────────

_LAUNCH_AGENT_LABEL = "io.trnscrb.app"
_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{_LAUNCH_AGENT_LABEL}.plist"


def _login_item_exists() -> bool:
    return _PLIST_PATH.exists()


def _login_item_needs_update() -> bool:
    """True if the plist predates the restart policy or the app-bundle launcher.

    A plist that still injects DYLD_LIBRARY_PATH must be rewritten too: the
    app cannot stay running with it (see _setup_login_item).
    """
    try:
        content = _PLIST_PATH.read_text()
    except OSError:
        return False
    return (
        "SuccessfulExit" not in content
        or "Trnscrb.app" not in content
        or "DYLD_LIBRARY_PATH" in content
    )


def _setup_login_item(binary_path: str) -> bool:
    """Write the launch-at-login agent.

    Deliberately sets no environment. An earlier version exported
    DYLD_LIBRARY_PATH=/opt/homebrew/lib:/usr/local/lib to dodge a segfault
    where a system FFmpeg clashed with the av package's bundled dylibs. That
    cured it by making *everything* the app loads prefer Homebrew's copies —
    including the ones AppKit and ImageIO reach for — and the app stopped
    surviving its own startup: dead three seconds in, every launch, but only
    when launched from here. It read as a launchd fault for four days.

    A dyld override is a process-wide instrument aimed at one library. If the
    av clash comes back it has to be handled where av is loaded.
    """
    # Launch through the app bundle when possible so TCC permission prompts
    # are attributed to "Trnscrb" (the bundle launcher runs `trnscrb start`).
    from trnscrb.app_bundle import ensure_bundle

    bundle_exec = ensure_bundle(binary_path)
    if bundle_exec:
        program_args = f"<string>{bundle_exec}</string>"
    else:
        program_args = f"<string>{binary_path}</string>\n        <string>start</string>"

    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{_LAUNCH_AGENT_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        {program_args}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>/tmp/trnscrb.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/trnscrb.err</string>
</dict>
</plist>
"""
    try:
        _PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        _PLIST_PATH.write_text(plist)
        # Load it for the current session (unload first in case it was previously loaded)
        subprocess.run(
            ["launchctl", "unload", str(_PLIST_PATH)],
            capture_output=True,
        )
        subprocess.run(
            ["launchctl", "load", str(_PLIST_PATH)],
            capture_output=True,
            check=True,
        )
        return True
    except Exception:
        return False


@cli.group()
def glossary():
    """View and edit the custom vocabulary the transcriber applies."""


@glossary.command(name="list")
def glossary_list():
    """Show all glossary terms and their aliases."""
    from trnscrb import glossary as g

    entries = g.load()
    if not entries:
        click.echo("Glossary is empty. Add a term with `trnscrb glossary add <term>`.")
        return
    for entry in entries:
        aliases = ", ".join(entry["aliases"])
        click.echo(entry["term"] + (f"  (aliases: {aliases})" if aliases else ""))


@glossary.command(name="add")
@click.argument("term")
@click.option(
    "--alias",
    "aliases",
    multiple=True,
    help="A mis-heard spelling to rewrite to TERM (repeatable).",
)
def glossary_add(term, aliases):
    """Add TERM (with optional --alias mishearings) to the glossary."""
    from trnscrb import glossary as g

    entries = g.add_terms([{"term": term, "aliases": list(aliases)}])
    click.echo(f"Added '{term}'. Glossary now has {len(entries)} term(s).")


@glossary.command(name="remove")
@click.argument("term")
def glossary_remove(term):
    """Remove TERM from the glossary."""
    from trnscrb import glossary as g

    if g.remove_term(term):
        click.echo(f"Removed '{term}'.")
    else:
        click.echo(f"'{term}' was not in the glossary.")


@glossary.command(name="train")
@click.argument("term")
def glossary_train(term):
    """Train a glossary entry by recording you saying it.

    Records a short utterance from the mic, transcribes it, and adds the
    canonical TERM with the ASR's version as an alias — so future
    transcriptions get corrected onto the canonical form.
    """
    from trnscrb import glossary as g
    from trnscrb import recorder as rec_module
    from trnscrb import transcriber

    click.echo(f"Say ``{term}`` now (press Enter when done)…")
    recorder = rec_module.Recorder(system_audio=False)
    recorder.start()
    try:
        input()  # block until user presses Enter
    except (EOFError, KeyboardInterrupt):
        click.echo("")  # clean newline after Ctrl-D / Ctrl-C
    audio_path = recorder.stop()
    if not audio_path:
        click.echo("No audio captured.", err=True)
        return

    try:
        segments = transcriber.transcribe(audio_path)
    except Exception as e:
        click.echo(f"Transcription failed: {e}", err=True)
        return
    # Build plain text from segments.
    text = " ".join(str(seg.get("text") or "").strip() for seg in segments if seg.get("text"))
    # Strip filler words — they don't help training.
    from trnscrb import storage as s

    text = s.clean_filler_words(text)
    text = text.strip()
    if not text:
        click.echo("No speech detected.", err=True)
        return
    # Merge into glossary: canonical term + ASR transcription as alias.
    entries = g.add_terms([{"term": term, "aliases": [text]}])
    click.echo(f"Trained '{term}' ← ``{text}``. Glossary now has {len(entries)} term(s).")


# ── push-to-talk ──────────────────────────────────────────────────────────────


@cli.group(name="ptt")
def ptt_group():
    """Push-to-talk: hold a key to dictate, release to stop and paste."""


@ptt_group.command(name="check")
def ptt_check():
    """Verify the PTT combo actually fires — press it once, get a verdict.

    The running app arms a one-shot self-test on its event tap; your press
    is verified, never dictated (no audio, no note). Reports why a check
    fails: tap not armed, no event seen, or modifiers never arriving.
    """
    import time as _time
    import uuid

    from trnscrb import hotkey, storage
    from trnscrb.settings import load as load_settings
    from trnscrb.single_instance import SingleInstance

    settings = load_settings()
    spec = str(settings.get("dictation_ptt_key") or "").strip()
    key = hotkey.parse(spec) if spec else None
    if key is None:
        click.echo(
            "PTT is off — set a combo first: `trnscrb config set dictation_ptt_key ctrl+shift+k`"
        )
        raise SystemExit(1)

    lock = SingleInstance()
    if lock.acquire():
        lock.release()
        click.echo("The app is not running — start it first: `trnscrb start`")
        raise SystemExit(1)

    display = hotkey.display_spec(key.key_code, key.flags)
    nonce = uuid.uuid4().hex[:8]
    storage.write_ptt_check_request(nonce)

    click.echo("Arming the self-test (the app picks it up within ~5s)…")
    st: dict = {}
    deadline = _time.time() + 20
    armed = False
    while _time.time() < deadline:
        st = ((storage.read_app_state() or {}).get("ptt") or {}).get("selftest") or {}
        if st.get("nonce") == nonce and (st.get("armed") or st.get("result")):
            armed = bool(st.get("armed"))
            break
        _time.sleep(0.25)
    if not armed:
        detail = st.get("detail") or (
            "the app never armed the self-test — is `trnscrb status` healthy?"
        )
        click.echo(f"✗ TAP NOT ARMED — {detail}")
        raise SystemExit(1)

    click.echo(f"Hold {display} once now — release when done (15s window).")
    deadline = _time.time() + 20
    st = {}
    while _time.time() < deadline:
        st = ((storage.read_app_state() or {}).get("ptt") or {}).get("selftest") or {}
        if st.get("nonce") == nonce and st.get("result"):
            break
        _time.sleep(0.25)
    if not (st.get("nonce") == nonce and st.get("result")):
        click.echo("✗ NO VERDICT — the app stopped publishing (restarted mid-check?); retry.")
        raise SystemExit(1)

    verdicts = {
        "pass": (
            "PASS",
            f"the combo fired — tap alive, {display} seen, dictation would start.",
        ),
        "modifiers_missing": (
            "FAIL",
            f"the tap saw the key but the modifiers never completed {display}. "
            "Hold the full combo as one press (modifiers first).",
        ),
        "no_event": (
            "FAIL",
            "no key event reached the tap — check System Settings → Privacy "
            "& Security → Input Monitoring (grant Trnscrb), then retry; "
            "`trnscrb doctor` checks the grant.",
        ),
    }
    verdict, detail = verdicts.get(st.get("result") or "", ("?", str(st)))
    mark = "✓" if verdict == "PASS" else "✗"
    click.echo(f"{mark} {verdict} — {detail}")
    raise SystemExit(0 if verdict == "PASS" else 1)
