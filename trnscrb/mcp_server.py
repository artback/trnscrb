"""MCP server exposing trnscrb tools over MCP.

Runs as a stdio server — OpenCode starts it automatically via the trnscrb
entry under the mcp section of its opencode.json config.

Tools available to the assistant:
  start_recording        — begin audio capture
  stop_recording         — stop immediately, process in background
  recording_status       — check if recording / if processing is done
  start_dictation        — begin a mic-only dictation (message | brain-dump)
  stop_dictation         — stop a dictation; transcribe, save, copy to clipboard
  get_last_transcript    — get the transcript from the most recent stop
  get_current_transcript — live partial transcript during recording
  list_transcripts       — all saved meeting files
  get_transcript         — full text of one transcript
  get_calendar_context   — current/upcoming calendar event
  enrich_transcript      — post-call summary + action items via configured LLM
"""

import json
import threading
from datetime import datetime
from pathlib import Path

from mcp.server import MCPServer

import trnscrb
from trnscrb import (
    action_items,
    diarizer,
    dictation,
    glossary,
    search,
    # Imported for its load-time side effect, not called here: the server
    # preloads every heavy module at import so an upgrade that deletes the
    # install tree cannot break an in-flight conversation (tests/mcp_stale).
    settings,  # noqa: F401
    storage,
    transcriber,
)
from trnscrb import recorder as rec_module
from trnscrb import semantic_search as _semsearch
from trnscrb.calendar_integration import get_current_or_upcoming_event
from trnscrb.log import get_logger

_log = get_logger("trnscrb.mcp_server")

mcp = MCPServer("trnscrb", version=trnscrb.__version__)

# ── Shared state ──────────────────────────────────────────────────────────────
_recorder: rec_module.Recorder | None = None
_recording_started_at: datetime | None = None
_state_lock = threading.Lock()

# Preset of the active dictation ("message" | "brain-dump"), or None. Shares
# _recorder with meetings — the two never overlap.
_dictation_active: str | None = None
# Whether the active dictation should save a note (set by start_dictation's
# save_note param; defaults to True for backward compatibility).
_dictation_save_note: bool = True
# Events to stop the auto-stop watchdog and the dictation itself.
_dictation_stop_event: threading.Event | None = None
_dictation_watchdog_stop: threading.Event | None = None

# Background processing state
_processing = False  # True while transcription/diarization is running
_last_result: str | None = None  # last stop_recording outcome (path + preview)
_last_error: str | None = None  # last processing error if any


def _stale_notice() -> str:
    """A warning to prepend when this server's install has been replaced.

    An MCP server is a stdio child of its client, so it cannot usefully
    restart itself: exiting would drop the connection mid-conversation. What
    it can do is say so, because the alternative is what actually happened —
    an upgrade removed the tree torch is imported from and a recording
    finished with "No module named 'torch'", silently losing its speaker
    labels while every tool still reported success.
    """
    from trnscrb import rollout

    if not rollout.is_stale():
        return ""
    return (
        "⚠ trnscrb was upgraded since this server started, so parts of it are "
        "no longer loadable. Restart OpenCode to pick up the new version.\n\n"
    )


def _preload_for_recording() -> None:
    """Load transcription and diarization before they are needed.

    Both are imported lazily, at stop. An upgrade during the meeting deletes
    the tree they would come from, so loading now is what keeps a recording
    that captured perfectly from finishing without speaker labels.
    """
    from trnscrb.settings import read_hf_token

    try:
        transcriber.preload()
    except Exception as e:
        _log.debug("Transcription preload skipped: %s", e)
    try:
        if diarizer.preload(read_hf_token() or ""):
            _log.info("Diarization pipeline preloaded for this recording")
    except Exception as e:
        _log.debug("Diarization preload skipped: %s", e)


# ── Tools ─────────────────────────────────────────────────────────────────────


@mcp.tool()
def start_recording() -> str:
    """Start capturing audio for a meeting transcript."""
    global _recorder, _recording_started_at
    with _state_lock:
        if _recorder and _recorder.is_recording:
            return "Already recording."
        _recorder = rec_module.Recorder()
        _recorder.start()
        _recording_started_at = datetime.now()
    source = "system audio + mic" if _recorder.system_audio_active else "built-in mic"
    _log.info("start_recording: device=%s", source)
    threading.Thread(target=_preload_for_recording, daemon=True).start()
    return (
        _stale_notice()
        + f"Recording started at {_recording_started_at.strftime('%H:%M')} using {source}."
    )


def _watch_dictation_stop() -> None:
    """Wait for the auto-stop event, then finish the dictation."""
    if _dictation_stop_event is None:
        return
    _dictation_stop_event.wait()
    _finish_active_dictation("auto-stopped on silence")


def _finish_active_dictation(reason: str = "manual stop") -> str | None:
    """Run the dictation tail (stop recorder, transcribe, save/paste).

    Shared by the explicit stop_dictation tool and the auto-stop thread.
    Returns the user-facing result string, or None if no dictation was active.
    """
    global _recorder, _recording_started_at, _dictation_active, _dictation_save_note
    global _dictation_watchdog_stop

    with _state_lock:
        if not _dictation_active or not _recorder or not _recorder.is_recording:
            return None
        preset = _dictation_active
        save_note = _dictation_save_note
        started_at = _recording_started_at or datetime.now()
        recorder = _recorder
        _recorder = None
        _recording_started_at = None
        _dictation_active = None
        _dictation_save_note = True
        if _dictation_watchdog_stop is not None:
            _dictation_watchdog_stop.set()
            _dictation_watchdog_stop = None
    _log.info("dictation finishing (preset=%s, reason=%s)", preset, reason)
    audio_path = None
    try:
        audio_path = recorder.stop()
        if not audio_path:
            return "Dictation stopped but no audio was captured."
        result = dictation.finish(preset, started_at, audio_path, save_note=save_note)
    except Exception as e:
        _log.error("Dictation failed", exc_info=True)
        return f"Dictation failed: {e}"
    if result.get("error"):
        return f"Dictation failed: {result['error']}"
    path = result.get("path")
    plain = result.get("plain", "")
    if not plain and not path:
        return "Nothing was said."
    if not path:
        return "Done — no note saved" + (
            f" ({result.get('paste_detail', '')})" if result.get("paste_detail") else ""
        )
    lines = [f"Saved: {Path(path).name}"]
    if preset == "message":
        lines.append(
            "Copied to clipboard (verbatim)."
            if result.get("on_clipboard")
            else "Clipboard copy failed — see the saved note."
        )
    if plain:
        lines += ["", plain]
    return "\n".join(lines)


@mcp.tool()
def stop_recording(meeting_name: str = "") -> str:
    """
    Stop the recording immediately and kick off transcription in the background.
    Returns right away — use recording_status or get_last_transcript to get the result.

    Args:
        meeting_name: Optional name. Defaults to calendar event title or timestamp.
    """
    global _recorder, _recording_started_at, _processing, _last_result, _last_error
    with _state_lock:
        if not _recorder or not _recorder.is_recording:
            return "Not currently recording."
        started_at = _recording_started_at or datetime.now()
        audio_path = _recorder.stop()  # stops the stream, returns WAV path
        attribution_timeline = _recorder.attribution_timeline()
        _recorder = None

    if not audio_path:
        return "Recording stopped but no audio was captured."

    # Resolve name before background thread (calendar call is fast)
    if not meeting_name:
        evt = get_current_or_upcoming_event()
        meeting_name = evt["title"] if evt else f"meeting-{started_at.strftime('%H%M')}"

    _log.info("stop_recording: meeting=%s", meeting_name)

    with _state_lock:
        _processing = True
        _last_result = None
        _last_error = None

    thread = threading.Thread(
        target=_process_audio,
        args=(audio_path, started_at, meeting_name, attribution_timeline),
        daemon=True,
    )
    thread.start()

    duration_s = int((datetime.now() - started_at).total_seconds())
    return (
        f'Recording stopped. {duration_s}s of audio captured for "{meeting_name}".\n'
        f"Transcription is running in the background.\n"
        f"Ask me for `recording_status` to check progress, or `get_last_transcript` once done."
    )


@mcp.tool()
def start_dictation(preset: str = "message", save_note: bool = True) -> str:
    """
    Start a mic-only dictation for a short voice note.

    Captures only the microphone — no system audio, no diarization, no
    enrichment. The transcript keeps your exact phrasing (filler words
    included). Refuses while any recording (meeting or dictation) is running.
    Auto-stops on silence (honoring the ``dictation_auto_stop`` setting).

    Args:
        preset: "message" — verbatim text goes to the clipboard on stop, plus a
                saved note; "brain-dump" — saved note only, can be drafted
                later. Defaults to "message".
        save_note: when True (default) a note file is written on stop; when
                   False nothing is saved — the text only reaches the clipboard.
    """
    global _recorder, _recording_started_at, _dictation_active, _dictation_save_note
    global _dictation_stop_event, _dictation_watchdog_stop

    if preset not in dictation.PRESETS:
        return f"Unknown preset '{preset}'. Use one of: {', '.join(dictation.PRESETS)}."
    with _state_lock:
        if _recorder and _recorder.is_recording:
            return "A recording is already in progress. Stop it first."
        if dictation.meeting_in_progress():
            return "A meeting is recording in the menu bar app. Stop the meeting first."
        _recorder = rec_module.Recorder(system_audio=False)
        _recorder.start()
        _recording_started_at = datetime.now()
        _dictation_active = preset
        _dictation_save_note = save_note
    _log.info("start_dictation: preset=%s, save_note=%s", preset, save_note)
    # Start auto-stop watchdog (honors dictation_auto_stop setting).
    _dictation_stop_event = threading.Event()
    _dictation_watchdog_stop = dictation._start_dictation_watchdog(_recorder, _dictation_stop_event)
    threading.Thread(
        target=_watch_dictation_stop,
        daemon=True,
        name="mcp-dictation-watcher",
    ).start()
    return (
        _stale_notice() + f"{dictation.preset_label(preset)} dictation started — "
        f"{'saves a note' if save_note else 'no note saved'}; "
        "speak into the mic, then call stop_dictation."
    )


@mcp.tool()
def stop_dictation() -> str:
    """
    Stop the dictation; transcribe, save the note, and copy a message to the
    clipboard.

    Blocks until transcription completes, so the returned text is the final
    verbatim dictation. A "message" preset copies the text to the clipboard
    (pbcopy) as well as saving a note.
    """
    result = _finish_active_dictation("manual stop")
    return result or "No dictation is in progress."


@mcp.tool()
def recording_status() -> str:
    """Check whether a recording is active or background transcription is in progress."""
    with _state_lock:
        is_recording = bool(_recorder and _recorder.is_recording)
        started_at = _recording_started_at

    if is_recording and started_at:
        elapsed = int((datetime.now() - started_at).total_seconds())
        m, s = divmod(elapsed, 60)
        return _stale_notice() + f"Recording in progress — {m}m {s}s elapsed."

    with _state_lock:
        processing = _processing
        last_error = _last_error
        last_result = _last_result

    if processing:
        return "Transcription in progress — processing audio, please wait."

    if last_error:
        return f"Last transcription failed: {last_error}"

    if last_result:
        return "Transcription complete. Use get_last_transcript to read it."

    return "Idle — no active recording or pending transcription."


@mcp.tool()
def get_last_transcript() -> str:
    """Return the transcript from the most recently completed recording."""
    with _state_lock:
        processing = _processing
        last_error = _last_error
        last_result = _last_result
    if processing:
        return "Still transcribing — check back in a moment."
    if last_error:
        return f"Transcription failed: {last_error}"
    if last_result:
        return last_result
    return "No transcript available yet. Start and stop a recording first."


@mcp.tool()
def get_current_transcript() -> str:
    """Return whatever has been transcribed so far during an active recording (not yet available — live transcription coming soon)."""
    with _state_lock:
        is_recording = bool(_recorder and _recorder.is_recording)
    if not is_recording:
        return "Not currently recording."
    return "Recording in progress. Live transcript is not yet available — stop the recording to get the full transcript."


@mcp.tool()
def list_transcripts() -> str:
    """List all saved meeting transcripts (most recent first)."""
    transcripts = storage.list_transcripts()
    if not transcripts:
        return "No transcripts found in ~/meeting-notes/"
    lines = [f"{t['id']}  ({t['modified'][:16]})" for t in transcripts[:30]]
    return "\n".join(lines)


@mcp.tool()
def get_transcript(transcript_id: str) -> str:
    """
    Return the full text of a saved transcript.

    Args:
        transcript_id: The filename stem (e.g. 2024-01-15_14-30_standup).
    """
    text = storage.read_transcript(transcript_id)
    if text is None:
        return f"Transcript '{transcript_id}' not found."
    return text


@mcp.tool()
def get_calendar_context() -> str:
    """Return the current or next upcoming calendar event for meeting context."""
    evt = get_current_or_upcoming_event()
    if not evt:
        return "No current or upcoming calendar events found."
    return json.dumps(evt, indent=2)


@mcp.tool()
def get_weekly_transcripts(week: str = "") -> str:
    """
    Get all transcripts for a given week, concatenated and ready for summarization.
    Returns the meeting name and full text for each transcript in the week.

    Args:
        week: ISO week (e.g. '2026-W13'). Defaults to the current week.
    """
    from datetime import date, timedelta

    if week:
        try:
            year, w = week.split("-W")
            monday = date.fromisocalendar(int(year), int(w), 1)
        except (ValueError, TypeError):  # fmt: skip
            return f"Invalid week format: '{week}'. Use YYYY-WNN (e.g. 2026-W13)."
    else:
        today = date.today()
        monday = today - timedelta(days=today.weekday())

    friday = monday + timedelta(days=4)
    files = sorted(storage.NOTES_DIR.glob("*.txt"))
    parts = []
    for f in files:
        if f.name.startswith("weekly-") or f.name.startswith("annual-"):
            continue
        try:
            file_date = date.fromisoformat(f.name[:10])
        except ValueError:
            continue
        if monday <= file_date <= friday:
            text = f.read_text(encoding="utf-8").strip()
            parts.append(f"--- {f.name} ---\n{text}")

    if not parts:
        week_label = monday.strftime("%G-W%V")
        return f"No transcripts found for {week_label} ({monday} to {friday})."

    header = (
        f"Week: {monday.strftime('%G-W%V')} ({monday} to {friday})\nTranscripts: {len(parts)}\n\n"
    )
    return header + "\n\n".join(parts)


@mcp.tool()
def get_weekly_summaries(year: str = "") -> str:
    """
    Get all saved weekly summaries for a given year.
    Use this as input when generating an annual summary.

    Args:
        year: Year (e.g. '2026'). Defaults to current year.
    """
    from datetime import date

    target_year = year or str(date.today().year)
    files = sorted(storage.NOTES_DIR.glob(f"weekly-{target_year}-W*.txt"))
    if not files:
        return f"No weekly summaries found for {target_year}."

    parts = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        parts.append(f"{'=' * 40}\n{f.stem}\n{'=' * 40}\n{text}")

    return f"Year: {target_year}\nWeekly summaries: {len(files)}\n\n" + "\n\n".join(parts)


@mcp.tool()
def search_transcripts(
    query: str, since: str = "", until: str = "", speaker: str = "", path: str = ""
) -> str:
    """
    Search all saved transcripts by keyword and by meaning, fused into one
    ranked list (reciprocal rank fusion). Each match carries a citation —
    file, line range, and timestamp when the lines carry one — so a result
    can be opened at the right place with get_transcript.

    Args:
        query: The search term (literal, case-insensitive) or a
               natural-language question.
        since: Only transcripts on or after this date (YYYY-MM-DD).
        until: Only transcripts on or before this date (YYYY-MM-DD).
        speaker: Only matches spoken by this person — a name substring.
        path: Only transcripts under this subfolder of ~/meeting-notes/.
    """
    try:
        result = search.hybrid(query, since=since, until=until, speaker=speaker, path=path)
    except ValueError as e:
        return str(e)

    if result.files_searched == 0:
        scope = f" under '{path}'" if path else ""
        return f"No transcripts found in ~/meeting-notes{scope}."
    if not result.results:
        return f"No matches for '{query}'."

    note = (
        "note: vector search unavailable — keyword results only.\n\n"
        if not result.vector_available
        else ""
    )
    by_file: dict[str, list] = {}
    for hit in result.results:
        by_file.setdefault(hit.name, []).append(hit)
    blocks = []
    for name, hits in list(by_file.items())[:10]:
        matches = [f"{h.citation}\n{h.text}" for h in hits]
        blocks.append(f"## {name}\n" + "\n---\n".join(matches))
    return note + "\n\n".join(blocks)


@mcp.tool()
def enrich_transcript(transcript_id: str) -> str:
    """
    Run an LLM pass on a saved transcript to produce a summary,
    action items, and inferred speaker names.

    Args:
        transcript_id: The filename stem of the transcript to enrich.
    """
    text = storage.read_transcript(transcript_id)
    if text is None:
        return f"Transcript '{transcript_id}' not found."

    from trnscrb.enricher import (
        enrich_transcript as _enrich,
    )
    from trnscrb.enricher import (
        get_active_provider_config,
        provider_label,
    )

    provider, profile = get_active_provider_config()
    evt = get_current_or_upcoming_event()
    try:
        result = _enrich(text, calendar_event=evt)
    except Exception as e:
        model_name = str(profile.get("model") or "<not selected>")
        return f"Enrichment failed ({provider_label(provider)} / {model_name}): {e}"

    path = storage.NOTES_DIR / f"{transcript_id}.txt"
    if path.exists():
        updated = result["enriched_transcript"] + "\n\n" + "=" * 60 + "\n\n" + result["enrichment"]
        storage.save_transcript(path, updated)

    return result["enrichment"]


@mcp.tool()
def list_glossary() -> str:
    """
    Show the custom work vocabulary the transcriber applies to every meeting.

    Each entry is a canonical term plus any aliases (common mis-hearings that
    get rewritten to it).
    """
    entries = glossary.load()
    if not entries:
        return (
            "The glossary is empty. Add terms with add_glossary_terms or add_glossary_correction."
        )
    lines = []
    for entry in entries:
        aliases = ", ".join(entry["aliases"])
        lines.append(f"{entry['term']}" + (f"  (aliases: {aliases})" if aliases else ""))
    return "\n".join(lines)


@mcp.tool()
def add_glossary_terms(terms: list[str]) -> str:
    """
    Add canonical terms to the work glossary so transcripts spell them right.

    Use this for product names, project names, acronyms, and jargon
    (e.g. ["Hivenet", "Kubernetes", "pyannote"]). For a specific mis-hearing,
    use add_glossary_correction instead.

    Args:
        terms: Correctly-spelled terms to add.
    """
    if not terms:
        return "No terms given."
    updated = glossary.add_terms(list(terms))
    return f"Glossary now has {len(updated)} term(s). Added: {', '.join(terms)}"


@mcp.tool()
def add_glossary_correction(misheard: str, correct: str) -> str:
    """
    Teach the transcriber that a mis-heard phrase should become a term.

    Use this when you see the recogniser consistently mangle a term — e.g.
    misheard="high vnet", correct="Hivenet". The correction is applied to every
    future transcript (and the term is added if new).

    Args:
        misheard: The wrong text as it appears in transcripts.
        correct: The canonical term it should be rewritten to.
    """
    misheard = str(misheard).strip()
    correct = str(correct).strip()
    if not misheard or not correct:
        return "Both 'misheard' and 'correct' are required."
    glossary.add_terms([{"term": correct, "aliases": [misheard]}])
    return f'Will rewrite "{misheard}" → "{correct}" in future transcripts.'


@mcp.tool()
def remove_glossary_term(term: str) -> str:
    """
    Remove a term (and its aliases) from the glossary.

    Args:
        term: The canonical term to remove (case-insensitive).
    """
    removed = glossary.remove_term(term)
    return f"Removed '{term}'." if removed else f"'{term}' was not in the glossary."


@mcp.tool()
def suggest_glossary_terms() -> str:
    """
    Propose candidate glossary terms found in recent transcripts.

    Scans the latest transcripts for recurring capitalised words and acronyms
    that aren't already in the glossary — likely domain jargon. Review the list
    and add the real terms with add_glossary_terms.
    """
    suggestions = glossary.suggest_from_transcripts()
    if not suggestions:
        return "No new candidate terms found in recent transcripts."
    lines = [f"{s['candidate']}  (seen {s['count']}×)" for s in suggestions]
    return "Candidate terms (add the real ones with add_glossary_terms):\n" + "\n".join(lines)


@mcp.tool()
def semantic_search(query: str, limit: int = 8) -> str:
    """
    Search all meeting transcripts by meaning, not just keywords.

    Answers questions like "what did we decide about the cloud POC?" even when
    the transcript uses different words. Runs entirely on-device. Returns the
    most relevant passages with their transcript, date, and timestamp.

    Args:
        query: What to look for, in natural language.
        limit: Max passages to return (default 8).
    """
    if not _semsearch.available():
        return (
            "Semantic search needs the `sentence-transformers` package, which "
            "isn't installed. Falling back — use search_transcripts for keyword search."
        )
    hits = _semsearch.search(query, k=max(1, min(limit, 25)))
    if not hits:
        return "No relevant passages found."
    lines = []
    for h in hits:
        loc = (
            f"{h['transcript_id']} @ {h['timestamp']}" if h.get("timestamp") else h["transcript_id"]
        )
        lines.append(f"[{h['score']:.2f}] {loc}\n    {h['text']}")
    return "\n\n".join(lines)


@mcp.tool()
def list_action_items(status: str = "open") -> str:
    """
    List the user's tracked action items across all meetings.

    These are the user's *own* commitments (tasks assigned to other people are
    not tracked). Each line shows the item, owner, source meeting, any linked
    Jira keys / GitHub URLs, and a short id for resolve_action_item /
    link_action_item.

    Args:
        status: "open" (default), "done", or "all".
    """
    action_items.sync_from_obsidian()
    items = action_items.load()
    if status != "all":
        items = [i for i in items if i.get("status") == status]
    if not items:
        return f"No {status} action items."
    lines = []
    for i in items:
        refs = ""
        if i.get("jira"):
            refs += f"  jira={','.join(i['jira'])}"
        if i.get("github"):
            refs += f"  github={','.join(i['github'])}"
        mark = "x" if i.get("status") == "done" else " "
        lines.append(
            f"[{mark}] ({i['id']}) {i['text']}  — {i.get('owner', 'Me')}"
            f", from {i.get('meeting_title', '?')}{refs}"
        )
    return "\n".join(lines)


@mcp.tool()
def resolve_action_item(item_id: str, reason: str = "") -> str:
    """
    Mark one of the user's action items done (e.g. after its Jira ticket closed).

    Args:
        item_id: The short id from list_action_items.
        reason: Optional note on how it was resolved.
    """
    return (
        f"Resolved {item_id}."
        if action_items.resolve(item_id, reason)
        else f"No open action item with id {item_id}."
    )


@mcp.tool()
def link_action_item(item_id: str, jira: str = "", github: str = "") -> str:
    """
    Attach a Jira key or GitHub URL to an action item (call after you create one).

    Args:
        item_id: The short id from list_action_items.
        jira: A Jira issue key, e.g. "PROJ-123".
        github: A GitHub issue/PR URL.
    """
    if not jira and not github:
        return "Provide a jira key or a github url."
    ok = action_items.link(item_id, jira=jira, github=github)
    return f"Linked {item_id}." if ok else f"No action item with id {item_id}."


@mcp.tool()
def add_action_item(text: str, owner: str = "Me") -> str:
    """
    Add an action item to the user's tracked list.

    Args:
        text: The task.
        owner: Defaults to "Me".
    """
    record = action_items.add(text, owner)
    return f"Added ({record['id']})." if record else "Already tracked (or empty)."


# ── Dictation MCP tools ─────────────────────────────────────────────────────


@mcp.tool()
def dictation_list(meeting: str = "") -> str:
    """List saved dictation notes (message / brain-dump), optionally filtered.

    Dictation notes are the short voice-captured notes saved under
    ~/meeting-notes/message-<HHMM>.txt and ~/meeting-notes/brain-dump-<HHMM>.txt.

    Args:
        meeting: If provided, only return notes that were saved during a
                 meeting with this name (case-insensitive).
    """
    from trnscrb import storage

    notes = storage.list_transcripts()
    dictation_ids = [
        n for n in notes if n["id"].startswith("message-") or n["id"].startswith("brain-dump")
    ]
    if not dictation_ids:
        return "No dictation notes found."

    # Optionally filter to a specific meeting.
    if meeting:
        meeting = meeting.lower()
        filtered = []
        for entry in dictation_ids:
            path = Path(entry["path"])
            if str(meeting) in path.parent.name.lower():
                filtered.append(entry)
        dictation_ids = filtered
        if not dictation_ids:
            return f"No dictation notes found for meeting '{meeting}'."

    lines = []
    for entry in sorted(dictation_ids, key=lambda e: e.get("modified", ""), reverse=True):
        lines.append(f"{entry['id']}  ({entry.get('modified', '?')[:16]})")
    return "\n".join(lines)


@mcp.tool()
def dictation_draft(transcript_id: str = "") -> str:
    """Run the LLM draft pass on a saved dictation note.

    Cleans up a brain-dump note into a polished version, or rewrites a
    verbatim message. Returns the draft text directly.

    Args:
        transcript_id: The filename stem of the dictation note to draft.
    """
    from trnscrb import dictation as d
    from trnscrb.enricher import (
        draft_dictation,
        get_active_provider_config,
        provider_label,
    )

    if not transcript_id:
        return "Provide a transcript id."

    path = d.resolve_note(transcript_id)
    if path is None:
        return f"No dictation note matching '{transcript_id}' found."

    note_text = path.read_text(encoding="utf-8")
    body = d.note_body(note_text)
    if not body:
        return f"'{path.name}' has no spoken content."

    provider, profile = get_active_provider_config()
    model_name = str(profile.get("model") or "<not selected>")
    try:
        result = draft_dictation(body)
    except Exception as e:
        return f"Draft failed ({provider_label(provider)} / {model_name}): {e}"

    return result["draft"]


@mcp.tool()
def dictation_draft_all() -> str:
    """Run the LLM draft pass on every saved dictation note.

    Saves each draft next to the original as ``<stem>-draft.txt``.
    """
    from trnscrb import dictation as d
    from trnscrb import storage
    from trnscrb.enricher import draft_dictation

    notes = storage.list_transcripts()
    dictation_notes = [
        n for n in notes if n["id"].startswith("message-") or n["id"].startswith("brain-dump")
    ]
    if not dictation_notes:
        return "No dictation notes found."

    results = []
    for entry in dictation_notes:
        note_path = Path(entry["path"])
        try:
            note_text = note_path.read_text(encoding="utf-8")
            body = d.note_body(note_text)
            if not body:
                results.append(f"  ⏭ {note_path.name} (no spoken content)")
                continue
            draft = draft_dictation(body)
            draft_path = note_path.parent / (note_path.stem + "-draft.txt")
            draft_path.write_text(draft["draft"], encoding="utf-8")
            results.append(f"  ✓ {note_path.name} → {draft_path.name}")
        except Exception as e:
            results.append(f"  ✗ {note_path.name}: {e}")
    return "\n".join(results)


# ── Background processing ─────────────────────────────────────────────────────


def _process_audio(
    audio_path: Path,
    started_at: datetime,
    meeting_name: str,
    attribution_timeline=None,
) -> None:
    global _processing, _last_result, _last_error
    try:
        try:
            size = audio_path.stat().st_size
        except FileNotFoundError:
            raise RuntimeError(f"Audio file missing: {audio_path}")
        if size == 0:
            raise RuntimeError(f"Audio file is empty: {audio_path}")

        _log.info("Transcription starting: %s", meeting_name)
        segments = transcriber.transcribe(audio_path)

        from trnscrb.settings import read_hf_token

        hf_token = read_hf_token()
        if hf_token and segments:
            try:
                diar = diarizer.diarize(audio_path, hf_token)
                segments = diarizer.merge(segments, diar)
            except Exception:
                _log.warning("Diarization skipped", exc_info=True)
                pass

        if attribution_timeline is not None and segments:
            from trnscrb import attribution

            attribution.label_segments(segments, attribution_timeline)

        audio_path.unlink(missing_ok=True)

        transcript_text = storage.format_transcript(segments, started_at, meeting_name)
        path = storage.get_transcript_path(meeting_name, started_at)
        storage.save_transcript(path, transcript_text)

        _log.info("Transcription complete: %s -> %s", meeting_name, path.name)
        preview = transcript_text[:800] + ("…" if len(transcript_text) > 800 else "")
        with _state_lock:
            _last_result = f"Saved: {path.name}\n\n{preview}"
    except Exception as e:
        _log.error("Transcription failed for %s: %s", meeting_name, e)
        saved = storage.preserve_audio(audio_path, meeting_name, started_at)
        with _state_lock:
            _last_error = str(e) + (f" (audio preserved at {saved})" if saved else "")
    finally:
        with _state_lock:
            _processing = False


# ── Helpers ───────────────────────────────────────────────────────────────────


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
