"""Terminate trnscrb processes that an upgrade left behind.

`brew upgrade` deletes the old Cellar directory, but the processes running
from it — the menu bar app, the `trnscrb server` MCP children of agent
sessions — keep running on already-imported modules. They hold dictation
state, model caches and recorders the new version cannot see: a dictation
started through a stale process never reaches the current version's paste
step, which reads as "dictation did nothing" (the 2026-12-01 incident:
four 0.74.3 servers outlived the 0.75.0 upgrade and shadowed it).

Run this at app start, *before* the instance lock is acquired: a stale
menu bar app can still hold the lock. Every identified trnscrb process
that is not this install gets terminated, so after an upgrade only the
current version's processes survive.

The decision logic (`identify` / `plan_reap`) is pure — the process-table
read, the deleted-files probe and the kill are injectable — so the chaos
test drives it with synthetic tables and fakes.
"""

from __future__ import annotations

import dataclasses
import os
import re
import signal
import subprocess
from collections.abc import Callable, Sequence

from trnscrb.log import get_logger

_log = get_logger("trnscrb.process_reaper")

_KILLS_GRACE_SECS = 3.0


# argv[0] must look like one of these for a following /bin/trnscrb token to
# count as "python interpreter running the trnscrb script". macOS Homebrew
# python shows up as "Python" (capital, no digit) in `ps`.
def _is_python_interpreter(base: str) -> bool:
    return (
        base in {"python", "python3", "Python"}
        or re.fullmatch(r"python\d+(\.\d+)*", base, re.IGNORECASE) is not None
    )


_CELLAR_VERSION = re.compile(r"/Cellar/trnscrb/([^/]+)/")


@dataclasses.dataclass(frozen=True)
class TrnscrbProcess:
    """One row of the process table, as `ps` shows it."""

    pid: int
    command: str


@dataclasses.dataclass(frozen=True)
class Identification:
    """A command line that runs the trnscrb CLI."""

    exec_path: str
    kind: str | None  # "menu-bar" | "mcp-server" | "headless" | None (other CLI verb)
    version: str | None  # Cellar version embedded in the path, if any


@dataclasses.dataclass(frozen=True)
class ReapDecision:
    pid: int
    command: str
    reason: str  # "stale install <ver>" | "deleted install"


def identify(command: str) -> Identification | None:
    """Parse a `ps` command line; None when it does not run the trnscrb CLI.

    A line counts as trnscrb when its executable token is an absolute path
    ending in ``/bin/trnscrb`` — the venv bin the CLI runs from — either as
    argv[0] (direct exec) or as argv[1] when argv[0] is a python
    interpreter (the shebang form `ps` shows for a console script).

    Commands that merely *mention* trnscrb stay unidentifed: `grep
    trnscrb`, `vim .../bin/trnscrb`, `tail .../trnscrb.log`, `ls
    /opt/homebrew/Cellar/trnscrb`, `python ~/trnscrb/main.py` (a project
    directory, not the venv bin). A bare `trnscrb` (on PATH, no path) is
    likewise unidentifiable from the command line — the shell resolves it
    separately when it can.
    """
    tokens = command.split()
    if not tokens:
        return None
    idx = None
    if tokens[0].endswith("/bin/trnscrb"):
        idx = 0
    elif len(tokens) > 1 and tokens[1].endswith("/bin/trnscrb"):
        if _is_python_interpreter(tokens[0].rsplit("/", 1)[-1]):
            idx = 1
    if idx is None:
        return None
    exec_path = tokens[idx]
    sub = tokens[idx + 1] if idx + 1 < len(tokens) else None
    kind = {"start": "menu-bar", "server": "mcp-server", "watch": "headless"}.get(sub)
    m = _CELLAR_VERSION.search(exec_path)
    return Identification(exec_path=exec_path, kind=kind, version=m.group(1) if m else None)


def plan_reap(
    processes: Sequence[TrnscrbProcess],
    current_prefix: str,
    exclude: frozenset[int] = frozenset(),
    resolve: Callable[[str], str] = os.path.realpath,
    path_exists: Callable[[str], bool] = os.path.exists,
) -> list[ReapDecision]:
    """Every identified trnscrb process that is not this install.

    A process is reaped when its resolved executable path is outside
    ``current_prefix`` (the running install's venv). The resolve hook
    covers the symlink form: `/opt/homebrew/opt/trnscrb/...` resolves to
    the Cellar it points at, so a symlink-launched process is judged by
    the version it actually runs. ``path_exists`` only shapes the reason
    label — a resolved path that no longer exists means the install was
    deleted out from under the process.
    """
    prefix = resolve(str(current_prefix))
    decisions: list[ReapDecision] = []
    for proc in processes:
        if proc.pid in exclude:
            continue
        ident = identify(proc.command)
        if ident is None:
            continue
        real = resolve(ident.exec_path)
        if real == prefix or real.startswith(prefix + os.sep):
            continue
        if path_exists(real):
            reason = f"stale install {ident.version or 'unknown version'}"
        else:
            reason = "deleted install"
        decisions.append(ReapDecision(pid=proc.pid, command=proc.command, reason=reason))
    return decisions


def _list_process_table() -> list[TrnscrbProcess]:
    """Live process table from `ps`, pre-filtered to trnscrb candidates."""
    out = subprocess.run(
        ["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10
    )
    table: list[TrnscrbProcess] = []
    for line in out.stdout.splitlines():
        if "trnscrb" not in line.lower():
            continue
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        table.append(TrnscrbProcess(pid=int(parts[0]), command=parts[1]))
    return table


def _runs_deleted_files(pid: int) -> bool:
    """True when the process holds open files that no longer exist on disk.

    The signature of a process whose install was deleted out from under it.
    Catches the case the path check cannot: a process launched through the
    `opt/trnscrb` symlink whose argv now resolves to the *new* version,
    while it still runs the old one's deleted modules.
    """
    try:
        out = subprocess.run(
            ["lsof", "-p", str(pid), "-Fn"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return any(
        "trnscrb" in line and "(deleted)" in line
        for line in out.splitlines()
        if line.startswith("n/")
    )


def _kill(pid: int) -> str:
    """SIGTERM, then SIGKILL after the grace period. Returns the outcome."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return "gone"
    except OSError:
        return "term-failed"
    for _ in range(int(_KILLS_GRACE_SECS * 10)):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return "term"
        except OSError:
            return "term"
    try:
        os.kill(pid, signal.SIGKILL)
        return "kill"
    except ProcessLookupError:
        return "gone"
    except OSError:
        return "kill-failed"


def reap_stale(
    current_prefix: str | None = None,
    exclude: frozenset[int] | None = None,
    list_processes: Callable[[], list[TrnscrbProcess]] | None = None,
    lsof_deleted: Callable[[int], bool] | None = None,
    kill: Callable[[int], str] | None = None,
    resolve: Callable[[str], str] | None = None,
) -> list[str]:
    """Terminate every trnscrb process that is not this install.

    Never raises: a cleanup failure must not block app startup. Returns the
    log lines for what was reaped (empty list when nothing was stale).
    """
    prefix = str(current_prefix) if current_prefix is not None else _default_prefix()
    if exclude is None:
        exclude = frozenset({os.getpid(), os.getppid()})
    list_processes = list_processes or _list_process_table
    lsof_deleted = lsof_deleted or _runs_deleted_files
    kill = kill or _kill
    resolve = resolve or os.path.realpath

    try:
        table = list_processes()
    except Exception:
        _log.warning("stale process cleanup skipped: process table unreadable", exc_info=True)
        return []

    decisions = plan_reap(table, prefix, exclude=exclude, resolve=resolve)
    by_pid = {d.pid: d for d in decisions}
    # Second detector: identified trnscrb processes holding deleted files
    # (the symlink-launched stale case the path check cannot see).
    for proc in table:
        if proc.pid in by_pid or proc.pid in exclude:
            continue
        if identify(proc.command) is None:
            continue
        try:
            deleted = lsof_deleted(proc.pid)
        except Exception:
            deleted = False
        if deleted:
            by_pid[proc.pid] = ReapDecision(proc.pid, proc.command, "deleted install")

    if not by_pid:
        return []
    lines: list[str] = []
    for pid in sorted(by_pid):
        decision = by_pid[pid]
        outcome = kill(pid)
        line = f"reaped pid {pid} ({decision.reason}): {outcome} — {decision.command[:120]}"
        _log.info("stale process cleanup: %s", line)
        lines.append(line)
    return lines


def _default_prefix() -> str:
    from trnscrb.rollout import install_root

    return str(install_root())
