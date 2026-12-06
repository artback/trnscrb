"""Chaos tests for the stale-process reaper (trnscrb/process_reaper.py).

The bug this guards against: `brew upgrade` deletes the old Cellar, but
processes running from it — MCP `trnscrb server` children of agent sessions,
the menu bar app — keep running on already-imported modules. A dictation
started through a stale process never reaches the current version's paste
step, which reads as "dictation did nothing" (the 2026-12-01 incident: four
0.74.3 servers outlived the 0.75.0 upgrade and shadowed it for hours).

Layers, cheapest first:
  1. `identify` — command-line parsing, driven by template chaos and
     random garbage.
  2. `plan_reap` — the decision, driven by 500 seeded synthetic process
     tables with an injectable path resolver / existence probe.
  3. `reap_stale` — the shell, driven with a fake process table, fake
     lsof and fake killer; the real ps/kill path is exercised only by the
     opt-in live test (TRNSCRB_LIVE_CHAOS=1).

Invariants checked on every chaos iteration:
  I1  a process from the current install is never reaped
  I2  a non-trnscrb process is never reaped — including commands that
      merely *mention* trnscrb (grep, vim, tail, ls, the app bundle)
  I3  every stale trnscrb process is reaped (other version, or deleted
      install, or holding deleted files)
  I4  an excluded pid (self, parent) is never reaped, even when stale
  I5  the plan is idempotent: a second pass over the survivors reaps nothing
"""

import os
import random
import subprocess
import sys
import threading
import time

import pytest

from trnscrb.process_reaper import (
    TrnscrbProcess,
    identify,
    plan_reap,
    reap_stale,
)

# ── helpers ──────────────────────────────────────────────────────────────────


def _venv_prefix(version: str) -> str:
    return f"/opt/homebrew/Cellar/trnscrb/{version}/libexec/venv"


def _exec(version: str) -> str:
    return f"{_venv_prefix(version)}/bin/trnscrb"


def _interp(version: str) -> str:
    return f"{_venv_prefix(version)}/bin/python"


# The interpreter form `ps` actually shows for the installed app: the
# Homebrew Python.framework binary (capital "Python", no digit in the name).
_FRAMEWORK_PYTHON = (
    "/opt/homebrew/Cellar/python@3.12/3.12.16/Frameworks/Python.framework"
    "/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
)


_SYMLINK_BIN = "/opt/homebrew/opt/trnscrb/libexec/venv/bin/trnscrb"

# Command lines that must NEVER be identified as trnscrb, even though they
# mention it (or a trnscrb path) in various positions.
MENTIONING_TEMPLATES = [
    "grep trnscrb /var/log/system.log",
    "grep -rn trnscrb /Users/u/Code",
    f"vim {_exec('0.74.3')}",
    f"tail -f {_exec('0.75.0')}",
    "tail -f /Users/u/Library/Logs/trnscrb.log",
    "ls /opt/homebrew/Cellar/trnscrb",
    "ps aux | grep trnscrb",
    "bash -c 'echo trnscrb'",
    "bash -c exec /bin/trnscrb",
    "open /Applications/Trnscrb.app",
    "/Applications/Trnscrb.app/Contents/MacOS/Trnscrb",
    "python /Users/u/trnscrb/main.py",
    "python3 /Users/u/Code/trnscrb-selfheal/run.py",
    "trnscrb start",  # bare PATH form — no path to identify from
    "trnscrb",
]


def _positive_templates(version: str) -> list[str]:
    # The framework-python form is what `ps` shows for the installed app
    # (argv[0] = Python.framework binary, capital P, no digit).
    return [
        f"{_FRAMEWORK_PYTHON} {_exec(version)} start",
        f"{_FRAMEWORK_PYTHON} {_exec(version)} server",
        f"{_FRAMEWORK_PYTHON} {_exec(version)} watch",
        f"{_interp(version)} {_exec(version)} start",
        f"{_interp(version)} {_exec(version)} --version",
        f"{_exec(version)} start",
        f"{_exec(version)} server",
        f"{_exec(version)}",
    ]


# ── layer 1: identify ────────────────────────────────────────────────────────


@pytest.mark.parametrize("command", MENTIONING_TEMPLATES)
def test_identify_never_matches_mentioning_commands(command: str) -> None:
    assert identify(command) is None, command


@pytest.mark.parametrize("version", ["0.74.3", "0.75.0", "0.0.0.dev0"])
def test_identify_matches_every_trnscrb_shape(version: str) -> None:
    for command in _positive_templates(version):
        ident = identify(command)
        assert ident is not None, command
        assert ident.exec_path == _exec(version)
        assert ident.version == version
    assert identify(f"{_SYMLINK_BIN} start").exec_path == _SYMLINK_BIN
    assert identify(f"{_SYMLINK_BIN} start").version is None


def test_identify_kinds() -> None:
    assert identify(f"{_exec('0.75.0')} start").kind == "menu-bar"
    assert identify(f"{_exec('0.75.0')} server").kind == "mcp-server"
    assert identify(f"{_exec('0.75.0')} watch").kind == "headless"
    assert identify(f"{_exec('0.75.0')} --version").kind is None


def test_identify_random_garbage_never_matches() -> None:
    words = ["alpha", "beta", "-x", "--flag", "123", "/usr/bin/ls", "foo/bar/baz"]
    rng = random.Random(99)
    for _ in range(500):
        command = " ".join(rng.sample(words, rng.randint(1, 6)))
        assert identify(command) is None, command


# ── layer 2: plan_reap chaos ─────────────────────────────────────────────────


def _scenario(rng: random.Random) -> dict:
    """One random world: a current install, a process table, an exclusion."""
    current = rng.choice(["0.75.0", "0.76.1", "0.0.0.dev0"])
    prefix = _venv_prefix(current)
    stale_versions = [v for v in ["0.74.3", "0.75.0", "0.76.1"] if v != current]

    # Where the opt/trnscrb symlink points: the current install (healthy),
    # another install on disk (stale), or nowhere (deleted).
    symlink_target = rng.choice([prefix, _venv_prefix(rng.choice(stale_versions)), None])

    procs: list[tuple[TrnscrbProcess, str]] = []  # (proc, expected bucket)
    pids = set()

    def new_pid() -> int:
        pid = rng.randint(1, 99999)
        while pid in pids:
            pid = rng.randint(1, 99999)
        pids.add(pid)
        return pid

    def add(command: str, bucket: str) -> int:
        pid = new_pid()
        procs.append((TrnscrbProcess(pid=pid, command=command), bucket))
        return pid

    n_current = rng.randint(0, 3)
    for _ in range(n_current):
        # The symlink-argv shape counts as current only when the symlink
        # resolves to the current install.
        if rng.random() < 0.3 and symlink_target == prefix:
            add(f"{_SYMLINK_BIN} start", "current")
        else:
            add(rng.choice(_positive_templates(current)), "current")
    n_stale = rng.randint(0, 4)
    for _ in range(n_stale):
        if rng.random() < 0.3 and symlink_target is not None and symlink_target != prefix:
            add(f"{_SYMLINK_BIN} start", "stale")
        else:
            v = rng.choice(stale_versions)
            command = rng.choice(_positive_templates(v))
            add(command, "deleted" if rng.random() < 0.5 else "stale")
    n_unrelated = rng.randint(1, 5)
    for _ in range(n_unrelated):
        add(rng.choice(MENTIONING_TEMPLATES), "unrelated")

    resolve_map: dict[str, str] = {}
    if symlink_target is not None:
        resolve_map[_SYMLINK_BIN] = f"{symlink_target}/bin/trnscrb"

    # Which paths exist on disk: everything except the "deleted" bucket's.
    existing: set[str] = set()
    for proc, bucket in procs:
        ident = identify(proc.command)
        if ident is None:
            continue
        target = resolve_map.get(ident.exec_path, ident.exec_path)
        if bucket != "deleted":
            existing.add(target)

    excluded: set[int] = set()
    if procs and rng.random() < 0.5:
        excluded.add(rng.choice(procs)[0].pid)

    return {
        "prefix": prefix,
        "procs": procs,
        "resolve_map": resolve_map,
        "existing": existing,
        "excluded": excluded,
    }


def _make_resolve(resolve_map: dict[str, str]):
    def resolve(path: str) -> str:
        return resolve_map.get(path, path)

    return resolve


def test_plan_reap_chaos() -> None:
    rng = random.Random(20261201)
    for i in range(500):
        s = _scenario(rng)
        prefix = s["prefix"]
        table = [p for p, _ in s["procs"]]
        plan = plan_reap(
            table,
            prefix,
            exclude=frozenset(s["excluded"]),
            resolve=_make_resolve(s["resolve_map"]),
            path_exists=lambda p: p in s["existing"],
        )
        reaped = {d.pid for d in plan}
        by_pid = {p.pid: (p, b) for p, b in s["procs"]}

        for pid, (proc, bucket) in by_pid.items():
            if pid in s["excluded"]:
                # I4 — excluded pids survive even when stale.
                assert pid not in reaped, (i, proc.command, bucket)
            elif bucket in ("current", "unrelated"):
                # I1 + I2 — current installs and non-trnscrb survive.
                assert pid not in reaped, (i, proc.command, bucket)
            else:
                # I3 — every stale process is reaped.
                assert pid in reaped, (i, proc.command, bucket)

        # I5 — idempotency: a second pass over the survivors reaps nothing.
        survivors = [p for p in table if p.pid not in reaped]
        assert (
            plan_reap(
                survivors,
                prefix,
                exclude=frozenset(s["excluded"]),
                resolve=_make_resolve(s["resolve_map"]),
                path_exists=lambda p: p in s["existing"],
            )
            == []
        ), (i, "idempotency violated")


def test_plan_reap_reason_labels() -> None:
    current = _venv_prefix("0.75.0")
    stale_on_disk = _venv_prefix("0.74.3")
    table = [
        TrnscrbProcess(1, f"{_interp('0.74.3')} {_exec('0.74.3')} server"),
        TrnscrbProcess(2, f"{_interp('0.74.2')} {_exec('0.74.2')} server"),
    ]
    plan = plan_reap(
        table,
        current,
        path_exists=lambda p: p.startswith(stale_on_disk),
    )
    reasons = {d.pid: d.reason for d in plan}
    assert "stale install 0.74.3" in reasons[1]
    assert "deleted install" in reasons[2]


# ── incident replay ──────────────────────────────────────────────────────────


def test_incident_replay_2026_12_01() -> None:
    """The exact 2026-12-01 process table: four stale 0.74.3 MCP servers
    (Cellar deleted), the 0.75.0 menu bar app, one current 0.75.0 MCP
    server, plus an unrelated `grep` that must survive."""
    cellar_743 = _venv_prefix("0.74.3")
    current = _venv_prefix("0.75.0")
    stale = [
        TrnscrbProcess(97226, f"{_FRAMEWORK_PYTHON} {cellar_743}/bin/trnscrb server"),
        TrnscrbProcess(97233, f"{_FRAMEWORK_PYTHON} {cellar_743}/bin/trnscrb server"),
        TrnscrbProcess(97238, f"{_FRAMEWORK_PYTHON} {cellar_743}/bin/trnscrb server"),
        TrnscrbProcess(97246, f"{_FRAMEWORK_PYTHON} {cellar_743}/bin/trnscrb server"),
    ]
    healthy = [
        TrnscrbProcess(
            48797,
            f"{_FRAMEWORK_PYTHON} /opt/homebrew/opt/trnscrb/libexec/venv/bin/trnscrb start",
        ),
        TrnscrbProcess(74693, f"{_FRAMEWORK_PYTHON} {_exec('0.75.0')} server"),
    ]
    bystander = TrnscrbProcess(11111, "grep trnscrb /var/log/system.log")
    table = stale + healthy + [bystander]
    plan = plan_reap(
        table,
        current,
        resolve=_make_resolve(
            {"/opt/homebrew/opt/trnscrb/libexec/venv/bin/trnscrb": f"{current}/bin/trnscrb"}
        ),
        path_exists=lambda p: p.startswith(current),
    )
    assert {d.pid for d in plan} == {97226, 97233, 97238, 97246}
    assert all("deleted install" in d.reason for d in plan)


# ── layer 3: reap_stale shell chaos ──────────────────────────────────────────


def _shell_world(rng: random.Random) -> dict:
    """A world for the shell: fake table, fake lsof, fake killer."""
    current = _venv_prefix("0.75.0")
    killed: list[int] = []

    def kill(pid: int) -> str:
        killed.append(pid)
        return "term"

    procs = [
        TrnscrbProcess(100, f"{_FRAMEWORK_PYTHON} {_exec('0.75.0')} start"),
        TrnscrbProcess(200, f"{_FRAMEWORK_PYTHON} {_exec('0.74.3')} server"),
        TrnscrbProcess(300, "vim " + _exec("0.74.3")),
        TrnscrbProcess(400, f"{_SYMLINK_BIN} server"),  # resolves to current by default
        TrnscrbProcess(500, "tail -f /Users/u/Library/Logs/trnscrb.log"),
    ]
    # The lsof probe flags pid 400: it holds deleted trnscrb files, i.e. it
    # is the symlink-launched stale process the path check cannot see.
    lsof_true = {400} if rng.random() < 0.8 else set()
    return {
        "current": current,
        "procs": procs,
        "kill": kill,
        "killed": killed,
        "lsof": lambda pid: pid in lsof_true,
        "lsof_true": lsof_true,
    }


def test_shell_chaos() -> None:
    rng = random.Random(424242)
    for i in range(200):
        w = _shell_world(rng)
        self_pid = 999
        # Deterministic resolve: the symlink points at the current install,
        # so pid 400 is "current by path" and only the lsof probe can catch it.
        resolve = _make_resolve({_SYMLINK_BIN: f"{w['current']}/bin/trnscrb"})
        reap_stale(
            current_prefix=w["current"],
            exclude=frozenset({self_pid}),
            list_processes=lambda: w["procs"],
            lsof_deleted=w["lsof"],
            kill=w["kill"],
            resolve=resolve,
        )
        # I3 — the path-stale server (200) and, when lsof flags it, the
        # symlink-stale one (400) are killed.
        expected = {200} | w["lsof_true"]
        assert set(w["killed"]) == expected, (i, w["killed"], expected)
        # I1/I2 — current app (100), the vim editor (300), the tail (500) survive.
        assert 100 not in w["killed"]
        assert 300 not in w["killed"]
        assert 500 not in w["killed"]
        # I4 — an excluded pid is never killed, even when it is the stale one.
        killed_before = list(w["killed"])
        reap_stale(
            current_prefix=w["current"],
            exclude=frozenset({self_pid, 200}),
            list_processes=lambda: w["procs"],
            lsof_deleted=w["lsof"],
            kill=w["kill"],
            resolve=resolve,
        )
        assert 200 not in w["killed"][len(killed_before) :], (i, "exclusion violated")

        # S7 — nothing stale: no lines, no kills.
        def clean() -> list:
            return [w["procs"][0], w["procs"][2], w["procs"][4]]

        assert (
            reap_stale(
                current_prefix=w["current"],
                list_processes=clean,
                lsof_deleted=lambda pid: False,
                kill=w["kill"],
                resolve=resolve,
            )
            == []
        )


def test_shell_never_raises_when_broken() -> None:
    def boom() -> None:
        raise OSError("ps died")

    lines = reap_stale(
        current_prefix=_venv_prefix("0.75.0"),
        list_processes=boom,
        kill=lambda pid: "term",
    )
    assert lines == []
    lines = reap_stale(
        current_prefix=_venv_prefix("0.75.0"),
        list_processes=lambda: [
            TrnscrbProcess(200, f"{_FRAMEWORK_PYTHON} {_exec('0.74.3')} server")
        ],
        lsof_deleted=lambda pid: (_ for _ in ()).throw(RuntimeError("lsof died")),
        kill=lambda pid: "kill-failed",
    )
    assert any("200" in line for line in lines)


# ── live chaos (opt-in): real processes, real ps, real kill ─────────────────


def _machine_current_prefix() -> str | None:
    """The venv of the trnscrb installed on this machine.

    NOT this test's own venv — the test runs from a dev checkout, and
    using it as the reference would mark the whole installed app stale.
    """
    import shutil
    from pathlib import Path

    binary = shutil.which("trnscrb")
    if not binary:
        return None
    return str(Path(binary).resolve().parent.parent)  # <venv>/bin/trnscrb


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="live chaos needs macOS ps/exec -a",
)
def test_live_chaos_real_processes() -> None:
    """Spawn a fake stale trnscrb (argv forged via `exec -a`, path deleted)
    and a real bystander, then run the real reaper: the fake must die, the
    bystander must live, and a second pass must be a no-op.

    Opt-in — it performs the real cleanup, reaping whatever stale trnscrb
    processes the machine has (that is the point of this feature):
        TRNSCRB_LIVE_CHAOS=1 pytest tests/test_process_reaper_chaos.py
    """
    if not os.environ.get("TRNSCRB_LIVE_CHAOS"):
        pytest.skip("set TRNSCRB_LIVE_CHAOS=1 to run the live chaos")
    prefix = _machine_current_prefix()
    if prefix is None:
        pytest.skip("trnscrb not on PATH — no installed version to reference")

    fake_bin = "/opt/homebrew/Cellar/trnscrb/0.0.1/libexec/venv/bin/trnscrb"
    assert not os.path.exists(fake_bin)
    fake = subprocess.Popen(["bash", "-c", f"exec -a '{fake_bin}' sleep 120"])
    bystander = subprocess.Popen(["sleep", "120"])
    time.sleep(0.5)
    try:
        lines = reap_stale(current_prefix=prefix)
        assert fake.poll() is not None, f"fake stale process survived: {lines}"
        assert bystander.poll() is None, "bystander was killed"
        lines2 = reap_stale(current_prefix=prefix)
        assert not any("0.0.1" in line for line in lines2)
    finally:
        for p in (fake, bystander):
            if p.poll() is None:
                p.terminate()


# ── instance-lock chaos ──────────────────────────────────────────────────────


def test_instance_lock_race_and_dead_holder(monkeypatch, tmp_path) -> None:
    """A killed holder must not wedge the lock, and racing acquirers must
    never overlap: the scenario of 'reaper kills the old app, new app
    starts within the grace window'."""
    from trnscrb import single_instance as si

    monkeypatch.setattr(si, "_LOCK_DIR", tmp_path)

    # Dead holder: the file says pid 999999, but nothing holds the flock.
    (tmp_path / "instance.lock").write_text("999999")
    s = si.SingleInstance()
    assert s.acquire(), "lock of a dead holder must be acquirable"
    s.release()

    # Garbage content is no obstacle either.
    (tmp_path / "instance.lock").write_text("not-a-pid at all")
    s = si.SingleInstance()
    assert s.acquire()
    assert s.holder_pid() == os.getpid()
    s.release()

    # 8 threads x 5 rounds racing the lock: at most one holder at a time.
    holders = 0
    max_seen = 0
    guard = threading.Lock()

    def worker() -> None:
        nonlocal holders, max_seen
        for _ in range(5):
            inst = si.SingleInstance()
            if not inst.acquire():
                time.sleep(0.001)
                continue
            with guard:
                holders += 1
                max_seen = max(max_seen, holders)
            time.sleep(0.002)
            inst.release()
            with guard:
                holders -= 1

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert max_seen == 1, f"lock held by {max_seen} at once"
