"""Tests for surviving an upgrade that deletes the running install.

`brew upgrade` removes the Cellar tree a running trnscrb executes from. The
process keeps working on already-imported modules and fails only at the next
import — which, because heavy dependencies load lazily, lands on a feature
mid-meeting rather than on the app. It cost a silent day of lost speaker
labels and voiceprints.
"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from trnscrb import rollout


class IsStaleTest(unittest.TestCase):
    def test_existing_install_is_not_stale(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(rollout, "install_root", return_value=Path(d)):
                self.assertFalse(rollout.is_stale())

    def test_deleted_install_is_stale(self):
        with tempfile.TemporaryDirectory() as d:
            gone = Path(d) / "0.36.0" / "libexec" / "venv"
        with mock.patch.object(rollout, "install_root", return_value=gone):
            self.assertTrue(rollout.is_stale())

    def test_real_process_is_not_stale(self):
        """This interpreter's own prefix exists, so nothing false-positives."""
        self.assertFalse(rollout.is_stale())


class RestartTest(unittest.TestCase):
    def _no_agent(self):
        return mock.patch.object(Path, "is_file", return_value=False)

    def test_prefers_launchd_when_the_agent_exists(self):
        with (
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(rollout.subprocess, "run") as run,
        ):
            self.assertTrue(rollout.restart())
        argv = run.call_args.args[0]
        self.assertEqual(argv[:3], ["launchctl", "kickstart", "-k"])
        self.assertIn("io.trnscrb.app", argv[3])

    def test_falls_back_to_launching_the_binary(self):
        with (
            self._no_agent(),
            mock.patch.object(rollout.shutil, "which", return_value="/opt/homebrew/bin/trnscrb"),
            mock.patch.object(rollout.subprocess, "Popen") as popen,
        ):
            self.assertTrue(rollout.restart())
        self.assertEqual(popen.call_args.args[0], ["/opt/homebrew/bin/trnscrb", "start"])

    def test_launchd_failure_falls_back(self):
        with (
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(
                rollout.subprocess, "run", side_effect=subprocess.SubprocessError("boom")
            ),
            mock.patch.object(rollout.shutil, "which", return_value="/bin/trnscrb"),
            mock.patch.object(rollout.subprocess, "Popen") as popen,
        ):
            self.assertTrue(rollout.restart())
        popen.assert_called_once()

    def test_reports_failure_when_nothing_can_be_launched(self):
        with (
            self._no_agent(),
            mock.patch.object(rollout.shutil, "which", return_value=None),
        ):
            self.assertFalse(rollout.restart())


class CheckRolloutTest(unittest.TestCase):
    """The app must never restart out from under a meeting."""

    def _app(self, *, recording=False, processing=False):
        from trnscrb.menu_bar import TrnscrbApp

        app = TrnscrbApp.__new__(TrnscrbApp)
        app._stale_notified = False
        app._rollout_timer = mock.Mock()
        app._recorder = mock.Mock(is_recording=True) if recording else None
        app._process_thread = mock.Mock(**{"is_alive.return_value": True}) if processing else None
        app._shutdown = mock.Mock()
        return app

    def _run(self, app, stale=True):
        with (
            mock.patch.object(rollout, "is_stale", return_value=stale),
            mock.patch.object(rollout, "restart", return_value=True) as restart,
            mock.patch("trnscrb.menu_bar.rumps.quit_application") as quit_app,
            mock.patch("trnscrb.menu_bar._notify"),
        ):
            app._check_rollout()
        return restart, quit_app

    def test_idle_and_stale_restarts(self):
        restart, quit_app = self._run(self._app())
        restart.assert_called_once()
        quit_app.assert_called_once()

    def test_recording_defers_the_restart(self):
        restart, quit_app = self._run(self._app(recording=True))
        restart.assert_not_called()
        quit_app.assert_not_called()

    def test_transcribing_defers_the_restart(self):
        restart, _ = self._run(self._app(processing=True))
        restart.assert_not_called()

    def test_healthy_install_does_nothing(self):
        restart, _ = self._run(self._app(), stale=False)
        restart.assert_not_called()

    def test_in_progress_recording_is_saved_before_quitting(self):
        app = self._app()
        self._run(app)
        app._shutdown.assert_called_once()

    def test_stale_install_survives_metadata_lookup_failure(self):
        """The stale case deletes the dist-info this process read at
        startup, so the version lookup fails. The check must fall back to
        the version this process started with instead of dying: an unguarded
        PackageNotFoundError here is how the rollout check once stopped
        running for days, and a stale process outlived its own upgrade.
        """
        from importlib.metadata import PackageNotFoundError

        app = self._app()
        with (
            mock.patch.object(rollout, "is_stale", return_value=True),
            mock.patch.object(rollout, "restart", return_value=True) as restart,
            mock.patch("trnscrb.menu_bar.rumps.quit_application") as quit_app,
            mock.patch("trnscrb.menu_bar._notify"),
            mock.patch("importlib.metadata.version", side_effect=PackageNotFoundError("trnscrb")),
        ):
            app._check_rollout()
        restart.assert_called_once()
        quit_app.assert_called_once()

    def test_check_rollout_never_propagates(self):
        """Even an unexpected error must not kill the timer callback — rumps
        swallows it, and a dead check never restarts a stale process again."""
        from trnscrb.menu_bar import TrnscrbApp

        app = TrnscrbApp.__new__(TrnscrbApp)
        app._stale_notified = False
        with mock.patch.object(TrnscrbApp, "_check_rollout_once", side_effect=RuntimeError("boom")):
            app._check_rollout()  # must not raise

    def test_dev_run_does_not_restart_on_version_mismatch(self):
        """A bare source run has no version metadata (reports 0.0.0.dev0), so
        a mismatch with the installed binary is not an upgrade signal — a dev
        process manages its own lifecycle and must not be yanked into the
        installed version."""
        app = self._app()
        with (
            mock.patch.object(rollout, "is_stale", return_value=False),
            mock.patch.object(rollout, "restart") as restart,
            mock.patch("trnscrb.menu_bar.rumps.quit_application") as quit_app,
            mock.patch("trnscrb.menu_bar._notify"),
            mock.patch("importlib.metadata.version", return_value="0.0.0.dev0"),
        ):
            app._check_rollout()
        restart.assert_not_called()
        quit_app.assert_not_called()


if __name__ == "__main__":
    unittest.main()
