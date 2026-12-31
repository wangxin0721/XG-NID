"""Staging is scoped to this invocation, never to a glob or an old checkpoint."""
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import launch_directional_joint as launcher
import sync_server_outputs as sync


class Cleanup(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "tmp").mkdir()
        self.commit = "c"*40

    def stage(self, token):
        folder = sync.audit_stage(self.root, token)
        (folder/".git").mkdir(parents=True)
        (folder/".git"/"xgnid-upload").write_text(token+" "+self.commit)
        return folder, (token, self.commit, sync.stage_identity(folder))

    def test_scope_and_tampering(self):
        path, ok = self.stage("a"*32)
        other, bad = self.stage("b"*32)
        old, unused = self.stage("c"*32)
        (other/".git"/"xgnid-upload").write_text("changed")
        altered = (ok[0], ok[1], (0, -1))
        with self.assertRaises(RuntimeError):
            sync.audit_stage(self.root, "../outputs")
        sync.cleanup_verified(self.root, [ok], {self.commit}, lambda: True)
        sync.cleanup_verified(self.root, [ok], {"d"*40}, lambda: False)
        sync.cleanup_verified(self.root, [bad, altered], {self.commit}, lambda: False)
        self.assertTrue(path.is_dir())
        sync.cleanup_verified(self.root, [ok], {self.commit}, lambda: False)
        self.assertFalse(path.exists())
        self.assertTrue(old.is_dir() and other.is_dir())

    def test_failed_attempt_survives_successful_retry(self):
        pending, paths = [], []
        def send(command, cwd, env, stdout, stderr):
            folder, _ = self.stage(env[sync.STAGE_KEY])
            paths.append(folder)
            if len(paths) == 1:
                return SimpleNamespace(returncode=1)
            stdout.write(json.dumps(dict(status="uploaded", commit=self.commit)).encode())
            return SimpleNamespace(returncode=0)
        with patch.object(launcher.subprocess, "run", side_effect=send):
            launcher.publish_snapshot(self.root, self.root, self.root/"tmp", {}, "local",
                                      "receipt_upload", verified_stages=pending)
        self.assertEqual(len(pending), 1)
        sync.cleanup_verified(self.root, pending, {self.commit}, lambda: False)
        self.assertTrue(paths[0].is_dir())
        self.assertFalse(paths[1].exists())

    def test_maintenance_error_is_nonfatal(self):
        path, record = self.stage("a"*32)
        with patch.object(sync.shutil, "rmtree", side_effect=PermissionError):
            sync.cleanup_verified(self.root, [record], {self.commit}, lambda: False)
        self.assertTrue(path.is_dir())

    def test_final_audit_failure(self):
        self.fail_at_end(False)

    def test_sigterm_during_final_audit(self):
        self.fail_at_end(True)

    def fail_at_end(self, interrupt):
        calls = []
        def audit(files, rev):
            calls.append(rev)
            if len(calls) == 2:
                if interrupt:
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                else:
                    raise ValueError("failed final audit")

        job = SimpleNamespace(OUT="trial", RECEIPT="publication/github_audit.json",
                              protocol=lambda rev: {}, audit=audit)
        def publish(code, repo, logs, env, remote, name, output_name, verified_stages):
            if name == "failure":
                self.assertIsNone(verified_stages)
                return "f"*40
            path, entry = self.stage(("a" if not verified_stages else "b")*32)
            verified_stages.append(entry)
            return str(len(verified_stages))*40

        with patch.object(launcher, "publish_snapshot", publish), \
                patch.object(launcher, "readback", lambda repo, commit, name, files: files.copy()), \
                patch.object(launcher, "lfs_environment", return_value=os.environ.copy()), \
                patch.object(launcher.subprocess, "check_output", return_value="local"), \
                patch.object(launcher, "cleanup_verified") as cleanup:
            with self.assertRaises(InterruptedError if interrupt else ValueError):
                launcher.publish_run(self.root, "d"*40, job, lambda *args: {"report.md": b"ok"},
                                     ["report.md"], lambda *args: b"receipt", lambda work: {})
            cleanup.assert_not_called()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(list(self.root.glob(".outputs-publish-*"))), 2)
        state = json.loads((self.root/"tmp"/("trial-"+"d"*40)/"state.json").read_bytes())
        self.assertFalse(state["verified"])
        self.assertEqual(state["final"], "2"*40)
