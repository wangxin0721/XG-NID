"""CPU synthetic trajectories only. Git round trip accepts local file transport only."""
import gzip
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import ema_swa_publish as pub
import ema_swa_report as report
import run_ema_swa_s42 as run
from directional_joint_train import digest
from dpti_replay import dump
from ema_swa_train import ARMS, AverageRace, SCORES, TRACES, params
from pair_final_design import FinalRace
from test_directional_joint import REV, noop, tiny_config
from test_scales_joint import graphs, CPU
from xgnid.paired_fusion import PairedOrdered


@contextmanager
def environment(**values):
    # Clearing os.environ can drop unrelated empty Git settings on Windows.
    original = {k: os.environ.get(k) for k in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for k, value in original.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


class Design(unittest.TestCase):
    def test_binding(self):
        cfg = run.protocol(REV)
        self.assertEqual(list(cfg["arms"]), ["M2", "Pair"])
        self.assertEqual((cfg["seed"], cfg["epochs"], cfg["batch"], cfg["eval_batch"]), (42, 150, 512, 256))
        self.assertEqual((cfg["ema_decay"], cfg["tail"], cfg["bootstrap"]), (.999, 30, 2000))
        self.assertEqual(cfg["partitions"], ["train", "val"])
        self.assertEqual(len(set(cfg["pairs"])), 25)
        self.assertFalse(cfg["test_reads"] or cfg["automatic_followup"] or cfg["final_model"])
        self.assertEqual(len(set(pub.FINAL)), 19)
        self.assertFalse(any(x.endswith(".pt") for x in pub.FINAL))
        launch = Path(__file__).with_name("launch_ema_swa_s42.sh").read_text(encoding="utf-8")
        for token in (run.LOCK, run.BASE, "CUDA_VISIBLE_DEVICES=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                      "git -C", "archive", pub.OUT+".log"):
            self.assertIn(token, launch)
        self.assertNotIn("pair_final_s42", launch)
        self.assertNotIn("checkout", launch)

    def test_fail_closed_before_data(self):
        with patch.object(run, "prepare_joint", side_effect=AssertionError), \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2):
            for mask in ("", "0", "1", "0,1"):
                with environment(CUDA_VISIBLE_DEVICES=mask, CUDA_DEVICE_ORDER="PCI_BUS_ID"):
                    with self.assertRaises(ValueError):
                        run.compute(None, None, REV, noop, lambda _: None)
        with environment(CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID"), \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "get_device_name", return_value="synthetic"):
            run.require_gpu1()

    def test_vote(self):
        p = np.array([[1, 0, 2], [2, 1, 1], [2, 2, 1], [1, 3, 2], [3, 4, 1]], np.uint8)
        np.testing.assert_array_equal(report.vote(p), [1, 4, 1])

    def test_paired_bootstrap(self):
        rows = np.array([[0, 0], [0, 0], [1, 1]])
        preds = dict(a=np.array([1, 0, 1]), b=np.array([1, 0, 1]))
        draws = report.bootstrap(rows, preds, dict(group_seed=42, bootstrap=50))
        np.testing.assert_array_equal(draws["a"], draws["b"])
        gen = np.random.default_rng(42)
        expected = []
        for _ in range(50):
            idx = np.concatenate([np.where(rows[:, 1] == g)[0] for g in gen.integers(2, size=2)])
            expected.append(report.joint.metrics(report.joint.matrix(rows[idx, 0], preds["a"][idx]))["macro_f1"])
        np.testing.assert_allclose(draws["a"], expected)


class Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        train, val = graphs(), graphs()
        cls.train, cls.val = train, val
        cls.rows = val.conditions(train)
        small = tiny_config(val, cls.rows)
        cfg = cls.cfg = run.protocol(REV)
        cfg.update({k: small[k] for k in ("inputs", "batch", "validation_index_sha256", "bootstrap")})
        cfg.update(epochs=3, tail=2, preparation_seconds=0.)
        r = cls.race = AverageRace(cls.work/"full", cfg, train, val, CPU, noop)
        r.fit()
        cls.files = report.rebuild(r.export(graphs(), cls.rows, lambda _: None), cfg)

    def test_passive_observer(self):
        r = self.race
        plain = FinalRace(self.work/"plain", self.cfg, self.train, self.val, CPU, noop, 3, 8,
                          seed_value=42, arms=ARMS, model_factory=PairedOrdered)
        original = plain.step
        shadow = {k: {n: p.clone() for n, p in params(net).items()} for k, net in plain.nets.items()}

        def observe(k, args, y):
            original(k, args, y)
            for n, p in params(plain.nets[k]).items():
                shadow[k][n].mul_(.999).add_(p, alpha=.001)

        plain.step = observe
        plain.fit()
        for k in ARMS:
            self.assertEqual(digest(plain.nets[k].state_dict()), digest(r.nets[k].state_dict()))
            self.assertEqual(r.s["ema_steps"][k], 12)
            for n, value in r.s["ema"][k].items():
                torch.testing.assert_close(value, shadow[k][n], atol=2e-6, rtol=2e-6)
            for p, q in zip(r.s["predictions"][k], plain.s["predictions"][k]):
                self.assertTrue(torch.equal(p, q))
            src = [r.tail_state(k, j) for j in (2, 3)]
            self.assertEqual(list(r.swa(k)), list(params(r.nets[k])))
            for n, v in r.swa(k).items():
                self.assertTrue(torch.equal(v, torch.stack([x[n].double() for x in src]).mean(0).float()))

    def test_bn_train_only(self):
        r = self.race
        calls = []
        batch = r.train.batch

        def record(ids, device):
            self.assertFalse(torch.is_grad_enabled())
            calls.extend(ids)
            return batch(ids, device)

        with patch.object(r.val, "batch", side_effect=AssertionError), patch.object(r.train, "batch", record):
            model, proof = r.recalibrate("Pair", r.s["ema"]["Pair"])
        self.assertEqual(calls, list(range(r.train.size)))
        self.assertEqual(proof["batches"], [4]*8)
        self.assertEqual(digest(params(model)), digest(r.s["ema"]["Pair"]))
        self.assertTrue(all(not m.training for m in model.modules()))
        with self.assertRaises(ValueError):
            AverageRace(self.work/"wrong", self.cfg, self.val, self.val, CPU, noop)

    def test_interrupt_resume_mid_tail_and_drift(self):
        root = self.work/"resume"
        def interrupt():
            if r.updates == 9:
                raise InterruptedError()
        r = AverageRace(root, self.cfg, self.train, self.val, CPU, noop)
        r.stop = interrupt
        with self.assertRaises(InterruptedError):
            r.fit()
        with self.assertRaises(ValueError):
            AverageRace(root, dict(self.cfg, ema_decay=.9), self.train, self.val, CPU, noop)
        r = AverageRace(root, self.cfg, self.train, self.val, CPU, noop)
        self.assertEqual((r.s["epoch"], r.s["cursor"], r.updates), (2, 8, 9))
        r.fit()
        self.assertEqual(r.s["history"], self.race.s["history"])
        for k in ARMS:
            self.assertEqual(digest(r.nets[k].state_dict()), digest(self.race.nets[k].state_dict()))
            self.assertEqual(digest(r.s["ema"][k]), digest(self.race.s["ema"][k]))
            self.assertEqual(digest(r.swa(k)), digest(self.race.swa(k)))
            self.assertTrue(torch.equal(torch.stack(r.s["predictions"][k]),
                                        torch.stack(self.race.s["predictions"][k])))
            for i, state in r.opts[k].state_dict()["state"].items():
                self.assertEqual(digest(state), digest(self.race.opts[k].state_dict()["state"][i]))
        bad = r.tail_state("Pair", 2)
        bad[next(iter(bad))].zero_().add_(1)
        torch.save(bad, r.snapshot("Pair", 2))
        with self.assertRaisesRegex(ValueError, "Damaged SWA"):
            AverageRace(root, self.cfg, self.train, self.val, CPU, noop)

    def test_recount_and_tamper(self):
        self.assertEqual(set(self.files), set(report.RESULT))
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertEqual(json.loads(self.files["audit.json"])["total_updates"], 24)
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(len(summary["comparisons"]), 25)
        self.assertIsNone(summary["final_model"])
        y = np.asarray(self.rows)[:, 0]
        for k in ARMS:
            tr = np.frombuffer(gzip.decompress(self.files[TRACES[k]]), np.uint8).reshape(4, -1)
            for t in report.METHODS:
                metrics = summary["endpoints"][k+"."+t]
                p = tr[-1] if t == "vote" else np.frombuffer(
                    gzip.decompress(self.files[SCORES[k, t]]), "<f4").reshape(-1, 8).argmax(1)
                value = sum(2*np.sum((p == y) & (y == i))/max(1, np.sum(y == i)+np.sum(p == i))
                            for i in range(8))/8
                self.assertAlmostEqual(metrics["macro_f1"], value)
                self.assertEqual(metrics["wrong"], int((p != y).sum()))
            self.assertEqual(summary["arms"][k]["best_epoch"], self.race.s["best"][k]["epoch"])
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)
        for key in ("partition", "batches", "parameters_after"):
            proof = json.loads(self.files["averages.json"])
            proof["M2"]["ema"][key] = "bad"
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, "averages.json": dump(proof)}, self.cfg)
        for key in (TRACES["Pair"], SCORES["M2", "swa"]):
            data = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, key: gzip.compress(b"\xff"*len(data))}, self.cfg)
        with self.assertRaises(ValueError):
            pub.receipt({**self.files, "unlisted.pt": b""}, "a"*40)

    def test_publication_and_resume(self):
        repo, bare = self.work/"repo", self.work/"test.git"
        (repo/"tmp").mkdir(parents=True)
        work = repo/"tmp"/(pub.OUT+"-"+REV)
        log = repo/"tmp"/"pair_final_s42_v1.log"
        log.write_bytes(b"untouched")

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=repo)

        def crash(repo, work, rev, stop, mark):
            mark("paired_seed42")
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            stop()

        def audit(files, rev):
            self.assertEqual(rev, REV)
            self.assertEqual(report.rebuild(files, self.cfg), files)

        with environment(GIT_ALLOW_PROTOCOL="file"), patch("time.sleep"), \
                patch.object(run, "audit", audit), patch.object(run, "compute", side_effect=crash):
            git("init", "-q", "--bare", str(bare))
            git("init", "-q")
            git("remote", "add", "origin", bare.as_posix())
            with self.assertRaises(InterruptedError):
                pub.execute(repo, REV, run)
            self.assertTrue(list(work.glob("*.sent")))
            with patch.object(run, "compute", return_value=self.files.copy()) as compute:
                with patch.object(pub, "exchange", side_effect=RuntimeError("offline")):
                    with self.assertRaises(RuntimeError):
                        pub.execute(repo, REV, run)
                self.assertTrue(list(work.glob("*.pending")))
                state = pub.execute(repo, REV, run)
                self.assertEqual(pub.execute(repo, REV, run), state)
                compute.assert_called_once()
            self.assertTrue(state["verified"])
            self.assertFalse(list(work.glob("*.pending")))
            self.assertEqual(git("--git-dir", str(bare), "for-each-ref", "--format=%(refname)").decode().strip(),
                             pub.REF)
            self.assertEqual(log.read_bytes(), b"untouched")
            self.assertFalse((repo/".git"/"index").exists())
            self.assertFalse((repo/".git"/"FETCH_HEAD").exists())
            with self.assertRaises(ValueError):
                pub.exchange(repo, work, pub.OUT, {**self.files, "private.pt": b""})
            with self.assertRaises(ValueError):
                pub.exchange(repo, work, pub.OUT, self.files, state["final"])
            with run.FileLock(str(repo/"tmp"/(pub.OUT+".lock"))), \
                    patch.object(pub, "execute", side_effect=AssertionError):
                run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
