"""No Internet, PCAP downloads or system tools required. All inputs are synthetic."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import urllib.request
import zipfile

from pipeline import DAYS, SOURCE, exclusive, execute, load
from capture import REQUIRED
from processing import repair, scan, labels
from transfer import Invalid, Redirect
from verify_receipt import validate

REV = "4"*40


def packet(t, b):
    return struct.pack("<IIII", 1499083200+t, 3, len(b), len(b)) + b


HEADER = struct.pack("<IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1)
HIGH, LOW = packet(2, b"ab"), packet(1, b"cd")
RAW = HEADER + HIGH + LOW
SORTED = HEADER + LOW + HIGH


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def make_zip(missing=False):
    buf = io.BytesIO()
    columns = list(REQUIRED) + [f"col{i}" for i in range(91-len(REQUIRED))]
    with zipfile.ZipFile(buf, "w") as z:
        for day in DAYS[:-1] if missing else DAYS:
            z.writestr(zipfile.ZipInfo(day+".csv"), ",".join(columns)+"\n"+",".join(["0"]*91)+"\n")
    return buf.getvalue()


class Response(io.BytesIO):
    def __init__(self, data, offset, zipped=False):
        super().__init__(data[offset:])
        self.status = 206 if offset else 200
        self.headers = {"Content-Length": str(len(data)-offset), "Accept-Ranges": "bytes",
                        "Content-Type": "application/octet-stream", "Last-Modified": "date"}
        if offset:
            self.headers["Content-Range"] = f"bytes {offset}-{len(data)-1}/{len(data)}"


class Synthetic:
    def __init__(self):
        self.zip = make_zip()
        self.calls = []
        self.tools = []
        self.source = dict(pcap_bases=["https://one.invalid/", "https://two.invalid/"],
                           labels=dict(url="https://labels.invalid/f.zip", name="f.zip",
                                       modified="date", size=len(self.zip)),
                           pcaps=[dict(name=day+"-capture.pcap", size=len(RAW), sha256=hash_bytes(RAW))
                                  for day in DAYS])

    def open(self, url, method, offset=0):
        self.calls.append((url, method, offset))
        return Response(self.zip if url.endswith(".zip") else RAW, offset)

    def runner(self, cmd, log):
        self.tools.append(cmd)
        if cmd[1] == "-o":
            log.write_text("Your pcap file looks proper. Nothing to fix!", encoding="ascii")
        else:
            Path(cmd[-1]).write_bytes(SORTED)
        return 0

    def options(self):
        return dict(manifest=self.source, opener=self.open, runner=self.runner,
                    disk=lambda *_: {"required": 10, "free": 20},
                    tools={"pcapfix": sys.executable, "reordercap": sys.executable},
                    pause=lambda _: None)


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.fake = Synthetic()
        self.i = 0

    def invoke(self, mode, expected=0, revision=REV, **changes):
        self.i += 1
        run = self.base/str(self.i)
        run.mkdir()
        opts = self.fake.options()
        opts.update(changes)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = execute(mode, self.base, run, revision, **opts)
        summary = load(run/"summary.json")
        self.assertEqual(code, expected, summary.get("error"))
        return dict(mode=mode, revision=revision, exit_code=code, summary=summary)

    def test_directory_and_head_only(self):
        pre = self.invoke("preflight")
        self.assertEqual([c[1] for c in self.fake.calls], ["HEAD"]*11)
        self.assertEqual(set(p.name for p in (self.base/"data").iterdir()), {"owner.json", "preflight.json"})
        self.assertFalse(self.fake.tools)
        validate(pre, REV, self.fake.source)
        req = urllib.request.Request("https://one.invalid/", method="HEAD")
        redirect = Redirect().redirect_request(req, None, 302, "", {}, "https://two.invalid/")
        self.assertEqual(redirect.get_method(), "HEAD")
        with self.assertRaises(Invalid):
            Redirect().redirect_request(req, None, 302, "", {}, "http://bad.invalid/")
        self.assertEqual(sum(p["size"] for p in load(SOURCE)["pcaps"]), 52433389872)

    def test_preflight_invalidates_and_checks_budget(self):
        self.invoke("download", 1)
        self.invoke("preflight")
        self.invoke("download", 1, revision="a"*40)
        self.invoke("download", 1, disk=lambda *_: {"required": 21, "free": 20})
        self.invoke("preflight", 2, tools={"pcapfix": None, "reordercap": None})
        self.invoke("download", 1)
        self.assertTrue(all(call[1] == "HEAD" for call in self.fake.calls))

    def test_blocked_heads_and_fallback(self):
        def failure(*args):
            raise TimeoutError()
        self.invoke("preflight", 2, opener=failure)
        def fallback(url, method, offset=0):
            if "one.invalid" in url:
                raise ConnectionError()
            return self.fake.open(url, method, offset)
        self.invoke("preflight", opener=fallback)
        self.invoke("download", opener=fallback)
        self.assertEqual(sum("two.invalid" in u and m == "GET" for u,m,_ in self.fake.calls), 5)

    def test_no_simultaneous_runs(self):
        with exclusive(self.base):
            self.assertEqual(self.invoke("preflight", 1)["summary"]["error"], "another_run_active")
        self.assertFalse(self.fake.calls)

    def test_end_to_end_audit_replay(self):
        pre = self.invoke("preflight")
        result = self.invoke("download")
        self.assertEqual(validate(result, REV, self.fake.source, pre)["frames"], 10)
        paired = self.base/"data"/"paired"
        self.assertEqual(len(list(paired.iterdir())), 10)
        self.assertEqual((paired/"tuesday.pcap").read_bytes(), SORTED)
        self.assertNotIn("https", json.dumps(result))
        self.assertNotIn(str(self.base), json.dumps(result))
        counts = len(self.fake.calls), len(self.fake.tools)
        self.invoke("download")
        self.assertEqual(counts, (len(self.fake.calls), len(self.fake.tools)))
        tampered = copy.deepcopy(result)
        tampered["summary"]["state"]["days"]["monday"]["sorted"]["frames"] += 1
        with self.assertRaisesRegex(ValueError, "conservation"):
            validate(tampered, REV, self.fake.source, pre)
        (paired/"tuesday.pcap").write_bytes(b"changed")
        self.assertEqual(self.invoke("download", 1)["summary"]["error"], "changed_bundle")

    def test_download_interruption_resumes(self):
        self.invoke("preflight")
        class Killed(Response):
            def read(self, size):
                if self.tell():
                    raise KeyboardInterrupt()
                return super().read(17)
        rep = self.invoke("download", 130, opener=lambda *args: Killed(self.fake.zip, 0))
        self.assertEqual(rep["summary"]["status"], "interrupted")
        self.assertEqual((self.base/"data"/"raw"/"f.zip.part").stat().st_size, 17)
        self.invoke("download")
        self.assertEqual(self.fake.calls[11][1:], ("GET", 17))

    def test_sort_interruption_reuses_verified_steps(self):
        self.invoke("preflight")
        def stop(cmd, log):
            if "tuesday.sort" in str(log):
                Path(cmd[-1]).write_bytes(b"interrupted")
                raise KeyboardInterrupt()
            return self.fake.runner(cmd, log)
        self.invoke("download", 130, runner=stop)
        self.assertFalse((self.base/"data"/"paired").exists())
        self.invoke("download")
        self.assertEqual(len(self.fake.tools), 10)
        self.assertEqual(sum(c[1] == "GET" for c in self.fake.calls), 6)

    def test_fix_clean_repaired_error(self):
        p, out, log = (self.base/name for name in ("input", "fixed.pcap", "tool.log"))
        p.write_bytes(RAW)
        def tool(cmd, log):
            Path(cmd[2]).write_bytes(RAW)
            log.write_text("[+] SUCCESS: 1 Corruption(s) fixed!", encoding="ascii")
            return status
        for status in (0, 1):
            self.assertTrue(repair(p, out, "mock", log, tool)[1]["repaired"])
        log.write_text("FAILED", encoding="ascii")
        with self.assertRaises(Invalid):
            repair(p, out, "mock", log, lambda *_: 0)
        with self.assertRaises(Invalid):
            repair(p, out, "mock", log, lambda *_: 255)
        with self.assertRaisesRegex(Invalid, "unsorted"):
            scan(p, True)

    def test_frame_loss_and_changed_bytes_block_publication(self):
        self.invoke("preflight")
        for bad in (HEADER+LOW, SORTED[:-1]+b"x", RAW):
            def corrupt(cmd, log):
                self.fake.runner(cmd, log)
                if cmd[1] != "-o":
                    Path(cmd[-1]).write_bytes(bad)
                return 0
            self.invoke("download", 1, runner=corrupt)
            self.assertFalse((self.base/"data"/"paired").exists())
        self.invoke("download")

    def test_hash_failure_and_archive_checks(self):
        z = make_zip(missing=True)
        path = self.base/"z.zip"
        path.write_bytes(z)
        with self.assertRaisesRegex(Invalid, "zip_members"):
            labels(path, {"size": len(z)})
        self.invoke("preflight", pin="a"*64)
        self.invoke("download", 1, pin="a"*64)
        self.assertFalse((self.base/"data"/"raw"/"f.zip").exists())
        self.assertFalse((self.base/"data"/"paired").exists())

    def test_server_ignoring_range_never_appends(self):
        self.invoke("preflight")
        raw = self.base/"data"/"raw"
        raw.mkdir()
        (raw/"f.zip.part").write_bytes(b"partial")
        self.invoke("download", opener=lambda u,m,i: self.fake.open(u,m,0))
        self.assertEqual((raw/"f.zip").read_bytes(), self.fake.zip)

    def test_malformed_range_cannot_modify_part(self):
        self.invoke("preflight")
        raw = self.base/"data"/"raw"
        raw.mkdir()
        path = raw/"f.zip.part"
        path.write_bytes(b"partial")
        def wrong(*args):
            r = Response(self.fake.zip, 7)
            r.headers["Content-Range"] = "bytes 0-10/11"
            return r
        self.invoke("download", 1, opener=wrong)
        self.assertEqual(path.read_bytes(), b"partial")
        self.assertFalse((raw/"f.zip").exists())

    def test_corrupt_raw_isolated_and_recovered(self):
        self.invoke("preflight")
        raw = self.base/"data"/"raw"
        raw.mkdir()
        (raw/"monday-capture.pcap").write_bytes(b"A"*len(RAW))
        self.invoke("download")
        self.assertEqual((raw/"monday-capture.pcap").read_bytes(), RAW)
        self.assertEqual(len(list(raw.glob("*.rejected-*"))), 1)

    def test_offline_requires_flag_and_failed_preflight_cannot_start(self):
        from unittest.mock import patch
        from pipeline import main
        with patch.object(sys, "argv", ["pipeline.py", "download", "base", "run", REV]):
            with self.assertRaisesRegex(Invalid, "explicit_offline_window"):
                with patch("signal.signal"):
                    main()
        def wrong_type(url, method):
            obj = self.fake.open(url, method)
            obj.headers["Content-Type"] = "text/html"
            return obj
        self.invoke("preflight", 2, opener=wrong_type)
        self.invoke("download", 1)
        self.assertFalse(any(c[1] == "GET" for c in self.fake.calls))

    def test_source_pin_and_external_label_hash(self):
        h = hash_bytes(self.fake.zip)
        pre = self.invoke("preflight", pin=h)
        self.invoke("download", 1)
        success = self.invoke("download", pin=h)
        self.assertEqual(validate(success, REV, self.fake.source, pre, h)["label_sha256"], h)
        self.invoke("preflight", 2, pin="b"*64)

    def test_short_then_resume_with_exact_range(self):
        self.invoke("preflight")
        def short(url, method, offset=0):
            obj = self.fake.open(url, method, offset)
            if url.endswith(".zip") and offset == 0:
                obj.truncate(25)
            return obj
        self.invoke("download", opener=short)
        self.assertEqual(self.fake.calls[11][2], 0)
        self.assertEqual(self.fake.calls[12][2], 25)

    def test_space_drop_interrupts_before_next_get(self):
        self.invoke("preflight")
        def budget(*_):
            return {"required": 100, "free": 200 if len(self.fake.calls) <= 11 else 50}
        result = self.invoke("download", 1, disk=budget)
        self.assertEqual(result["summary"]["error"], "insufficient_space")
        self.assertEqual(len(self.fake.calls), 12)
        self.invoke("download")
        self.assertEqual(len(self.fake.calls), 17)


if __name__ == "__main__":
    unittest.main(verbosity=2)
