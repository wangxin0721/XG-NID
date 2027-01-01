"""A single bounded HTTP stream. Production redirects remain HTTPS and preserve HEAD."""
import hashlib
import http.client
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
import uuid

MIB = 1024**2
RATE = 10 * MIB


class Invalid(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(MIB), b""):
            h.update(buf)
    return h.hexdigest()


def quarantine(path):
    path.rename(path.with_name(path.name + ".rejected-" + uuid.uuid4().hex))


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(newurl.startswith("https://"), "non_https_redirect")
        return urllib.request.Request(newurl, headers=dict(req.headers), method=req.get_method())


def request(url, method, offset=0):
    require(url.startswith("https://"), "https_required")
    headers = {"Accept-Encoding": "identity", "User-Agent": "CICIDS2017-preparation/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers, method=method)
    return urllib.request.build_opener(Redirect).open(req, timeout=45)


def validate_response(response, spec, offset=0):
    h, size = response.headers, spec["size"]
    require(response.status == (206 if offset else 200), "http_status")
    if offset:
        require(h.get("Content-Range") == f"bytes {offset}-{size-1}/{size}", "wrong_range")
    require(h.get("Content-Length") == str(size-offset), "unexpected_length")
    require(h.get("Content-Encoding", "identity").lower() == "identity", "unexpected_encoding")
    kind = h.get("Content-Type", "").split(";")[0].strip().lower()
    allowed = ("application/octet-stream", "binary/octet-stream")
    allowed += (("application/zip", "application/x-zip-compressed") if "modified" in spec
                else ("application/vnd.tcpdump.pcap", "application/x-pcap"))
    require(kind in allowed, "unexpected_mime")
    if "modified" in spec:
        require(h.get("Last-Modified") == spec["modified"], "label_revision_changed")


def error_code(exc):
    if isinstance(exc, Invalid):
        return str(exc)
    if isinstance(exc, urllib.error.HTTPError):
        return f"http_{exc.code}"
    return type(exc).__name__


REMOTE = (Invalid, urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def probe(spec, opener=request):
    """No fallback to GET, including on 405, redirects or timeouts."""
    observations = []
    for url in spec["urls"]:
        try:
            with opener(url, "HEAD") as r:
                validate_response(r, spec)
                observations.append({"ok": True, "bytes": spec["size"],
                                     "ranges": r.headers.get("Accept-Ranges") == "bytes"})
        except REMOTE as exc:
            observations.append({"ok": False, "error": error_code(exc)})
    return observations


def stream(spec, partial, url, progress, opener):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == spec["size"]:
        return
    if offset > spec["size"]:
        quarantine(partial)
        offset = 0
    with opener(url, "GET", offset) as response:
        if response.status == 200 and offset:
            # A server ignoring Range has sent a full representation. Never append it.
            validate_response(response, spec)
            quarantine(partial)
            offset = 0
        else:
            validate_response(response, spec, offset)
        start = time.monotonic()
        written = 0
        with partial.open("ab" if offset else "wb") as f:
            while written + offset < spec["size"]:
                buf = response.read(min(MIB, spec["size"] - written - offset))
                if not buf:
                    raise Invalid("early_eof")
                f.write(buf)
                written += len(buf)
                if written % (256*MIB) == 0:
                    progress(written + offset)
                delay = written / RATE - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
            f.flush()
            os.fsync(f.fileno())


def acquire(spec, dest, validate, event, opener=request, pause=time.sleep):
    """Validate before making any file final. A complete .part survives a killed verifier."""
    partial = dest.with_name(dest.name + ".part")
    require(not dest.is_symlink() and not partial.is_symlink(), "symlink_source")
    if dest.exists():
        event("verify_existing", dest.stat().st_size, 0)
        try:
            return validate(dest)
        except Invalid:
            quarantine(dest)
    for attempt in range(1, 7):
        idx = (attempt - 1) % len(spec["urls"])
        offset = partial.stat().st_size if partial.exists() else 0
        event("download", offset, attempt, idx)
        try:
            stream(spec, partial, spec["urls"][idx],
                   lambda n: event("download", n, attempt, idx), opener)
            event("verify_download", partial.stat().st_size, attempt, idx)
            try:
                result = validate(partial)
            except Invalid:
                quarantine(partial)
                raise
            os.replace(partial, dest)
            return result
        except REMOTE as exc:
            current = partial.stat().st_size if partial.exists() else 0
            event("retry", current, attempt, idx, error_code(exc))
            if attempt == 6:
                raise
            pause(min(60, 5 * 2**(attempt-1)))
