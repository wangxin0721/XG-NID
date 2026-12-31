"""Read only CNS2022 labels and ordered Ethernet classic PCAP. No network access."""
import csv
import datetime as dt
import hashlib
import ipaddress
import struct
from dataclasses import dataclass, field
from itertools import islice

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
CLASSES = ("Benign", "Login", "DoS", "Heartbleed", "Web", "Infiltration",
           "Botnet", "Portscan", "DDoS")
FAMILY = {
    "BENIGN": 0, "FTP-Patator": 1, "SSH-Patator": 1,
    "DoS Hulk": 2, "DoS GoldenEye": 2, "DoS Slowloris": 2, "DoS Slowhttptest": 2,
    "Heartbleed": 3, "Web Attack - SQL Injection": 4, "Web Attack - XSS": 4,
    "Web Attack - Brute Force": 4, "Infiltration": 5, "Infiltration - Portscan": 5,
    "Botnet": 6, "Portscan": 7, "DDoS": 8,
}
REQUIRED = ("Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
            "Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Label", "Attempted Category")
MAGIC = {b"\xd4\xc3\xb2\xa1": ("<", 1), b"\xa1\xb2\xc3\xd4": (">", 1),
         b"\x4d\x3c\xb2\xa1": ("<", 1000), b"\xa1\xb2\x3c\x4d": (">", 1000)}
EPOCH = dt.datetime(1970, 1, 1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header(f):
    h = f.read(24)
    if len(h) != 24 or h[:4] not in MAGIC:
        raise ValueError("Expected classic PCAP (convert repaired PCAPNG first)")
    endian, scale = MAGIC[h[:4]]
    major, minor, _, _, snap, link = struct.unpack(endian + "HHIIII", h[4:])
    if (major, minor, link) != (2, 4, 1) or not 0 < snap <= 16777216:
        raise ValueError("Expected Ethernet PCAP 2.4")
    return struct.Struct(endian + "IIII"), scale, snap


def csv_header(names):
    names = [x.strip() for x in names or []]
    if not set(REQUIRED) <= set(names) or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate CNS2022 fields")
    return names


def endpoints(ip1, port1, ip2, port2, proto):
    a, b = struct.pack("!4sH", ip1, port1), struct.pack("!4sH", ip2, port2)
    if a == b:
        raise ValueError("Direction undefined")
    return bytes([proto]) + min(a, b) + max(a, b), int(a > b)


def category(label, attempt):
    raw = label.removesuffix(" - Attempted")
    y = FAMILY[raw]  # fail closed on unknown spellings, even in attempted traffic
    if not -1 <= attempt <= 6:
        raise ValueError("Unknown attempt code")
    return -1 if raw != label or attempt >= 0 else y


def load_index(db, path, day, stats, limit=None):
    db.execute("DROP TABLE IF EXISTS labels")
    db.execute("CREATE TABLE labels(k BLOB, start INTEGER, stop INTEGER, d, fw, bw, y, line)")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        rows.fieldnames = csv_header(rows.fieldnames)
        for line, r in enumerate(islice(rows, limit), 2):
            stats["csv"] += 1
            try:
                if None in r or None in r.values():
                    raise ValueError("Ragged CSV")
                proto = int(r["Protocol"])
                label = r["Label"].strip()
                y = category(label, int(r["Attempted Category"]))
                stats["source_" + label] += 1
                if proto not in (6, 17):
                    stats["unsupported_protocol"] += 1
                    continue
                key, d = endpoints(ipaddress.IPv4Address(r["Src IP"]).packed, int(r["Src Port"]),
                                   ipaddress.IPv4Address(r["Dst IP"]).packed, int(r["Dst Port"]), proto)
                timestamp = r["Timestamp"]
                if len(timestamp) > 26 or len(timestamp) < 19 or timestamp[10] != " ":
                    raise ValueError("Expected a UTC timestamp with at most six fraction digits")
                ts = dt.datetime.fromisoformat(timestamp)
                if ts.tzinfo is not None or ts.date() != dt.date(2017, 7, 3 + DAYS.index(day)):
                    raise ValueError("Wrong capture day or timezone")
                start = (ts - EPOCH) // dt.timedelta(microseconds=1)
                duration = int(r["Flow Duration"])
                fw, bw = int(r["Total Fwd Packet"]), int(r["Total Bwd packets"])
                if duration < 0 or min(fw, bw) < 0 or not fw + bw:
                    raise ValueError("Invalid counts or duration")
            except (ValueError, TypeError, KeyError, struct.error) as exc:
                raise ValueError(f"{day} invalid CNS row {line}") from exc
            stats["attempted" if y < 0 else f"eligible_{y}"] += 1
            db.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?,?)",
                       (key, start, start + duration, d, fw, bw, y, line))
    db.execute("CREATE INDEX by_time ON labels(start,line)")
    db.commit()


@dataclass(frozen=True)
class Packet:
    us: int
    side: int
    ip: int
    transport: int
    payload: int
    flags: int
    data: bytes


def decode(buf, us, stats):
    def skip(reason):
        stats[reason] += 1
        return None

    if len(buf) < 14:
        return skip("short")
    typ, i = buf[12:14], 14
    while typ in (b"\x81\x00", b"\x88\xa8"):
        typ, i = buf[i+2:i+4], i+4
    if typ != b"\x08\x00":
        return skip("other_l3")
    if len(buf) < i+20 or buf[i] >> 4 != 4:
        return skip("bad_ip")
    ihl, proto = (buf[i] & 15)*4, buf[i+9]
    total, _, frag = struct.unpack_from("!HHH", buf, i+2)
    if frag & 0x3fff:
        return skip("fragment")
    if proto not in (6, 17):
        return skip("other_l4")
    if ihl < 20 or len(buf) < i+total or total-ihl < (20 if proto == 6 else 8):
        return skip("short")
    seg = buf[i+ihl:i+total]
    sport, dport = struct.unpack_from("!HH", seg)
    if proto == 6:
        off, flags = (seg[12] >> 4)*4, seg[13]
        if off < 20 or off > len(seg):
            return skip("bad_tcp")
    else:
        off, flags = 8, 0
        if struct.unpack_from("!H", seg, 4)[0] != len(seg):
            return skip("bad_udp")
    key, side = endpoints(buf[i+12:i+16], sport, buf[i+16:i+20], dport, proto)
    return key, Packet(us, side, total, len(seg), len(seg)-off, flags, seg[off:off+1500])


def packets(path, stats, limit=None):
    with path.open("rb") as f:
        record, scale, snap = header(f)
        last = -1
        while limit is None or stats["frames"] < limit:
            raw = f.read(16)
            if not raw:
                return
            if len(raw) != 16:
                raise ValueError("Truncated PCAP record header")
            sec, frac, size, wire = record.unpack(raw)
            if frac >= scale * 1000000 or size > min(wire, snap):
                raise ValueError("Invalid PCAP record")
            ticks = sec * 1000000 * scale + frac
            if ticks < last:
                raise ValueError("Unordered PCAP, check repair/reorder provenance")
            last = ticks
            frame = f.read(size)
            if len(frame) != size:
                raise ValueError("Truncated PCAP frame")
            stats["frames"] += 1
            if size < wire:
                stats["snap_truncated"] += 1
                continue
            item = decode(frame, ticks // scale, stats)
            if item:
                yield item


@dataclass
class Flow:
    key: bytes
    start: int
    stop: int
    d: int
    fw: int
    bw: int
    y: int
    line: int
    prefix: list = field(default_factory=list)
    observed: list = field(default_factory=lambda: [0, 0])
    last: int = -1
    ambiguous: bool = False

    def observe(self, p):
        self.observed[self.d ^ p.side] += 1
        self.last = p.us
        if len(self.prefix) < 20:
            self.prefix.append(p)

    def valid(self, stats):
        if self.y < 0:
            return False
        if self.ambiguous:
            stats["overlap"] += 1
        elif not self.prefix:
            stats["no_packets"] += 1
        elif (self.prefix[0].us, self.last) != (self.start, self.stop):
            stats["time_mismatch"] += 1
        elif self.observed != [self.fw, self.bw]:
            stats["count_mismatch"] += 1
        else:
            stats[f"matched_{self.y}"] += 1
            stats["over20"] += int(sum(self.observed) > 20)
            return True
        return False


def join(db, path, stats, limit=None):
    """Streaming interval join. Reject overlapping closed intervals, including attempts."""
    import heapq
    rows = iter(db.execute("SELECT * FROM labels ORDER BY start,line"))
    pending, active, ends = next(rows, None), {}, []

    def close_before(us):
        while ends and ends[0][0] < us:
            _, _, key = heapq.heappop(ends)
            flow = active.pop(key)
            if flow.valid(stats):
                yield flow

    for key, p in packets(path, stats, limit):
        while pending and pending[1] <= p.us:
            flow = Flow(*pending)
            yield from close_before(flow.start)
            if flow.key in active:
                old = active[flow.key]
                old.ambiguous = flow.ambiguous = True
                if old.stop >= flow.stop:
                    flow.valid(stats)
                    pending = next(rows, None)
                    continue
                old.valid(stats)
                # Retire the earlier overlapping window without losing the union boundary.
                del active[flow.key]
                ends.remove((old.stop, old.line, old.key))
                heapq.heapify(ends)
            active[flow.key] = flow
            heapq.heappush(ends, (flow.stop, flow.line, flow.key))
            pending = next(rows, None)
        yield from close_before(p.us)
        if key in active:
            active[key].observe(p)
        else:
            stats["outside"] += 1
    if limit is None or stats["frames"] < limit:
        yield from close_before(float("inf"))
        if pending:
            Flow(*pending).valid(stats)
        for row in rows:
            Flow(*row).valid(stats)
    else:
        stats["open_at_cut"] = len(active)
