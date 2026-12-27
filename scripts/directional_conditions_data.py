"""Stage 21. Validation only, using the unchanged stage-20 models and receipt."""
import gzip
import io
import json

import numpy as np
import torch

import run_directional_replication as prior
from directional_cf_inputs import graphs, frozen, INDEX
from directional_cf_report import pack, unpack
from directional_joint_report import sha
from directional_joint_train import digest, EVAL
from directional_replication import ARMS, SEEDS, TAGS, attach
from dpti_replay import check, dump, snapshot
from run_directional_counterfactual import block
from xgnid.directional_counterfactual import flow_peak
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import encode_original, through_ordered, rebuilt

SOURCE = "e6550a70d7b95e1a9dbe7abcdf7b4ee8720e4b0a"
FIRST = "d80e741a7831e2c8e96ed5a6f3ddd54f593c57ef"
FINAL = "721a015ff82880f33504b9b4e1e1c6abbe4b238a"
SEAL = "98ed1932e5cfafc366d56072a584eb304fced7cba67d3cda19bf1bf7c607689a"
BEST = {42: [65, 117, 101, 127], 43: [144, 147, 107, 105], 44: [150, 150, 137, 132]}
DRAWS, EPS = 8, 1e-7
KEYS = ["config.json", prior.report.ROWS, prior.report.FLAGS, prior.RECEIPT]
KEYS += [f"seed{s}/{name}" for s in SEEDS for name in ("checks.json", "frozen.npz")]


def path(seed, tag):
    return f"evidence/seed{seed}_{tag}.npz"


def upstream(repo):
    keys = prior.report.RESULT
    a = snapshot(repo, "origin", FIRST, prior.OUT, keys)
    b = snapshot(repo, "origin", FINAL, prior.OUT, keys+[prior.RECEIPT])
    seal = b.data(prior.RECEIPT)
    check(sha(seal) == SEAL, "Stage 20 receipt digest")
    raw = {k: a.data(k) for k in keys}
    check(all(b.data(k) == v for k, v in raw.items()) and seal == prior.receipt(raw, SOURCE, FIRST),
          "Stage 20 calculation or GitHub readback changed")
    prior.audit(raw, SOURCE)
    raw[prior.RECEIPT] = seal
    return pack({k: np.frombuffer(raw[k], dtype="u1") for k in KEYS})


def reference(buf):
    # Only already public anonymous evidence. Verify it again at each recount.
    items = unpack(buf)
    check(set(items) == set(KEYS) and all(v.dtype == np.uint8 and v.ndim == 1
                                         for v in items.values()), "Unexpected reference")
    data = {k: v.tobytes() for k, v in items.items()}
    seal = data.pop(prior.RECEIPT)
    check(sha(seal) == SEAL, "Unbound reference")
    meta = json.loads(seal)
    check(meta["passed"] and meta["result_commit"] == FIRST and meta["source_commit"] == SOURCE
          and meta["protocol"] == prior.LOCK and meta["test_reads"] == 0
          and all(sha(v) == meta["sha256"][k] for k, v in data.items()), "Reference drift")
    cfg = json.loads(data["config.json"])
    prior.verify_config(cfg, SOURCE)
    rows = np.loadtxt(io.BytesIO(gzip.decompress(data[prior.report.ROWS])),
                      delimiter=",", skiprows=1, dtype="<i8")
    flags = np.frombuffer(gzip.decompress(data[prior.report.FLAGS]), dtype="u1")
    check(rows.shape == (13446, 7) and len(np.unique(rows[:, 1])) == 13444
          and sha(rows.tobytes()) == cfg["validation_index_sha256"] == INDEX, "Row binding")
    prior.report.validate_flags(cfg, flags, rows)
    refs, swaps = {}, {}
    for seed in SEEDS:
        refs[seed] = json.loads(data[f"seed{seed}/checks.json"])["replay"]
        swaps[seed] = unpack(data[f"seed{seed}/frozen.npz"])
        for i, arm in enumerate(ARMS):
            ref = refs[seed][arm]
            check(ref["best"]["epoch"] == BEST[seed][i] and ref["last"]["epoch"] == 150,
                  "Endpoint drift")
    return cfg, rows, flags, refs, swaps


def permute(d, available, rank):
    """Paired permutations. Filter the same random order within payload strata."""
    n = len(d)
    check(1 <= n <= 20 and len(available) == n and rank >= 0 and
          np.isin(d, [0, 1]).all() and np.isin(available, [0, 1]).all(), "Invalid packet attributes")
    full = available.astype(bool)
    q = np.empty((n, 2*DRAWS), dtype=np.int64)
    for j in range(DRAWS):
        order = np.random.default_rng([2100+j, rank, n]).permutation(n)
        q[:, j] = d[order]
        for mask in (full, ~full):
            q[mask, j+DRAWS] = d[order[mask[order]]]
    check((q.sum(0) == d.sum()).all() and
          (q[full, DRAWS:].sum(0) == d[full].sum()).all(), "Permutation margins")
    flips = (q != d[:, None]).sum(0)
    return q, (flips > 0) & (flips < n)


def design(val, stop):
    v = val.v
    n0 = v["raw"][:, 0, 0].numpy().copy()
    d, available = v["direction"].numpy(), v["x"][:, 3].numpy()
    q = np.empty((len(d), 2*DRAWS), dtype=np.int64)
    moved = np.empty((val.size, 2*DRAWS), dtype=bool)
    filled0, switches = np.empty_like(n0), np.empty_like(n0)
    for i, (start, size, rank) in enumerate(zip(val.starts["n"].tolist(), v["n"].tolist(),
                                                val.groups.tolist())):
        if i % 512 == 0:
            stop()
        sl = slice(start, start+size)
        direction, a = d[sl], available[sl]
        q[sl], moved[i] = permute(direction, a, rank)
        filled0[i] = int(a[direction == 0].sum())
        switches[i] = np.count_nonzero(np.diff(direction))
    return dict(n0=n0, filled0=filled0, switches=switches, changed=moved), q


def validate_index(rows, index):
    check(set(index) == {"n0", "filled0", "switches", "changed"}, "Condition columns")
    n, f, dual = rows[:, 2:5].T
    n0, f0, s, moved = (index[k] for k in ("n0", "filled0", "switches", "changed"))
    check(all(x.shape == n.shape and x.dtype == np.int64 for x in (n0, f0, s))
          and moved.shape == (len(n), 2*DRAWS) and moved.dtype == bool, "Index type")
    check(((0 <= n0) & (n0 <= n) & (0 <= f0) & (f0 <= n0) & (f0 <= f)
           & (f-f0 <= n-n0) & (s >= 0) & (s < n) & (s <= 2*np.minimum(n0, n-n0))).all()
          and np.array_equal(dual, (n0 > 0) & (n0 < n)) and np.array_equal(dual, s > 0),
          "Infeasible condition margins")
    same = (f == 0) | (f == n)
    locked = ((f0 == 0) | (f0 == f)) & ((n0-f0 == 0) | (n0-f0 == n-f))
    check(not moved[(n < 3) | (dual == 0)].any() and not moved[locked, DRAWS:].any()
          and np.array_equal(moved[same, :DRAWS], moved[same, DRAWS:]), "Impossible reassignment")


def load_model(folder, cfg, seed, arm, tag, ref, device):
    src = folder/f"seed{seed}"/"models"/arm/(tag+".pt")
    check(src.is_file() and not src.is_symlink(), f"Missing stage 20 weight {seed}/{arm}/{tag}")
    obj = torch.load(src, map_location="cpu", weights_only=True)
    check(obj["arm"] == arm and obj["epoch"] == ref["epoch"] and
          obj["binding"] == dict(cfg, seed=seed) and digest(obj["state"]) == ref["state_sha256"],
          "Stage 20 model binding or state changed")
    net = JointOrdered(arm, seed)
    net.load_state_dict(obj["state"], strict=True)
    net.requires_grad_(False).eval().to(device)
    frozen(net, ref)
    return net


def native(pred, nll, ref):
    check(sha(pred.tobytes()) == ref["predictions_sha256"]
          and abs(nll.mean(dtype=float)-ref["nll"]) <= 1e-5, "Stage 20 replay disagreement")


@torch.no_grad()
def infer(net, arm, args, y, plan=None, changed=None):
    extra = {}
    if arm == "M4":
        batch, t, edges = args
        trunk = encode_original(net, batch)
        base = net.message(t, "direction_full")
        logs = [through_ordered(net, net, trunk, t, edges, base).logits]
        message = []
        for d in torch.from_numpy(plan.T.copy()).to(y.device):
            raw = rebuilt(t.owner, d, t.ip, len(y))
            check(torch.equal(raw[:, :, 0], t.raw[:, :, 0])
                  and torch.equal(raw.sum(1), t.raw.sum(1)), "Invalid pseudo-group totals")
            m = net.message(t, "direction_full", grouping=(d, raw))
            check(torch.isfinite(m).all(), "Nonfinite message")
            message.append(flow_peak(m-base, t.owner, len(y)) > EPS)
            logs.append(through_ordered(net, net, trunk, t, edges, m).logits)
        z = torch.stack(logs, 1)
        null = ~torch.from_numpy(changed).to(y.device)
        check(torch.allclose(z[:, 1:][null], z[:, :1].expand_as(z[:, 1:])[null],
                             rtol=1e-6, atol=1e-6), "Equivalent assignment changed logits")
        p = z.exp()
        extra["dm"] = torch.stack(message, 1).cpu().numpy()
        extra["dp"] = ((p[:, 1:]-p[:, :1]).abs().amax(2) > EPS).cpu().numpy()
    else:
        z = net(*args)[:, None, :]
    check(z.shape[2] == 8 and torch.isfinite(z).all(), "Malformed log probabilities")
    nll = -z.gather(2, y[:, None, None].expand(-1, z.size(1), 1)).squeeze(-1)
    return dict(pred=z.argmax(2).byte().cpu().numpy(), nll=nll.cpu().numpy(), **extra)


def validate(table, rows, index, refs, tag):
    check(set(table) == {"pred", "nll", "dm", "dp"}, "Replay columns")
    p, l, dm, dp = (table[k] for k in ("pred", "nll", "dm", "dp"))
    n = len(rows)
    check(p.shape == l.shape == (n, 4+2*DRAWS) and p.dtype == np.uint8 and p.max() < 8
          and l.dtype == np.float32 and np.isfinite(l).all() and (l >= 0).all()
          and dm.shape == dp.shape == (n, 2*DRAWS) and dm.dtype == dp.dtype == bool,
          "Invalid scores, responses or shape")
    for i, arm in enumerate(ARMS):
        native(p[:, i], l[:, i], refs[arm][tag])
    null = ~index["changed"]
    check(not dm[null].any() and not dp[null].any() and not ((p[:, 4:] != p[:, 2:3]) & null).any()
          and np.allclose(l[:, 4:][null], np.broadcast_to(l[:, 2:3], null.shape)[null],
                          rtol=1e-6, atol=1e-6), "Null response")
    same = (rows[:, 3] == 0) | (rows[:, 3] == rows[:, 2])
    for x in (p[:, 4:], l[:, 4:], dm, dp):
        check(np.array_equal(x[same, :DRAWS], x[same, DRAWS:]), "Homogeneous payload disagreement")


def sweep(folder, work, cfg, token, val, rows, refs, index, plan, device, stop, mark):
    result = {}
    starts = np.r_[val.starts["n"].numpy(), len(plan)]
    for seed in SEEDS:
        for tag in TAGS:
            outputs = []
            for arm in ARMS:
                stop()
                mark(f"frozen_{seed}_{tag}_{arm}")
                ref = refs[seed][arm][tag]
                model = load_model(folder, cfg, seed, arm, tag, ref, device)
                chunks = []
                for start in range(0, val.size, EVAL):
                    stop()
                    end = min(start+EVAL, val.size)
                    key = sha(dump([token, seed, tag, arm, ref, start, end]))
                    target = work/"blocks"/str(seed)/tag/arm/f"{start:06d}.block"

                    def process():
                        args, y = val.batch(range(start, end), device)
                        return infer(model, arm, args, y, plan[starts[start]:starts[end]],
                                     index["changed"][start:end])

                    chunks.append(block(target, key, process))
                    if len(chunks) % 10 == 0 or end == val.size:
                        print(seed, tag, arm, end, "/", val.size, flush=True)
                frozen(model, ref)
                del model
                table = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
                native(table["pred"][:, 0], table["nll"][:, 0], ref)
                outputs.append(table)
            m4 = outputs[2]
            data = {k: np.column_stack([t[k][:, 0] for t in outputs]+[m4[k][:, 1:]])
                    for k in ("pred", "nll")}
            data.update(dm=m4["dm"], dp=m4["dp"])
            validate(data, rows, index, refs[seed], tag)
            result[path(seed, tag)] = pack(data)
    return result


def prepare(repo, cfg, rows, flags, stop):
    val = graphs(repo, cfg, rows, stop)
    observed, description = attach(val, "val")
    check(description == cfg["grouping"]["val"] and np.array_equal(observed, flags),
          "Stage 20 pseudo-directions changed")
    index, plan = design(val, stop)
    validate_index(rows, index)
    return val, index, plan
