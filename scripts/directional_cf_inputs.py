"""Immutable stage-18 references, matching without labels and frozen validation replays."""
from collections import defaultdict
import gzip
import io
import json

import numpy as np
import torch

import run_directional_joint as previous
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_train import digest, evaluate
from directional_joint_report import RESULT as PRIOR_FILES, sha
from dpti_replay import check, snapshot
from xgnid.directional_joint import JointOrdered
from xgnid.directional_counterfactual import NATIVE, DRAWS

PARENT = "734f529378ffe895aaf0f98c2f5ae7a7be1ae4ae"
FIRST = "a19b60ad4d9716182c10572e8faba79dd3fa89ee"
FINAL = "b961ff2af83a6a83024d025ad91650d98195bb94"
SEAL = "effab8b2f5d059638aff70ce9931e4febc46f9773e4ed5e23d94ddcd9cfe0b3d"
CHECKS = "fedaf2d5be2d127564f87fbca3ac043b293463425184289e6a5d604c7e057508"
INDEX = "bb30fba369f2994325bd67561ef41987b27486a3a915cda0be08b4ba1eec99cb"
BEST = dict(M2=117, M3=139, M4=101, M5=122)
TAGS = ("best", "last")


def prior(repo):
    folder = previous.OUT
    old = snapshot(repo, "origin", FIRST, folder, PRIOR_FILES)
    new = snapshot(repo, "origin", FINAL, folder, PRIOR_FILES+[previous.RECEIPT])
    seal = new.json(previous.RECEIPT)
    check(sha(new.data(previous.RECEIPT)) == SEAL and seal["passed"]
          and seal["result_commit"] == FIRST and seal["source_commit"] == PARENT
          and seal["protocol"] == previous.LOCK and seal["verified_raw_replay"]
          and seal["recomputed_selection_and_paired_metrics"] and seal["test_reads"] == 0,
          "Stage 18 final GitHub receipt")
    data = {k: old.data(k) for k in PRIOR_FILES}
    check(all(new.data(k) == b for k, b in data.items()) and
          seal["sha256"] == {k: sha(b) for k, b in data.items()}
          and sha(data["checks.json"]) == CHECKS, "Stage 18 archive binding")
    previous.audit(data, PARENT)
    cfg = json.loads(data["config.json"])
    rows = np.loadtxt(io.BytesIO(gzip.decompress(data["validation/rows.csv.gz"])),
                      delimiter=",", skiprows=1, dtype="<i8")
    check(sha(rows.tobytes()) == cfg["validation_index_sha256"] == INDEX, "Validation row binding")
    return cfg, rows, data["checks.json"]


def graphs(repo, cfg, rows, stop):
    inputs = Inputs(repo)
    check(inputs.binding == cfg["inputs"], "Original split, order or group drift")
    val = load_packed(inputs, "val", stop)
    v = val.v
    counts = torch.zeros(val.size, dtype=torch.long)
    counts.index_add_(0, torch.arange(val.size).repeat_interleave(v["n"]), v["x"][:, 3].long())
    actual = torch.stack((v["y"], val.groups, v["n"], counts, (v["raw"][:, :, 0] > 0).all(1).long()), 1)
    check(np.array_equal(actual.numpy(), rows[:, :5]), "Validation support drift")
    return val


def load_model(path, cfg, arm, tag, ref, device):
    check(path.is_file() and not path.is_symlink(), "Missing original "+arm+"/"+tag+".pt")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    epoch = BEST[arm] if tag == "best" else 150
    check(obj["arm"] == arm and obj["epoch"] == ref["epoch"] == epoch
          and obj["binding"] == cfg and digest(obj["state"]) == ref["state_sha256"],
          "Wrong checkpoint, state or binding "+arm+"/"+tag)
    model = JointOrdered(arm)
    model.load_state_dict(obj["state"], strict=True)
    model.requires_grad_(False).eval().to(device)
    frozen(model, ref)
    return model


def frozen(model, ref):
    check(not any(m.training for m in model.modules()) and
          all(not p.requires_grad and p.grad is None for p in model.parameters())
          and digest(model.state_dict()) == ref["state_sha256"], "Model state, BN or gradients changed")


def replay(repo, cfg, references, val, device, stop):
    folder = repo/"tmp"/(previous.OUT+"-"+PARENT)/"models"
    models, checks = {}, {}
    for tag in TAGS:
        checks[tag] = {}
        for arm in NATIVE:
            stop()
            ref = references[arm][tag]
            net = load_model(folder/arm/(tag+".pt"), cfg, arm, tag, ref, device)
            pred, nll = evaluate({arm: net}, val, device, stop)[arm]
            digest_pred = sha(pred.numpy().tobytes())
            check(digest_pred == ref["predictions_sha256"] and abs(nll-ref["nll"]) <= 1e-5,
                  "Unmodified forward differs "+arm+"/"+tag)
            frozen(net, ref)
            models[tag, arm] = net
            checks[tag][arm] = dict(epoch=ref["epoch"], predictions_sha256=digest_pred, nll=nll,
                                    state_sha256=ref["state_sha256"])
            print("Verified original replay", tag, arm, ref["epoch"], flush=True)
    return models, checks


def matching_keys(val):
    """Return equality codes only. No label or class predictions enter the matching."""
    structures, payloads, codes = {}, {}, []
    v = val.v
    d, x, ip = (v[k].numpy() for k in ("direction", "x", "ip"))
    for start, size in zip(val.starts["n"].tolist(), v["n"].tolist()):
        part = slice(start, start+size)
        shape = size, d[part].tobytes(), x[part, 3].tobytes()
        message = x[part].tobytes(), ip[part].tobytes()
        far = size >= 6 and bool((d[start+5:start+size] != d[start+4]).any())
        codes.append([structures.setdefault(shape, len(structures)),
                      payloads.setdefault(message, len(payloads)), int(far)])
    return np.asarray(codes, dtype="<i8")


def match(groups, sizes, codes):
    cells = defaultdict(list)
    for i, (layout, _, _) in enumerate(codes):
        if sizes[i] > 1:
            cells[layout].append(i)
    cells = {k: np.asarray(v) for k, v in cells.items()}
    rng = np.random.default_rng(42)
    partners = np.full((len(groups), DRAWS), -1, dtype="<i8")
    for i, (layout, sender, _) in enumerate(codes):
        if sizes[i] == 1:
            continue
        rows = cells[layout]
        pool = rows[(groups[rows] != groups[i]) & (codes[rows, 1] != sender)]
        representatives = np.unique(groups[pool], return_index=True)[1]
        pool = pool[np.sort(representatives)]
        if len(pool) > DRAWS:
            pool = rng.choice(pool, size=DRAWS, replace=False)
        partners[i, :len(pool)] = pool
    return partners


def donor_batches(val, partners, start, end, device):
    """Gather one position-aligned donor sequence per flow, padding unused draws with self."""
    rows = torch.arange(start, end)
    sizes = val.v["n"][rows]
    owners = torch.arange(len(rows)).repeat_interleave(sizes)
    positions = torch.arange(int(sizes.sum()))-(sizes.cumsum(0)-sizes)[owners]
    original = val.starts["n"][rows][owners]+positions
    v = val.v
    for draw in torch.from_numpy(partners[start:end]).T:
        valid = draw >= 0
        selected = torch.where(valid, draw, rows)
        ids = val.starts["n"][selected][owners]+positions
        check(torch.equal(v["n"][selected], sizes) and torch.equal(v["direction"][ids], v["direction"][original])
              and torch.equal(v["x"][ids, 3], v["x"][original, 3])
              and (val.groups[selected[valid]] != val.groups[rows[valid]]).all(), "Illegal donor")
        yield v["x"][ids].to(device), v["ip"][ids].to(device), valid.to(device)
