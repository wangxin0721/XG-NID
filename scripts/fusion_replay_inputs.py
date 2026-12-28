"""Locked public anchors and private, validation-only checkpoint loading."""
import gzip
import io
import json
import platform

import numpy as np
import torch
import torch_geometric

from directional_cf_inputs import INDEX, frozen, graphs
from directional_cf_report import pack, unpack
from directional_joint_report import sha
from directional_joint_train import digest
from dpti_replay import check, dump, snapshot
import run_paired_fusion as prior
from paired_fusion_replay import VIEWS as OLD_VIEWS
from scales_joint_support import structure, validate_flags, COLUMNS
from fusion_replay_probe import ARMS, EPOCH, VIEWS, replay
from xgnid.paired_fusion import PairedOrdered

SOURCE = "3555c8886fd99c35f2e35ee1b4f38ac3ee1ac8f3"
FIRST = "a295cfcfdbcb7a630641935b96f85615c99663a1"
FINAL = "ed231f0db360593e90ddb3422ce3a051fcbf8bc4"
SEAL = "e2c03d57634f05ac868a9b939a143803a55a4045b28cf4dd9909a72b563beb60"
ROWS = "validation/rows.csv.gz"
TRACES = {k:prior.report.TRACES[k] for k in (*ARMS,"M2")}
KEYS = ["config.json", "ledger.json", "checks.json", ROWS, prior.report.FLAGS,
        *TRACES.values(), prior.RECEIPT]
PREVIOUS = [name for tag in EPOCH for arm in ARMS for name in prior.report.PARTS[tag,arm]]
REF = ["reference.npz"]+["prior/"+name for name in PREVIOUS]
# Keep shards small enough for independent GitHub blob readback.
SHARDS = {(tag,k):[f"replay/{tag}_{k}_{j:02d}.npz" for j in range(8)] for tag in EPOCH for k in ARMS}
EVIDENCE = [name for names in SHARDS.values() for name in names]


def anchors(data, seal):
    check(set(data) == set(prior.report.RESULT) and sha(seal) == SEAL
          and seal == prior.receipt(data, SOURCE, FIRST), "Prior publication receipt")
    prior.audit(data, SOURCE)
    subset = {**data, prior.RECEIPT:seal}
    return {"reference.npz":pack({k:np.frombuffer(subset[k], "u1") for k in KEYS}),
            **{"prior/"+k:data[k] for k in PREVIOUS}}


def upstream(repo):
    files = prior.report.RESULT
    a = snapshot(repo, "origin", FIRST, prior.OUT, files)
    b = snapshot(repo, "origin", FINAL, prior.OUT, files+[prior.RECEIPT])
    raw = {k:a.data(k) for k in files}
    check(all(b.data(k) == raw[k] for k in files), "Prior GitHub computation changed")
    return anchors(raw, b.data(prior.RECEIPT))


def reference(files):
    pieces = unpack(files["reference.npz"])
    check(set(pieces) == set(KEYS) and all(v.dtype == np.uint8 and v.ndim == 1 for v in pieces.values()),
          "Unexpected reference files")
    data = {k:v.tobytes() for k,v in pieces.items()}
    seal = data.pop(prior.RECEIPT)
    check(sha(seal) == SEAL, "Wrong prior receipt")
    verified = json.loads(seal)["sha256"]
    data.update({k:files["prior/"+k] for k in PREVIOUS})
    check(all(sha(v) == verified[k] for k,v in data.items()), "Unbound prior bytes")
    cfg, ledger, checks = (json.loads(data[k+".json"]) for k in ("config","ledger","checks"))
    prior.verify_config(cfg, SOURCE)
    rows = np.loadtxt(io.BytesIO(gzip.decompress(data[ROWS])), skiprows=1, delimiter=",", dtype="<i8")
    table = np.frombuffer(gzip.decompress(data[prior.report.FLAGS]), "<i4").reshape(-1,len(COLUMNS))
    check(rows.shape == (13446,7) and sha(rows.tobytes()) == INDEX, "Anonymous rows drift")
    validate_flags(cfg, rows, table)
    traces = {k:np.frombuffer(gzip.decompress(data[path]), "u1").reshape(41,len(rows))
              for k,path in TRACES.items()}
    refs = checks["replay"]
    old = {}
    for tag,epoch in EPOCH.items():
        for k in ARMS:
            ref = refs[k][tag]
            check(ref["epoch"] == epoch and ref["predictions_sha256"] == sha(traces[k][epoch].tobytes()),
                  "Endpoint mismatch")
            parts = [unpack(data[name]) for name in prior.report.PARTS[tag,k]]
            old[tag,k] = {key:np.concatenate([piece[key] for piece in parts]) for key in ("pred","nll")}
    return cfg, rows, table, traces, ledger, refs, old


def model(path, cfg, arm, tag, ref, device):
    check(path.is_file() and not path.is_symlink(), "Missing original weight "+arm+"/"+tag)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(obj["arm"] == arm and obj["epoch"] == ref["epoch"] == EPOCH[tag] and obj["binding"] == cfg
          and digest(obj["state"]) == ref["state_sha256"], "Wrong original weight, epoch or configuration")
    net = PairedOrdered(arm, 42)
    net.load_state_dict(obj["state"], strict=True)
    net.requires_grad_(False).eval().to(device)
    frozen(net, ref)
    return net


def split(files, tag, k, result):
    names = SHARDS[tag,k]
    for name, ids in zip(names, np.array_split(np.arange(len(result["scores"])),len(names))):
        files[name] = pack({field:array[ids] for field,array in result.items()})


def read(files, tag, arm, rows, table, ref, old):
    names = SHARDS[tag,arm]
    pieces = [unpack(files[name]) for name in names]
    from fusion_replay_probe import STATS
    for ids, part in zip(np.array_split(np.arange(len(rows)),len(names)), pieces):
        check(set(part) == {"scores","stats"} and part["scores"].shape == (len(ids),len(VIEWS),8)
              and part["stats"].shape == (len(ids),len(STATS))
              and all(x.dtype == np.float32 and np.isfinite(x).all() for x in part.values()), "Shard schema")
    scores, stats = (np.concatenate([item[key] for item in pieces]) for key in ("scores","stats"))
    check(np.allclose(np.exp(scores.astype(float)).sum(2), 1., rtol=0, atol=1.e-6)
          and (scores <= 0).all() and (stats[:, :6] >= 0).all() and (stats[:, 7:] >= 0).all()
          and stats[:, :2].max() <= 1.00001 and np.abs(stats[:, 6]).max() <= 1.00001
          and stats[:, -1].max() < 2.e-6, "Invalid probabilities or diagnostic range")
    p = scores.argmax(2).astype("u1")
    loss = -scores[np.arange(len(rows)), :, rows[:,0]].astype(float)
    j = VIEWS.index(arm.lower())
    check(sha(p[:,j].tobytes()) == ref["predictions_sha256"]
          and abs(loss[:,j].mean()-ref["nll"]) <= 1.e-5, "Native predictions or NLL drift")
    links = {"ii":arm.lower(), "off":"off", "ij":"donor_"+arm.lower(), "additive":"add_"+arm.lower()}
    if arm == "Pair":
        links.update(Row="row", Uniform="flat_pair")
    for view, name in links.items():
        i, v = OLD_VIEWS[arm].index(view), VIEWS.index(name)
        check(np.array_equal(p[:,v], old["pred"][:,i])
              and np.allclose(loss[:,v], old["nll"][:,i], rtol=1.e-5, atol=1.e-5),
              "Historical replay mismatch "+arm+"/"+name)
    unsupported = table[:, -2] == np.arange(len(rows))
    for key, mask in (("single", rows[:,2]<3), ("roll", rows[:,2]<4),
                      ("donor",unsupported), ("add",unsupported)):
        for mode in ("row","pair"):
            check(np.array_equal(scores[mask,VIEWS.index(key+"_"+mode)], scores[mask,VIEWS.index(mode)]),
                  "Unsupported intervention "+key)
    check(not stats[rows[:,2]<3,8].any() and not stats[rows[:,2]<4,9].any(), "Short-flow response")
    return scores, stats


def calculate(repo, work, cfg, files, stop, mark):
    binding, rows, table, _, _, refs, _ = reference(files)
    paths = repo/"tmp"/(prior.OUT+"-"+SOURCE)/"models"
    check(torch.cuda.is_available(), "Original CUDA inference required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = dict(torch=str(torch.__version__), pyg=str(torch_geometric.__version__), numpy=str(np.__version__),
               python=platform.python_version(), gpu=torch.cuda.get_device_name(device),
               cuda=str(torch.version.cuda), tf32=False, deterministic_warn_only=True)
    nets = {}
    for tag in EPOCH:
        for arm in ARMS:
            stop()
            nets[tag,arm] = model(paths/arm/(tag+".pt"), binding, arm, tag, refs[arm][tag], device)
    mark("validation_only")
    val = graphs(repo, binding, rows, stop)
    plan, desc = structure(val, stop, True)
    check(np.array_equal(plan.table, table) and desc == binding["support"]["val"], "Layout or donor mismatch")
    files["environment.json"] = dump(env)
    token = sha(dump([cfg, env, SEAL, INDEX, desc]))
    for (tag,k), net in nets.items():
        mark(tag+"_"+k)
        result = replay(net, val, table, refs[k][tag], device, work/"blocks"/tag/k, token, stop)
        split(files, tag, k, result)
    return files
