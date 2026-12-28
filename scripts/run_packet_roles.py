"""Stage 24 CPU-only identifiability preflight on the pinned training graphs."""
import json
import os
from pathlib import Path
import platform
import re
import sys

from filelock import FileLock, Timeout
import numpy as np
import torch
import torch_geometric
from torch_geometric.data import Batch

import conditional_pair_inputs as inp
import packet_role_data as data
import packet_role_report as report
import run_directional_residual as prior
from directional_joint_train import digest
from directional_loo_checks import fingerprint
from directional_loo_preflight import COLUMN_SHA
from dpti_replay import check, dump, LABELS, snapshot
from launch_directional_joint import publish_run
from packet_role_checks import mechanics
from packet_role_ordered import observe
from run_directional_counterfactual import block
from xgnid.directional_joint import JointOrdered
from xgnid.packet_roles import ALL, FLAGS, EPS, TOL

sha = inp.sha
LOCK = "9c4ed15b358ac936e8e5810719e880ed15b6829f"
SOURCE = "a2fb56df7e369a5258ced1546ea1752aac516496"
PARENT_LOCK = "40db18b0ec46ad07f41a90e51c6f83dd4898a7e1"
FIRST = "a3b9e10a27e79a313d1d194cc35cfc9411e22862"
FINAL = "9fda777f80a68be7564f48e80c6d9d2c81a4454a"
SEAL = "5e9cc100a945a02db26892bca5f7cb2cd9648306f335a0fbbd74ab72d4885e78"
BINDING = "9929df0e4b63aba99fab036353213750bc7d197d84312a09ae37098fe6901032"
STATE = prior.STATE
OUT = "packet_roles_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=PARENT_LOCK,
                prior_snapshot=FIRST, prior_results=FINAL, prior_receipt_sha256=SEAL,
                state_sha256=STATE, binding_sha256=BINDING, equivalent_source=prior.M2_SOURCE,
                arm="M2", seed=42, epoch=150, device="cpu", threads=1, batch=128,
                graph_partitions=["train"], rows=107621, packets=1170720, edges=1063099,
                groups=107575, class_order=LABELS, class_counts=inp.COUNT,
                cohort=inp.COHORT, order=prior.ORDER, split=inp.SPLIT, manifest=inp.MANIFEST,
                fold_rows=[64658,21323,21640], fold_groups=[64630,21310,21635],
                threshold=EPS, tolerance=TOL, updates=0, validation_reads=0, test_reads=0,
                automatic_followup=False, fitting=False, columns_sha256=COLUMN_SHA,
                flags=list(ALL), roles=list(FLAGS), anchors="A", evaluate=["B","C"],
                minimum_groups=2, probabilities=[.25,.5,.75], flow_fields=report.FIELDS,
                bag_fields=data.TABLE, status=["unknown","non_tcp","tcp","quarantined","malformed"])


def schema():
    columns = Path(__file__).resolve().parents[1]/"docs/flow_context_source_preflight_v1_columns.json"
    words = json.loads(columns.read_bytes())
    check(len(words)==82 and sha("|".join(words).encode())==COLUMN_SHA
          and words[30:46]==[d+"_"+f.lower()+"_packets" for d in ("src2dst","dst2src") for f in ALL]
          and words[77:]==["proto_1","proto_2","proto_6","proto_17","proto_58"], "Flow field mapping")


def upstream(repo):
    names = ["config.json","audit.json"]
    folder = "residual_joint_v1"
    a = snapshot(repo,"origin",FIRST,folder,names)
    b = snapshot(repo,"origin",FINAL,folder,names+[RECEIPT])
    raw = b.data(RECEIPT)
    check(sha(raw)==SEAL, "Stage 23 receipt")
    seal = json.loads(raw)
    check(seal["passed"] and seal["result_commit"]==FIRST and seal["recomputed_from_evidence"]
          and len(seal["sha256"])==33, "Prior final binding")
    contents = {k:a.data(k) for k in names}
    check(all(b.data(k)==v and sha(v)==seal["sha256"][k] for k,v in contents.items()), "Snapshot changed")
    cfg, audit = [json.loads(contents[k]) for k in names]
    check(audit["passed"] and audit["sha256"]=={k:v for k,v in seal["sha256"].items() if k!="audit.json"}
          and audit["verified_endpoints"]==seal["verified_endpoints"]==36
          and cfg["split"]==inp.SPLIT and cfg["manifest"]==inp.MANIFEST
          and sha(json.dumps(dict(cfg,seed=42),sort_keys=True).encode())==BINDING
          and all(z["source_commit"]==SOURCE and z["protocol"]==PARENT_LOCK and z["test_reads"]==0
                  for z in (seal,audit,cfg)), "Stage 23 calculation audit")


def model(repo):
    path = repo/"tmp"/("residual_joint_v1-"+SOURCE)/"seed42/models/M2/last.pt"
    if not path.exists() and not path.is_symlink():
        return prior.model(repo), prior.M2_SOURCE
    check(path.is_file() and not path.is_symlink(), "Unsafe checkpoint")
    obj = torch.load(path,map_location="cpu",weights_only=True)
    check(obj["epoch"]==150 and obj["arm"]=="M2" and digest(obj["state"])==STATE
          and sha(json.dumps(obj["binding"],sort_keys=True).encode())==BINDING, "Wrong stage 23 endpoint")
    net = JointOrdered("M2",42)
    net.load_state_dict(obj["state"],strict=True)
    net.requires_grad_(False).eval()
    check(fingerprint(net)==STATE,"Endpoint drift")
    return net, SOURCE


def progress(work):
    return {key:len(list((work/key).glob("*.block"))) for key in ("inputs","responses")}


def raw_batch(reader, indices, meta):
    entries = [reader.rows[i] for i in indices]
    check(all(r["partition"]=="train" for r in entries), "Outside train")
    batch = Batch.from_data_list([reader.load(r) for r in entries])
    check(list(batch.sample_id)==[r["sample_id"] for r in entries]
          and np.array_equal(batch.y.view(-1).numpy(),meta["label"][indices]),"Training row alignment")
    return batch


def sweep(work,cfg,reader,meta,net,stop,mark):
    check(len(reader.rows)==cfg["rows"] and fingerprint(net)==cfg["state_sha256"],"Scan binding")
    token = sha(dump(cfg))
    def chunks(stage,indices,process,stamp):
        mark(stage)
        out = []
        for start in range(0,len(indices),cfg["batch"]):
            stop()
            part = indices[start:start+cfg["batch"]]
            key = sha(dump([token,stage,stamp,start,[reader.rows[i]["sample_id"] for i in part]]))
            target = work/stage/f"{start:06d}.block"
            def compute():
                return process(raw_batch(reader,part,meta),part)
            out.append(block(target,key,compute))
            if start%4096==0 or start+len(part)==len(indices):
                print(stage,start+len(part),"/",len(indices),flush=True)
        return {k:np.concatenate([v[k] for v in out]) for k in out[0]} if out else {}

    x = chunks("inputs",np.arange(cfg["rows"]),lambda b,ids:data.private_features(b),"raw")
    x.update(meta)
    mark("A_extreme_anchors_and_anonymous_bags")
    events,table,delta = data.construct(x,stop)
    stop()
    ends = x["n"].cumsum()
    starts = ends-x["n"]
    selected = np.flatnonzero(x["fold"]!=0)
    def compare(batch,ids):
        p = np.concatenate([np.arange(starts[i],ends[i]) for i in ids])
        check(np.array_equal(batch["packet"].ptr.diff().numpy(),x["n"][ids]), "Replay packet count")
        return observe(net,batch,delta[p])
    readouts = chunks("responses",selected,compare,sha(delta.tobytes()))
    check(fingerprint(net)==cfg["state_sha256"], "Unexpected model, BN or gradient change")
    out = {k:x[k] for k in data.META+["bad","present"]}
    out.update(events)
    for name in data.READOUT:
        values = np.zeros(cfg["rows"],dtype="u1")
        if len(selected):
            values[selected] = readouts[name]
        out[name] = values
    return report.export(out,table)


def compute(repo,work,rev,stop,mark):
    torch.set_num_threads(1)
    mark("stage23_receipt_and_schema")
    schema()
    upstream(repo)
    stop()
    mark("enumeration_and_autograd")
    result = mechanics()
    mark("frozen_M2_train_graphs_only")
    net, origin = model(repo)
    reader, meta = prior.cohort(repo)
    cfg = dict(protocol(rev), probe_source=origin, environment=dict(torch=str(torch.__version__),
          pyg=str(torch_geometric.__version__),numpy=str(np.__version__),python=platform.python_version()))
    files = {"config.json":dump(cfg),"mechanics.json":dump(result)}
    files.update(sweep(work,cfg,reader,meta,net,stop,mark))
    stop()
    mark("recount")
    return report.rebuild(files,cfg)


def audit(files,rev):
    torch.set_num_threads(1)
    schema()
    cfg = json.loads(files["config.json"])
    locked = protocol(rev)
    check(set(cfg)==set(locked)|{"environment","probe_source"} and all(cfg[k]==v for k,v in locked.items())
          and cfg["probe_source"] in (SOURCE,prior.M2_SOURCE)
          and set(cfg["environment"])=={"python","torch","pyg","numpy"}, "Protocol drift")
    observed = json.loads(files["mechanics.json"])
    expected = mechanics()
    check(set(observed)==set(expected) and all(abs(observed[k]-v)<=TOL if type(v)==float else observed[k]==v
          for k,v in expected.items()), "Synthetic oracle mismatch")
    check(report.rebuild(files,cfg)==files,"Anonymous recount mismatch")


def receipt(files,rev,first):
    check(re.fullmatch("[0-9a-f]{40}",first),"Incomplete result revision")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL,
           result_commit=first, graph_partitions=["train"], train_rows=107621, state_sha256=STATE,
           updates=0, validation_reads=0, test_reads=0, recomputed_from_evidence=True,
           synthetic_repeated=True, sha256={k:sha(files[k]) for k in report.RESULT}))


def main(repo,rev):
    check(re.fullmatch("[0-9a-f]{40}",rev),"Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")),timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 24 preflight detected. Duplicate skipped.",flush=True)
        return
    try:
        print("Stage 24 PID",os.getpid(),"revision",rev,flush=True)
        publish_run(repo,rev,sys.modules[__name__],compute,report.RESULT,receipt,progress)
    finally:
        lock.release()


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
