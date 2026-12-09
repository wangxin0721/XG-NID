"""Run one foreground stage, publish it, then verify the exact GitHub result commit."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import traceback

import numpy as np
from filelock import FileLock
from class_candidate_evidence import snapshot
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment
from difficulty import COUNTS, ORDERED, margins, prepare, projection, require, score, table, train_groups
from screen import ARMS, SETTINGS, raw, run, summarize, training

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
BASE = "flow_hard_packet_v1"
PRE = BASE+"_preflight"
SCREEN = BASE+"_screen"
TRAIN_FILE = "train_oof.jsonl.gz"
PRE_FILES = ("binding.json","exit.json","preflight.json","fold_heads.json",TRAIN_FILE,"class_mass.json")
SCREEN_FILES = ("binding.json","exit.json","summary.json","history.json","selected_validation.jsonl.gz",
                "report.md","recovery.pt",*(n+"/best.pt" for n in ARMS),*(n+"/last.pt" for n in ARMS))


def verify_pre(repo, commit, revision):
    v = snapshot(repo,"origin",commit,PRE,PRE_FILES)
    config = v.json("binding.json")
    require(config["revision"]==revision and config["settings"]==SETTINGS and config["ordered_sha256"]==ORDERED
            and v.json("exit.json")["exit_code"]==0, "Wrong preflight binding")
    heads = v.json("fold_heads.json")
    ids,y,x,_ = projection(repo,"train")
    groups = train_groups(repo,ids,y)
    rebuilt,masses = table(ids,y,x,groups,heads)
    actual = v.rows(TRAIN_FILE)
    require(len(actual)==len(rebuilt), "Incomplete OOF export")
    for a,b in zip(actual,rebuilt):
        require(all(a[k]==b[k] for k in ("sample_id","group_id","label","fold","flow_pred"))
                and all(abs(a[k]-b[k])<1e-10 for k in ("margin","weight")), "OOF readback differs")
    saved_mass = v.json("class_mass.json")
    require(len(saved_mass)==8 and all(a["samples"]==b["samples"] and a["class"]==b["class"]
            and abs(a["weight_sum"]-b["weight_sum"])<1e-7 for a,b in zip(saved_mass,masses)), "Class mass differs")
    p = v.json("preflight.json")
    require(p["passed"] and p["formal_updates"]==p["raw_graph_reads"]["test"]==0 and
            p["validation_exact_each"]==COUNTS["val"] and all(p["gradient_probe"][n]["aux_only_packet_gradient_l2"]>0
            for n in ("M1","M2")), "Preflight receipt incomplete")
    return heads,actual


def verify_screen(repo, commit, revision, pre, heads):
    v = snapshot(repo,"origin",commit,SCREEN,SCREEN_FILES)
    bind = v.json("binding.json")
    require(bind["revision"]==revision and bind["preflight_commit"]==pre and v.json("exit.json")["exit_code"]==0,
            "Screen source differs")
    rows = v.rows("selected_validation.jsonl.gz")
    ids,y,x,ordered = projection(repo,"val")
    prob = score(heads["diagnostic_only"],x)
    margin, pred = margins(prob,y),prob.argmax(1)
    require(len(rows)==len(ids), "Validation length differs")
    for i,r in enumerate(rows):
        group = "flow_wrong" if pred[i]!=y[i] else "low_margin_correct" if margin[i]<=.20 else "confident_correct"
        require((r["sample_id"],r["label"],r["predictions"]["Ordered"],r["flow_pred"],r["flow_group"])==
                (ids[i],int(y[i]),ordered[i],int(pred[i]),group) and abs(r["flow_margin"]-margin[i])<1e-10,
                "Validation identity, source or difficulty differs")
    measured = summarize(rows)
    reported = v.json("summary.json")
    require(all(measured[k]==reported[k] for k in measured) and
            reported["updates_each"]==4220 and reported["raw_graph_reads"]["test"]==0, "Summary differs")
    hist = v.json("history.json")
    require([r["epoch"] for r in hist]==list(range(21)) and
            all(r["updates_per_arm"]==211 and r["samples_per_arm"]==107621 for r in hist[1:]), "Incomplete history")
    for n in ARMS:
        epoch = max(range(21),key=lambda i: hist[i]["validation"][n]["macro_f1"])
        require(epoch==reported["best_epochs"][n] and reported["last"][n]==hist[-1]["validation"][n],
                "Selection or final epoch differs")
        training.metrics.check_metric(measured["metrics"][n],hist[epoch]["validation"][n])
    return {"eligible_for_shuffled_control":measured["eligible_for_shuffled_control"],
            "M2_minus_M1_pp":measured["pairs"]["M2-M1"]["delta_pp"],"validation_rows":len(rows)}


def execute(repo, revision, stage):
    folder = PRE if stage=="preflight" else SCREEN
    out = repo/"outputs"/folder
    pub = out/"publication"
    pub.mkdir(parents=True,exist_ok=True)
    scratch = repo/"tmp"/BASE
    scratch.mkdir(parents=True,exist_ok=True)
    pre = None
    heads,rows = None,None
    if stage=="screen":
        pre = (scratch/("preflight-"+revision+".commit")).read_text().strip()
        receipt = snapshot(repo,"origin",pre,PRE,("publication/github_audit.json",)).json("publication/github_audit.json")
        require(receipt["passed"] and receipt["revision"]==revision and receipt["stage"]=="preflight", "Preflight unverified")
        heads,rows = verify_pre(repo,receipt["result_commit"],revision)
        bound = snapshot(repo,"origin",pre,PRE,PRE_FILES)
        previous = snapshot(repo,"origin",receipt["result_commit"],PRE,PRE_FILES)
        require(bound.verified==previous.verified, "Preflight artifacts changed between publications")
    config = {"revision":revision,"ordered_sha256":ORDERED,"stage":stage,"settings":SETTINGS,"preflight_commit":pre}
    if (out/"binding.json").exists():
        require(raw.read(out/"binding.json")==config, "Output already belongs to another code or preflight revision")
    else:
        require(not any(p.name!="publication" for p in out.iterdir()),"Existing unbound output")
        raw.write(out/"binding.json",config)
    remote = subprocess.check_output(["git","remote","get-url","origin"],cwd=repo,text=True).strip()
    env = lfs_environment(repo)
    def publish(tag):
        return publish_snapshot(CODE,repo,pub,env,remote,tag,output_name=folder)
    def stop(signum,frame):
        raise InterruptedError("signal "+str(signum))
    try:
        complete = (out/"exit.json").is_file() and raw.read(out/"exit.json")["exit_code"]==0
        if not complete:
            handlers = {s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
            try:
                if stage=="preflight":
                    heads,rows,masses = prepare(repo)
                    raw.write(out/"fold_heads.json",heads)
                    raw.save_predictions(out/TRAIN_FILE,rows)
                    raw.write(out/"class_mass.json",masses)
                run(repo,repo/"data/processed/CICIoT2023_processed/processed",out,scratch/(stage+"-"+revision),
                    revision,rows,heads,pre,stage=="preflight")
                raw.write(out/"progress.json",{"status":"completed","stage":stage})
                raw.write(out/"exit.json",{"exit_code":0})
            finally:
                for s,h in handlers.items():
                    signal.signal(s,h)
    except (Exception,KeyboardInterrupt):
        raw.write(out/"exit.json",{"exit_code":1,"traceback":traceback.format_exc()})
        publish("interrupted_or_failed")
        raise
    commit = publish("results")
    audit = {"stage":stage,"revision":revision,"result_commit":commit,"passed":True}
    if stage=="preflight":
        verify_pre(repo,commit,revision)
        audit["recomputed_oof_rows"] = COUNTS["train"]
    else:
        audit.update(verify_screen(repo,commit,revision,pre,heads))
    raw.write(pub/"github_audit.json",audit)
    final = publish("audit_receipt")
    check = snapshot(repo,"origin",final,folder,("publication/github_audit.json",))
    require(check.json("publication/github_audit.json")==audit,"Audit commit readback differs")
    if stage=="preflight":
        pointer = scratch/("preflight-"+revision+".commit")
        # Keep the original verified pointer across publish retries and interrupted screens.
        if not pointer.exists():
            temp = pointer.with_suffix(".partial")
            temp.write_text(final+"\n", encoding="ascii")
            os.replace(temp,pointer)
    print("Verified GitHub result commit:",final,flush=True)
    print("Receipt: outputs/"+folder+"/publication/github_audit.json",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo",type=Path)
    parser.add_argument("revision")
    parser.add_argument("stage",choices=("preflight","screen"))
    args = parser.parse_args()
    with FileLock(str(args.repo/"tmp"/(BASE+".lock")),timeout=0):
        execute(args.repo.resolve(),args.revision,args.stage)
