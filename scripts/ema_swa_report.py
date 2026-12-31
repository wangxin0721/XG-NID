"""Recompute all five endpoints, including a chronological plurality tie break."""
import gzip
import json
import math
import re

import numpy as np
import torch

import directional_joint_report as joint
from directional_joint_train import order_sha
from dpti_replay import check, dump, LABELS
from ema_swa_train import ARMS, PARAMETERS, SCORES, TAGS, TRACES, verify_init
from pair_final_design import ADAM, verify_probes
from row_replication_report import ROWS, verify_seed

PRIMARY = ("config.json", "ledger.json", "checks.json", "averages.json", ROWS,
           *TRACES.values(), *SCORES.values())
RESULT = (*PRIMARY, "summary.json", "report.md", "audit.json")
METHODS = (*TAGS, "vote")
PAIRS = [(k+"."+t, k+"."+u) for k in ARMS for i, t in enumerate(METHODS) for u in METHODS[:i]]
PAIRS += [("Pair."+t, "M2."+t) for t in METHODS]


def vote(pred):
    columns = np.arange(pred.shape[1])
    counts = np.zeros((len(columns), 8), np.int64)
    for p in pred:
        counts[columns, p] += 1
    top = counts.max(axis=1)
    result = pred[0].copy()
    for p in pred:
        pick = counts[columns, p] == top
        result[pick] = p[pick]
    return result


def bootstrap(rows, preds, cfg):
    y, group = rows.T[:2]
    count = int(group.max())+1
    rng = np.random.default_rng(cfg["group_seed"])
    codes = np.stack([8*y+p+64*i for i, p in enumerate(preds.values())]).ravel()
    out = np.empty((len(preds), cfg["bootstrap"]))
    for i in range(cfg["bootstrap"]):
        mult = np.bincount(rng.integers(count, size=count), minlength=count)[group]
        cm = np.bincount(codes, weights=np.tile(mult, len(preds)),
                         minlength=len(preds)*64).reshape(-1, 8, 8)
        f = 2*cm.diagonal(axis1=1, axis2=2)/np.maximum(1, cm.sum(1)+cm.sum(2))
        out[:, i] = f.mean(1)
    return dict(zip(preds, out))


def tail_stats(y, history, trace, k, tail):
    pred = trace[-tail:]
    scores = np.array([r["arms"][k]["macro_f1"]*100 for r in history[-tail:]])
    flips = (pred != trace[-tail-1:-1]).mean(axis=1)
    return dict(mean_pct=float(scores.mean()), std_pct=float(scores.std()),
                max_drawdown_pp=float(np.max(np.maximum.accumulate(scores)-scores)),
                mean_flip_rate=float(flips.mean()), flip_rates=flips.tolist(),
                persistent_errors=int((pred != y).all(axis=0).sum()),
                sometimes_wrong=int((pred != y).any(axis=0).sum()))


def signature(s):
    return re.fullmatch("[a-f0-9]{64}", s) is not None


def verify_averages(cfg, k, proof, history, checks):
    n = cfg["inputs"]["train"]["size"]
    b, end = math.ceil(n/cfg["batch"]), cfg["epochs"]
    window = list(range(end-cfg["tail"]+1, end+1))
    check(proof["window"] == window and proof["adam"] == ADAM[k], "Snapshot or Adam budget")
    verify_probes(k, checks["gradients"][k])
    for epoch, row in enumerate(history):
        item = row["arms"][k]
        check(item["ema_steps"] == epoch*b and signature(item["ema_sha256"])
              and ("tail_state_sha256" in item) == (epoch in window), "EMA or tail timeline")
        if epoch in window:
            check(signature(item["tail_state_sha256"]), "Missing tail hash")
    for tag, ref in checks["replay"][k].items():
        if ref["epoch"] in window:
            check(history[ref["epoch"]]["arms"][k]["tail_state_sha256"] == ref["state_sha256"],
                  "Tail member differs from native checkpoint")
    for tag in ("ema", "swa"):
        entry = proof[tag]
        check(entry["epoch"] == end and entry["partition"] == "train" and entry["count"] == n
              and entry["order"] == order_sha(torch.arange(n)) and entry["batches"] == [b]*8
              and entry["parameters_before"] == entry["parameters_after"]
              and all(signature(entry[j]) for j in ("parameters_before", "buffers", "state_sha256")),
              "BN calibration or parameter drift")
    check(proof["ema"]["parameters_before"] == history[-1]["arms"][k]["ema_sha256"],
          "EMA snapshot drift")


def recount(files, cfg):
    check(files["config.json"] == dump(cfg), "Config binding")
    history, rows, selected, _, traces = verify_seed(
        files, cfg, arms=ARMS, traces=TRACES, parameters=PARAMETERS, check_init=verify_init)
    checks = json.loads(files["checks.json"])
    proof = json.loads(files["averages.json"])
    y = rows[:, 0]
    endpoints, preds, arms = {}, {}, {}
    for k in ARMS:
        verify_averages(cfg, k, proof[k], history, checks)
        arms[k] = dict(zero=selected[k]["zero"], best_epoch=selected[k]["best"]["epoch"],
                       tail=tail_stats(y, history, traces[k], k, cfg["tail"]))
        for t in METHODS:
            name = k+"."+t
            if t == "vote":
                p = vote(traces[k][-cfg["tail"]:])
                nll, epoch = None, None
            else:
                scores = np.frombuffer(gzip.decompress(files[SCORES[k, t]]), "<f4").reshape(len(y), 8)
                p = scores.argmax(1).astype("u1")
                nll = float(-scores[np.arange(len(y)), y].astype("f8").mean())
                native = t in ("last", "best")
                ref = checks["replay"][k][t] if native else proof[k][t]
                epoch = ref["epoch"]
                check(np.isfinite(scores).all() and np.max(np.abs(np.exp(scores.astype("f8")).sum(1)-1)) < 1e-5
                      and abs(nll-ref["nll"]) <= 1e-5 and joint.sha(p.tobytes()) == ref["predictions_sha256"]
                      and (not native or np.array_equal(p, traces[k][epoch])), "Validation score mismatch")
            preds[name] = p
            cm = joint.matrix(y, p)
            endpoints[name] = dict(**joint.metrics(cm), epoch=epoch, val_nll=nll,
                                   accuracy=float(cm.trace()/len(y)), inferences=cfg["tail"] if t == "vote" else 1,
                                   web_recon=[int(cm[1, 3]), int(cm[3, 1])],
                                   benign_spoof=[int(cm[0, 2]), int(cm[2, 0])])
    samples = bootstrap(rows, preds, cfg)
    contrasts = {}
    for a, b in PAIRS:
        contrasts[a+"-"+b] = dict(delta_pp=100*(endpoints[a]["macro_f1"]-endpoints[b]["macro_f1"]),
                                  group_ci95_pp=np.percentile(100*(samples[a]-samples[b]), [2.5, 97.5]).tolist(),
                                  **joint.paired(y, preds[a], preds[b]))
    return dict(arms=arms, endpoints=endpoints, comparisons=contrasts, class_order=LABELS,
                subgroups=joint.panels(rows, preds, pairs=PAIRS), updates_per_arm=history[-1]["updates"],
                seed=cfg["seed"], validation=len(y), test_reads=0, final_model=None)


def render(summary, cfg):
    lines = ["# M2 与原版 Pair 训练稳定性", "",
             "固定 seed42 的验证结果。测试集封存，不选最终模型。每臂仅训练一次。", "",
             "|模型|起点 %|最佳轮|尾段均值 %|标准差 pp|最大回撤 pp|平均翻转 %|持续错误|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in summary["arms"].items():
        v = r["tail"]
        lines.append(f"|{k}|{100*r['zero']['macro_f1']:.5f}|{r['best_epoch']}|{v['mean_pct']:.5f}|"
                     f"{v['std_pct']:.5f}|{v['max_drawdown_pp']:.5f}|{100*v['mean_flip_rate']:.5f}|"
                     f"{v['persistent_errors']}|")
    lines += ["", f"尾段取末 {cfg['tail']} 轮。均值是逐轮 Macro-F1 的算术平均。硬投票平票时取最近的并列类。",
              "", "|方法|轮次|Macro-F1 %|Accuracy %|错误|验证 NLL|Web ↔ Recon|Benign ↔ Spoofing|推理次数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in summary["endpoints"].items():
        nll = "—" if r["val_nll"] is None else f"{r['val_nll']:.6f}"
        lines.append(f"|{k}|{r['epoch'] or '—'}|{100*r['macro_f1']:.5f}|{100*r['accuracy']:.5f}|"
                     f"{r['wrong']}|{nll}|{r['web_recon']}|{r['benign_spoof']}|{r['inferences']}|")
    lines += ["", "|配对差|差值 pp|组抽样 95% 区间 pp|修复|退步|错类切换|",
              "|---|---:|---:|---:|---:|---:|"]
    for k, r in summary["comparisons"].items():
        lo, hi = r["group_ci95_pp"]
        lines.append(f"|{k}|{r['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|"
                     f"{r['fixed']}|{r['lost']}|{r['wrong_switch']}|")
    lines += ["", "主比较为每臂 EMA、SWA 各自相对末轮的变化。替代最佳单点需另看相对 best 的差值。",
              "验证集参与选轮。区间仅描述固定预测的组抽样波动，未校正选模、多重比较或初始化。"
              "逐类分数、混淆矩阵和分层见 summary.json。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    out = {k: files[k] for k in PRIMARY}
    summary = recount(out, cfg)
    out["summary.json"] = dump(summary)
    out["report.md"] = render(summary, cfg)
    out["audit.json"] = dump(dict(source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                  passed=True, test_reads=0, total_updates=len(ARMS)*summary["updates_per_arm"],
                                  calibration_passes=4, single_models=8, final_model=None,
                                  sha256={k: joint.sha(v) for k, v in out.items()}))
    return out
