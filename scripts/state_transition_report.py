"""Recount classification, local specificity and intervention effects independently."""
import gzip
import io
import json
import math
import re

import numpy as np

import directional_joint_report as joint
from dpti_replay import LABELS, check, dump
from scales_joint_support import COLUMNS, masks, validate_flags
from state_transition_replay import (ADAM, ARMS, INITIAL, PARAMETERS, PARTS, TAGS, VIEWS,
                                     verify_paths)

TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
FLAGS = "validation/support.i32.gz"
PRIMARY = joint.PRIMARY[:4]+list(TRACES.values())+[FLAGS]+list(PARTS.values())
RESULT = PRIMARY+["summary.json", "report.md", "audit.json"]
CORE = ("B0", "B2", "B3")
CONTROLS = CORE+("B1", "B6")
WEB, RECON = LABELS.index("WebBased"), LABELS.index("Recon")


def intervals(y, group, predictions, reps):
    """Paired group bootstrap. Compare B4 with each reference on identical resamples."""
    count = int(group.max())+1
    gen = np.random.default_rng(42)
    codes = np.stack([8*y+predictions[k]+64*j for j, k in enumerate(ARMS)]).ravel()
    values = np.empty((len(ARMS), reps))
    for i in range(reps):
        w = np.bincount(gen.integers(count, size=count), minlength=count)[group]
        cm = np.bincount(codes, weights=np.tile(w, len(ARMS)), minlength=64*len(ARMS)).reshape(-1, 8, 8)
        denom = cm.sum(1)+cm.sum(2)
        values[:, i] = (2*cm.diagonal(axis1=1, axis2=2)/np.maximum(1, denom)).mean(1)
    scores = dict(zip(ARMS, values))
    return {k: np.percentile(100*(scores["B4"]-scores[k]), [2.5, 97.5]).tolist() for k in CONTROLS}


def strata(rows, flags):
    m = masks(rows, flags)
    out = dict(all=np.ones(len(rows), bool), edges=rows[:, 2] >= 2,
               WebBased=rows[:, 0] == WEB, Recon=rows[:, 0] == RECON)
    for k in ("one", "two", "multi", "ten", "twenty", "other", "empty", "partial", "full",
              "p2", "p3", "mixed2", "full2", "mixed3", "full3", "unique_template"):
        out[k] = m[k]
    for k in ("two", "ten", "twenty", "other"):
        for h in ("empty", "partial", "full"):
            out[k+"_"+h] = m[k] & m[h]
    out["matched"] = m["donor"] & out["edges"]
    return out


def counts(y, pred):
    cm = joint.matrix(y, pred)
    r = joint.metrics(cm)
    return dict(macro_f1=r["macro_f1"], wrong=r["wrong"], f1=r["f1"],
                web_to_recon=int(cm[WEB, RECON]), recon_to_web=int(cm[RECON, WEB]))


def panel(y, predictions, mask):
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    a = y[mask]
    pred = {k: p[mask] for k, p in predictions.items()}
    scores = {k: counts(a, p) for k, p in pred.items()}
    pairs = {k: dict(delta_pp=100*(scores["B4"]["macro_f1"]-scores[k]["macro_f1"]),
                     **joint.paired(a, pred["B4"], pred[k])) for k in CONTROLS}
    return dict(n=n, support=np.bincount(a, minlength=8).tolist(), arms=scores, vs=pairs)


def effect(y, native, changed, shift, mask, threshold):
    n = int(mask.sum())
    if not n:
        return dict(n=0)
    a, b, actual = native[mask], changed[mask], y[mask]
    p, q = a.argmax(1), b.argmax(1)
    delta = (a-b)[np.arange(n), actual]
    tv = np.abs(np.exp(a)-np.exp(b))
    moved = shift[mask] > threshold
    response = tv.max(1) > threshold
    return dict(n=n, support=np.bincount(actual, minlength=8).tolist(),
                write_changed=int(moved.sum()), distribution_changed=int(response.sum()),
                both_changed=int((moved & response).sum()), mean_tv=float(tv.sum(1).mean()/2),
                nll_damage=float(delta.mean()), flips=int((p != q).sum()),
                native=counts(actual, p), intervened=counts(actual, q),
                native_advantage_pp=100*(joint.metrics(joint.matrix(actual, p))["macro_f1"] -
                                         joint.metrics(joint.matrix(actual, q))["macro_f1"]),
                **joint.paired(actual, p, q))


def frozen(blob, y, cuts, pred, ref, threshold):
    with np.load(io.BytesIO(blob), allow_pickle=False) as obj:
        check(sorted(obj.files) == ["scores", "shifts"], "Replay schema")
        scores, shifts = obj["scores"], obj["shifts"]
    check(scores.shape == (len(VIEWS), len(y), 8) and shifts.shape == (len(VIEWS)-1, len(y))
          and scores.dtype == shifts.dtype == np.float32 and np.isfinite(scores).all()
          and np.isfinite(shifts).all() and (shifts >= 0).all(), "Replay dimensions or values")
    scores = scores.astype(np.float64)
    native = scores[0]
    check(np.allclose(np.exp(scores).sum(2), 1, rtol=0, atol=2e-6)
          and np.array_equal(native.argmax(1), pred)
          and abs(float(-native[np.arange(len(y)), y].mean())-ref["nll"]) <= 1e-5,
          "Replay normalization or native predictions")
    support = {"B5": "matched", "cycle": "multi", "identity": "edges", "global": "multi"}
    report = {}
    for j, view in enumerate(VIEWS[1:]):
        active = cuts[support[view]]
        changed = scores[j+1]
        check(np.all(shifts[j, ~active] <= threshold)
              and np.allclose(changed[~active], native[~active], rtol=0, atol=1.e-5),
              "Intervention outside support "+view)
        report[view] = {k: effect(y, native, changed, shifts[j], active & mask, threshold)
                        for k, mask in cuts.items()}
    return report


def verdict(last, tail):
    overall = last["strata"]["all"]["vs"]
    classification = all(overall[k]["delta_pp"] > 0 and tail[k] > 0 for k in CORE)
    stronger = classification and all(last["ci95_pp"][k][0] > 0 for k in CORE)

    def positive(view):
        r = last["frozen"][view]["all"]
        return r["n"] > 0 and r["both_changed"] > 0 and r["nll_damage"] > 0

    usage = all(positive(k) for k in ("identity", "B5", "cycle"))
    multi = last["strata"]["multi"]
    local = multi["n"] > 0 and multi["vs"]["B6"]["delta_pp"] > 0 and positive("global")
    return dict(classification=classification, strong_classification=stronger, condition_used=usage,
                local_advantage=local, recommend_confirmation=classification and usage and local,
                automatic_followup=False)


def recount(files, cfg):
    rows, selected, _, sequences = joint.verify_records(
        files, cfg, arms=ARMS, traces=TRACES, seed_value=42, parameter_counts=PARAMETERS,
        path_check=verify_paths)
    checks = json.loads(files["checks.json"])
    check(checks["initial"] == INITIAL and checks["adam_parameters"] == ADAM
          and checks["preparation_seconds"] == cfg["preparation_seconds"]
          and checks["replay_hashes"] == {p: joint.sha(files[p]) for p in PARTS.values()},
          "Initialization, Adam or intervention drift")
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), dtype="<i4").reshape(len(rows), len(COLUMNS))
    validate_flags(cfg, rows, flags)
    cuts = strata(rows, flags)
    y = rows[:, 0]
    history = json.loads(files["ledger.json"])
    check(0 < cfg["tail"] <= cfg["epochs"], "Invalid tail window")
    tail = {k: float(np.mean([r["arms"][k]["macro_f1"] for r in history[-cfg["tail"]:]])) for k in ARMS}
    tail_pp = {k: 100*(tail["B4"]-tail[k]) for k in CONTROLS}
    endpoints = {}
    for tag in TAGS:
        refs = {k: checks["replay"][k][tag] for k in ARMS}
        for k, ref in refs.items():
            check(re.fullmatch("[0-9a-f]{64}", ref["state_sha256"]), "Model fingerprint")
            selected[k][tag]["nll"] = ref["nll"]
        pred = {k: sequences[k][selected[k][tag]["epoch"]] for k in ARMS}
        endpoints[tag] = dict(
            strata={k: panel(y, pred, m) for k, m in cuts.items()},
            ci95_pp=intervals(y, rows[:, 1], pred, cfg["bootstrap"]),
            frozen=frozen(files[PARTS[tag]], y, cuts, pred["B4"], refs["B4"], cfg["threshold"]))
    updates = cfg["epochs"] * math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"])
    return dict(seed=42, test_reads=0, class_order=LABELS, updates_per_seed_arm=updates,
                total_updates=updates*len(ARMS), adam_parameters=ADAM, arms=selected, tail=tail,
                tail_gain_pp=tail_pp, endpoints=endpoints, decision=verdict(endpoints["last"], tail_pp))


def render(summary):
    last = summary["endpoints"]["last"]
    cuts = last["strata"]
    lines = ["# 第四阶段 · 局部状态条件转移", "",
             "仅 seed42 验证集，主终点为固定末轮。测试集封存。正差表示 B4 较高。", "",
             "|组|起点 %|最佳轮|最佳 %|末轮 %|尾均 %|末轮 NLL|错误|Web F1 %|Recon F1 %|Web→Recon|Recon→Web|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in summary["arms"].items():
        b = r["best"]
        a = cuts["all"]["arms"][k]
        lines.append(f"|{k}|{r['zero']['macro_f1']*100:.5f}|{b['epoch']}|{100*b['macro_f1']:.5f}|"
                     f"{100*a['macro_f1']:.5f}|{100*summary['tail'][k]:.5f}|{r['last']['nll']:.6f}|"
                     f"{a['wrong']}|{100*a['f1'][WEB]:.4f}|{100*a['f1'][RECON]:.4f}|"
                     f"{a['web_to_recon']}|{a['recon_to_web']}|")
    lines.extend(["", "|比较|末轮 pp|组抽样 95% 区间|尾均 pp|最佳 pp|修复|退步|",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for k in CONTROLS:
        p = cuts["all"]["vs"][k]
        lo, hi = last["ci95_pp"][k]
        best = summary["endpoints"]["best"]["strata"]["all"]["vs"][k]["delta_pp"]
        lines.append(f"|B4−{k}|{p['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|"
                     f"{summary['tail_gain_pp'][k]:+.5f}|{best:+.5f}|{p['fixed']}|{p['lost']}|")
    lines.extend(["", "## 末轮分层", "",
                  "每格为 Macro-F1 差（百分点）及修复/退步数。按真实类别分层的两行只给修复/退步。"
                  "其余层固定八类分母，缺类置零。载荷可用性按非空包计。", "",
                  "|层|流数|相对 B0|相对 B2|相对 B3|相对 B6|", "|---|---:|---:|---:|---:|---:|"])
    for label, group in cuts.items():
        cells = []
        for k in CORE+("B6",):
            if group["n"]:
                p = group["vs"][k]
                prefix = "" if label in ("WebBased", "Recon") else f"{p['delta_pp']:+.5f} "
                cells.append(prefix+f"{p['fixed']}/{p['lost']}")
            else:
                cells.append("—")
        lines.append(f"|{label}|{group['n']}|"+"|".join(cells)+"|")
    lines.extend(["", "## 冻结 B4 的角度干预", "",
                  "B5 为同布局跨流错配，cycle 为同流循环错配，identity 取消旋转，global 用全流状态。"
                  "仅统计适用流，正 NLL 损伤表示原条件更好。双包流无法区分局部和全流角度。", "",
                  "|干预|层|流数|写回变化|分布变化|翻转|NLL 损伤|原条件优势 pp|", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for view, effects in last["frozen"].items():
        for label in ("all", "WebBased", "Recon", "two", "ten", "twenty", "other", "empty", "partial", "full"):
            e = effects[label]
            detail = "—|—|—|—|—"
            if e["n"]:
                gain = "—" if label in ("WebBased", "Recon") else f"{e['native_advantage_pp']:+.5f}"
                detail = (f"{e['write_changed']}|{e['distribution_changed']}|{e['flips']}|"
                          f"{e['nll_damage']:+.8f}|{gain}")
            lines.append(f"|{view}|{label}|{e['n']}|{detail}|")
    lines.extend(["", "## 预注册判据", ""])
    for k, label in zip(("classification", "strong_classification", "condition_used", "local_advantage",
                         "recommend_confirmation"), ("分类收益", "强分类证据", "条件使用", "局部优势", "建议另立复验")):
        lines.append("- "+label+("满足" if summary["decision"][k] else "未满足"))
    lines.extend(["", "不自动扩种子或解封测试。区间仅反映验证组抽样波动。"
                  "错配可能带来分布偏移。各端点逐类结果、分层支持及干预细节见 summary.json。", ""])
    return "\n".join(lines).encode()


def rebuild(files, cfg):
    summary = recount(files, cfg)
    result = {k: files[k] for k in PRIMARY}
    result.update({"summary.json": dump(summary), "report.md": render(summary)})
    result["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"],
                                     protocol=cfg["protocol"], prior_results=cfg["prior_results"],
                                     sha256={k: joint.sha(v) for k, v in result.items()},
                                     test_reads=0, seeds=[42], arms=list(ARMS),
                                     paired_order=True, frozen_replay=True, verified_endpoints=2*len(ARMS),
                                     updates_per_seed_arm=summary["updates_per_seed_arm"],
                                     total_updates=summary["total_updates"]))
    return result
