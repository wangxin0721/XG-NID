"""Recount the registered four-arm experiment from anonymous public data only."""
import gzip
import json
import math
import re

import numpy as np

import directional_joint_report as joint
from dpti_replay import check, dump, LABELS
from paired_fusion_report import COMMON, FLAGS
from directional_replication_report import BASE42
from scales_joint_support import COLUMNS, validate_flags
from row_replication_replay import ARMS, PARTS, SEEDS, TAGS, PAIRS
import row_replication_stats as stats

INITIAL = {
    42:(COMMON, BASE42[1]),
    43:("d0c710e35ee594684d6ebc1f435ddc6e3eb800221b29d2f9b317f244c1204956",
        "1be59ef5796b36ec29dffcb67938ee5d58b25ec0253be098233ba2ce3b50afab"),
    44:("36f8d3dbfeb6fc613a9262253ccbcc87aa53d5cbb6535b2410612019b24fa082",
        "a5415e843e6f9df4f17b31ed99b0eb811c641d5f893f38264092abae8a0a3021")}
PARAMETERS = {k:869000 for k in ARMS}
ROWS = "validation/rows.csv.gz"
TRACES = {k:"validation/"+k+".u8.gz" for k in ARMS}
MEMBERS = ["ledger.json","checks.json",*TRACES.values(),*(p for group in PARTS.values() for p in group)]
PRIMARY = ["config.json",ROWS,FLAGS]+[f"seed{s}/{name}" for s in SEEDS for name in MEMBERS]
RESULT = PRIMARY+[f"seed{s}/metrics.json" for s in SEEDS]+["summary.json","report.md","audit.json"]


def verify_init(seed, init):
    check((init["common"],init["message"]) == INITIAL[seed] and init["parameters"]==PARAMETERS,
          "Initial weights or capacity differ from fixed arm definitions")


def verify_updates(arm, probes):
    changes = [p["fusion_update"] for p in probes]
    check(len(changes)==3 and all(len(c)==9 and 0<=c[0]<=2048 and all(0<=v<=32 for v in c[1:])
                                  for c in changes), "Fusion update schema")
    if arm=="M2":
        check(not np.any(changes), "M2 bypass updated")
    else:
        check(changes[0][0]>0 and not any(changes[0][1:]) and min(changes[-1])>0,
              "Unexpected zero-init or inactive channel path")


def collect(files, race, replay, conditions, frozen, *, traces=TRACES, members=MEMBERS):
    item = joint.evidence(race,replay,conditions,race.binding["preparation_seconds"],traces=traces)
    check(json.loads(item.pop("config.json"))==race.binding, "Seed binding")
    rows = item.pop(ROWS)
    check(files.setdefault(ROWS,rows)==rows, "Validation cohort changed")
    item.update(frozen)
    check(set(item)==set(members), "Missing per-seed artifacts")
    files.update({f"seed{race.seed_value}/{k}":v for k,v in item.items()})


def verify_seed(item, binding, *, arms, traces, parameters, check_init):
    """Check the same timing, initialization, optimizer and replay fields in both cohorts."""
    ledger, checks = (json.loads(item[k]) for k in ("ledger.json","checks.json"))
    seed = binding["seed"]
    check_init(seed, checks["initial"])
    check(checks["preparation_seconds"]==binding["preparation_seconds"] and
          all(math.isfinite(checks["seconds"][k]) and checks["seconds"][k]>=0
              and checks["extra_peak_bytes"][k]>=0 for k in arms), "Invalid timing data")
    for k in arms:
        verify_updates(k,checks["gradients"][k])
        for tag in TAGS:
            check(re.fullmatch("[a-f0-9]{64}",checks["replay"][k][tag]["state_sha256"]),
                  "Invalid state signature")
    return (ledger, *joint.verify_records(item,binding,arms=arms,traces=traces,
                                         seed_value=seed,parameter_counts=parameters))


def recount(files,cfg):
    check(files["config.json"]==dump(cfg) and cfg["seeds"]==list(SEEDS), "Run binding")
    table = np.frombuffer(gzip.decompress(files[FLAGS]),dtype="<i4").reshape(-1,len(COLUMNS))
    runs, predictions = {}, {}
    for seed in SEEDS:
        binding = dict(cfg,seed=seed)
        item = {k:files[f"seed{seed}/{k}"] for k in MEMBERS}
        item.update({"config.json":dump(binding), ROWS:files[ROWS]})
        ledger, rows, selected, best, traces = verify_seed(
            item, binding, arms=ARMS, traces=TRACES, parameters=PARAMETERS, check_init=verify_init)
        validate_flags(cfg,rows,table)
        for k in ARMS:
            if cfg["epochs"]>=40:
                selected[k]["epoch40"] = joint.metrics(joint.matrix(rows[:,0],traces[k][40]))
        endpoints = {}
        for tag in TAGS:
            pred = {}
            for k in ARMS:
                point = selected[k][tag]
                point["val_nll"] = ledger[point["epoch"]]["arms"][k]["val_nll"]
                predictions[seed,tag,k] = pred[k] = best[k] if tag=="best" else traces[k][-1]
            endpoints[tag] = stats.endpoint(item,tag,rows,table,pred,selected)
        runs[str(seed)] = dict(seed=seed,arms=selected,endpoints=endpoints,
                               tail=stats.tail_statistics(rows,ledger,traces,cfg["tail"]))
    comparisons = stats.combine(rows,runs,predictions,cfg["bootstrap"])
    per_arm = {k:{tag:stats.describe([100*r["arms"][k][tag]["macro_f1"] for r in runs.values()])
                  for tag in TAGS} for k in ARMS}
    n = rows[:,2]
    support = {name:np.bincount(rows[mask,0],minlength=8).tolist() for name,mask in
               (("no10",n!=10),("no20",n!=20),("no10_20",(n!=10)&(n!=20)))}
    summary = dict(seeds=list(SEEDS),class_order=LABELS,arm_scores_pct=per_arm,
        paired=comparisons,assessment=stats.verdict(comparisons,runs),remaining_counts=support,
        updates_per_seed_arm=cfg["epochs"]*math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"]))
    return summary,runs


def render(summary, runs):
    lines = ["# Row 三种子联合训练", "",
             "固定末轮为主终点。最佳轮来自验证集，尾窗含最后 30 轮。种子顺序为 42、43、44，测试集封存。", "",
             "|种子|组|初始 %|40 轮 %|最佳轮|最佳 %|末轮 %|末轮错|尾均 %|尾标准差 pp|翻转率 %|重复翻转流|最大降幅 pp|训练秒|增量 MiB|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,r in runs.items():
        for k,x in r["arms"].items():
            t = r["tail"]["arms"][k]
            early = f"{100*x['epoch40']['macro_f1']:.5f}" if "epoch40" in x else "—"
            lines.append(f"|{seed}|{k}|{100*x['zero']['macro_f1']:.5f}|{early}|{x['best']['epoch']}|"
                         f"{100*x['best']['macro_f1']:.5f}|{100*x['last']['macro_f1']:.5f}|{x['last']['wrong']}|"
                         f"{t['mean_pct']:.5f}|{t['sd_pp']:.5f}|{100*t['churn_rate']:.4f}|"
                         f"{t['movements']['repeated']}|{t['max_drop_pp']:.5f}|{x['train_seconds']:.2f}|"
                         f"{x['extra_peak_bytes']/2**20:.1f}|")
    lines += ["", "训练计时包含梯度检查与同步，不含组批、验证、存盘及回滚。显存为步前分配量以上的峰值。",
              "", "## 配对 Macro-F1 差值（百分点）", "",
              "|终点|比较|42|43|44|均值|标准差|正差次数|43/44 均值|组抽样 95% 区间|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for tag, contrasts in summary["paired"].items():
        for key,x in contrasts.items():
            scores = "|".join(f"{v:+.5f}" for v in x["values"])
            span = "—"
            if "group_ci95_pp" in x:
                lo,hi = x["group_ci95_pp"]
                span = f"[{lo:+.5f},{hi:+.5f}]"
            lines.append(f"|{tag}|{key}|{scores}|{x['mean_pp']:+.5f}|{x['sd_pp']:.5f}|"
                         f"{x['positive']}/3|{x['fresh_mean_pp']:+.5f}|{span}|")
    lines += ["", "## 末轮配对误差与长度贡献", "",
              "|种子|比较|修复|退步|错类切换|10 包 pp|20 包 pp|其余 pp|尾窗 20 包 pp|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,r in runs.items():
        for b in stats.CONTROLS:
            key = "Row-"+b
            x = r["endpoints"]["last"]["contrasts"][key]
            tail = r["tail"]["contrasts"][key]["lengths"]
            lines.append(f"|{seed}|{key}|{x['fixed']}|{x['lost']}|{x['wrong_switch']}|"
                         f"{x['ten_pp']:+.5f}|{x['twenty_pp']:+.5f}|{x['other_pp']:+.5f}|{tail['twenty_pp']:+.5f}|")
    lines += ["", "## 末轮同权回放", "",
              "正值表示原生模型的平均 NLL 更低。关闭、切换用全体，错换和可加参照只用可匹配样本。",
              "", "|种子|权重|匹配行|关闭|错 Packet|错 Flow|双换|可加参照|切换对侧算子|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,r in runs.items():
        for k in ("Add","Row","Pair"):
            v = r["endpoints"]["last"]["frozen"][k]["views"]
            cols = ("off","ij","ji","jj","additive","Pair" if k=="Row" else "Row")
            cells = ["—" if not v.get(name) else f"{v[name]['nll_gain']:+.7g}" for name in cols]
            lines.append(f"|{seed}|{k}|{v['ij']['n'] if v['ij'] else 0}|"+"|".join(cells)+"|")
    a = summary["assessment"]
    status = lambda passed:"满足" if passed else "未满足"
    lines += ["", "## 预设证据判断", "",
              f"- 独立分类信号{status(a['independent'])}。相对 Pair 的增益条件{status(a['contrasts']['Pair'])}。",
              f"- 机制使用信号{status(a['usage'])}，同时通过四项比较的种子数为 {a['joint_usage_wins']}。",
              f"- 核心候选条件{status(a['core_candidate'])}。"]
    for k,x in a["stability"].items():
        lines.append(f"- 相对 {k} 的稳定性条件{status(x['supported'])}，两项同时更低的种子数为 {x['both_lower']}。")
    lines += ["", "区间只表示验证组波动。单个种子和验证集选模都不能替代独立泛化证据。"
              "按种子的 metrics.json 保留所有矩阵、类别取舍、条件支持、同权效应与稳定性。无自动后续训练。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files,cfg):
    summary,runs = recount(files,cfg)
    result = {k:files[k] for k in PRIMARY}
    result.update({f"seed{s}/metrics.json":dump(r) for s,r in runs.items()})
    result.update({"summary.json":dump(summary),"report.md":render(summary,runs)})
    result["audit.json"] = dump(dict(passed=True,source_commit=cfg["source_commit"],protocol=cfg["protocol"],
        prior_results=cfg["prior_results"], seeds=list(SEEDS), arms=list(ARMS),
        updates_per_seed_arm=summary["updates_per_seed_arm"], verified_endpoints=len(PARTS)*len(SEEDS),
        paired_order=True, frozen_replay=True, test_reads=0, assessment=summary["assessment"],
        sha256={k:joint.sha(v) for k,v in result.items()}))
    return result
