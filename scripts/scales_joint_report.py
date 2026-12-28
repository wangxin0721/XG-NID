"""Stage 26: reconstruct every choice, paired comparison and intervention from public evidence."""
import gzip
import json
import math
import re

import numpy as np

import directional_joint_report as joint
from directional_replication_report import BASE42
from directional_replication_stats import stability
from dpti_replay import LABELS, check, dump
from directional_cf_report import pack, unpack
from scales_joint_replay import ARMS, PAIRS, SEEDS, TAGS, VIEWS, FIELDS
from scales_joint_support import validate_flags, COLUMNS
import scales_joint_stats as stats

TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
ROWS = "validation/rows.csv.gz"
FLAGS = "validation/support.i32.gz"
PARTS = {(tag,arm):[f"frozen/{tag}_{arm}_{i}.npz" for i in range(2 if arm in ("S1","U2") else 4)]
         for tag in TAGS for arm in VIEWS}
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(), *(path for parts in PARTS.values() for path in parts)]
INPUTS = ["config.json", ROWS, FLAGS]+[f"seed{s}/{k}" for s in SEEDS for k in MEMBERS]
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]
PARAMETERS = {k: 866696 for k in ARMS}
ENDPOINTS = len(TAGS)*len(ARMS)*len(SEEDS)


def seed_files(race, replay, conditions, frozen):
    evidence = joint.evidence(race, replay, conditions, race.binding["preparation_seconds"], traces=TRACES)
    check(json.loads(evidence.pop("config.json")) == race.binding, "Seed config serialization")
    raw = evidence.pop(ROWS)
    for key, paths in PARTS.items():
        for path, ids in zip(paths, np.array_split(np.arange(len(conditions)),len(paths))):
            evidence[path] = pack({field:frozen[key][field][ids] for field in FIELDS})
    check(set(evidence) == set(MEMBERS), "Incomplete evidence")
    return raw, {f"seed{race.seed_value}/{k}": v for k, v in evidence.items()}


def interventions(unit, size):
    result = {}
    for key, paths in PARTS.items():
        parts = [unpack(unit[p]) for p in paths]
        for part, ids in zip(parts,np.array_split(np.arange(size),len(paths))):
            check(set(part)==set(FIELDS) and all(len(a)==len(ids) for a in part.values()),"Shard schema")
        result[key] = {field:np.concatenate([part[field] for part in parts]) for field in FIELDS}
    return result


def recount(files, cfg):
    check(json.loads(files["config.json"]) == cfg and cfg["seeds"] == list(SEEDS), "Run binding")
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), dtype="<i4").reshape(-1, len(COLUMNS))
    outputs, predictions, initial = {}, {}, []
    for seed in SEEDS:
        name = str(seed)
        binding = dict(cfg, seed=seed)
        unit = {k: files[f"seed{seed}/{k}"] for k in MEMBERS}
        unit.update({"config.json": dump(binding), ROWS: files[ROWS]})
        ledger = json.loads(unit["ledger.json"])
        checks = json.loads(unit["checks.json"])
        init = checks["initial"]
        signature = (init["common"], init["message"])
        check(all(re.fullmatch("[0-9a-f]{64}", v) for v in signature)
              and (seed != 42 or signature == BASE42), "Initialization fingerprint")
        initial.append(signature)
        check(checks["preparation_seconds"] == cfg["preparation_seconds"]
              and all(re.fullmatch("[0-9a-f]{64}", checks["replay"][k][tag]["state_sha256"])
                      for k in ARMS for tag in TAGS)
              and all(math.isfinite(checks["seconds"][k]) and checks["seconds"][k] >= 0
                      and checks["extra_peak_bytes"][k] >= 0 for k in ARMS), "Invalid replay or cost")
        rows, selected, best, traces = joint.verify_records(unit, binding, arms=ARMS, traces=TRACES,
            seed_value=seed, parameter_counts=PARAMETERS)
        validate_flags(cfg, rows, flags)
        endpoints = {}
        for tag in TAGS:
            p = best if tag == "best" else {k: v[-1] for k, v in traces.items()}
            for k, v in p.items():
                predictions[name, tag, k] = v
                endpoint = selected[k][tag]
                endpoint["val_nll"] = ledger[endpoint["epoch"]]["arms"][k]["val_nll"]
            endpoints[tag] = stats.endpoint(rows, flags, p, selected, tag)
        outputs[name] = dict(initial=init, arms=selected, endpoints=endpoints,
            stability=stability(rows, ledger, traces, cfg["tail"], arms=ARMS, pairs=PAIRS),
            frozen=stats.frozen(rows, flags, interventions(unit,len(rows)), selected, traces))
    check(all(len(set(column)) == len(SEEDS) for column in zip(*initial)), "Reused initialization")
    tail = {a+"-"+b:stats.dispersion([r["stability"]["contrasts"][a+"-"+b]["mean_pp"]
                                          for r in outputs.values()]) for a,b in PAIRS}
    counts = {key:np.bincount(rows[mask,0],minlength=8).tolist() for key,mask in (
              ("no10",rows[:,2]!=10),("no20",rows[:,2]!=20),("no10_20",~np.isin(rows[:,2],[10,20])))}
    return dict(class_order=LABELS, support=cfg["support"], runs=outputs, tail=tail, class_support=counts,
                combined=stats.combine(rows, outputs, predictions, cfg["bootstrap"]),
                updates_per_arm=cfg["epochs"]*math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"]))


def render(summary):
    lines = ["# 第二十六阶段 · 多尺度报文编码联合训练", "",
             "U2 和 S2 使用相同的一包及双包窗口。S2−S1 为二阶增量，S2−U2 比较混合差分与普通窗口，"
             "S2−M2 检验实用价值，S3−S2 检验第三阶。独立训练同时改变布局和内容通路。", "",
             "## 配对 Macro-F1 差（百分点）", "",
             "区间按验证组整组抽样，共用组权重。尾窗为 121–150 轮。正差次数按三个种子计算。", "",
             "|终点|比较|42|43|44|均值|种子标准差|正差|95% 区间|尾窗均差|尾窗正差|",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for tag in TAGS:
        for key,v in summary["combined"][tag].items():
            values = [r["endpoints"][tag]["contrasts"][key]["delta_pp"] for r in summary["runs"].values()]
            gains = "|".join(f"{x:+.5f}" for x in values)
            lo,hi = v["group_ci95_pp"]
            tail = summary["tail"][key]
            lines.append(f"|{tag}|{key}|{gains}|{v['mean_pp']:+.5f}|{v['sd_pp']:.5f}|{v['positive']}/3|"
                         f"[{lo:+.5f}, {hi:+.5f}]|{tail['mean_pp']:+.5f}|{tail['positive']}/3|")
    lines += ["", "## 长度敏感性（百分点）", "",
              "前三列为全体差的对称分解，后三列在相同轮次的剩余样本上重新计分。", "",
              "|终点|比较|十包贡献|二十包贡献|其余贡献|去十包|去二十包|同时去掉|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag in TAGS:
        for key,v in summary["combined"][tag].items():
            cells = ["—" if v[k] is None else f"{v[k]:+.5f}" for k in stats.LENGTHS]
            lines.append(f"|{tag}|{key}|"+"|".join(cells)+"|")
    lines += ["", "## 选模、稳定性和开销", "", "|种子|臂|最佳轮|最佳 %|错误|末轮 %|尾均 %|尾标准差 pp|"
              "最大相邻降幅 pp|平均翻转|训练秒|峰值增量 MiB|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        for arm, details in run["arms"].items():
            best = details["best"]
            tail = run["stability"]["arms"][arm]
            lines.append(f"|{seed}|{arm}|{best['epoch']}|{best['macro_f1']*100:.5f}|{best['wrong']}|"
                         f"{details['last']['macro_f1']*100:.5f}|{tail['mean_pct']:.5f}|{tail['sd_pp']:.5f}|"
                         f"{tail['max_drop_pp']:.5f}|{tail['churn_rate']:.3%}|{details['train_seconds']:.1f}|"
                         f"{details['extra_peak_bytes']/2**20:.2f}|")
    lines += ["", "## 最佳轮修复 / 退步", "",
              "|种子|比较|全体|单包|双包|多包|空载荷|去十和二十包|双包有载荷|去两长度同布局多模板多类|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,run in summary["runs"].items():
        e = run["endpoints"]["best"]
        for a,b in PAIRS[:4]:
            key = a+"-"+b
            c = e["contrasts"][key]
            cells = []
            for panel in ("one","two","multi","empty","other","two_payload","matched_other"):
                s = e["subgroups"][panel]
                p = s["pairs"][key] if s["n"] else None
                cells.append(f"{p['fixed']}/{p['lost']} ({s['n']})" if p else "—")
            lines.append(f"|{seed}|{key}|{c['fixed']}/{c['lost']}|{'|'.join(cells)}|")
    lines += ["", "## 同权替换与弱响应", "",
              "最高阶内容峰值比为有写入且普通窗口峰值非零时的逐流中位数。"
              "F1 差为全体原生减干预，正值表示干预有损。供体与交换仅作用于新增最高阶内容。", "",
              "|种子|端点|原生→替换|内容峰值比 %（分母）|改变写入 / 适用|概率变|翻转|修复 / 退步|F1 差 pp|去十及二十包 pp|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,run in summary["runs"].items():
        for tag,views in run["frozen"].items():
            for arm,result in views.items():
                q = result["response"]["all"]["content_vs_U"]
                med = f"{q['pct'][1]:.6f} ({q['n']})" if q["n"] else "—"
                for view,sections in result["effects"].items():
                    d,r = sections["all"],sections["eligible"]
                    sub = "—" if d["no10_20_pp"] is None else f"{d['no10_20_pp']:+.6f}"
                    lines.append(f"|{seed}|{tag}|{arm}→{view}|{med}|{d['written']}/{r['n']}|"
                                 f"{d['probability_changed']}|{d['flips']}|{d['fixed']}/{d['lost']}|"
                                 f"{d['delta_pp']:+.6f}|{sub}|")
    lines += ["", "同权敏感性与独立训练效果分开解释。x10 仅在冻结 S3 上放大最高阶。"
              "无匹配时不作归因。训练时间含单臂前反向与优化，不含组批和验证。"
              "验证集反复用于研究和选模，区间不含初始化及多重比较不确定性。其余条件见 summary.json。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    summary = recount(files, cfg)
    out = {k: files[k] for k in INPUTS}
    out["summary.json"] = json.dumps(summary, separators=(",", ":"), allow_nan=False).encode()
    out["report.md"] = render(summary)
    out["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
        prior_results=cfg["prior_results"], seeds=cfg["seeds"], arms=list(ARMS), paired_order=True,
        source_graph_replay=True, verified_endpoints=ENDPOINTS, frozen_endpoints=len(VIEWS)*len(TAGS)*len(SEEDS),
        test_reads=0, updates_per_arm=summary["updates_per_arm"], sha256={k: joint.sha(v) for k, v in out.items()}))
    return out
