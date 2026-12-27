"""Stage 23: reconstruct every choice, paired comparison and intervention from public evidence."""
import gzip
import json
import math
import re

import numpy as np

import directional_joint_report as joint
from directional_replication_report import BASE42
from directional_replication_stats import stability
from dpti_replay import LABELS, check, dump
from residual_joint_replay import ARMS, PAIRS, SEEDS, TAGS, SUPPORT, VIEWS, validate_flags
import residual_joint_stats as stats

TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
ROWS = "validation/rows.csv.gz"
FLAGS = "validation/support.u8.gz"
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(), "frozen.npz"]
INPUTS = ["config.json", ROWS, FLAGS]+[f"seed{s}/{k}" for s in SEEDS for k in MEMBERS]
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]
PARAMETERS = {k: 866696 for k in ARMS}
ENDPOINTS = len(TAGS)*len(ARMS)*len(SEEDS)


def seed_files(race, replay, conditions, frozen):
    evidence = joint.evidence(race, replay, conditions, race.binding["preparation_seconds"], traces=TRACES)
    check(json.loads(evidence.pop("config.json")) == race.binding, "Seed config serialization")
    raw = evidence.pop(ROWS)
    evidence["frozen.npz"] = frozen
    check(set(evidence) == set(MEMBERS), "Incomplete evidence")
    return raw, {f"seed{race.seed_value}/{k}": v for k, v in evidence.items()}


def recount(files, cfg):
    check(json.loads(files["config.json"]) == cfg and cfg["seeds"] == list(SEEDS), "Run binding")
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), dtype="u1").reshape(-1, len(SUPPORT))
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
            frozen=stats.frozen(rows, flags, unit["frozen.npz"], selected, traces))
    check(all(len(set(column)) == len(SEEDS) for column in zip(*initial)), "Reused initialization")
    return dict(class_order=LABELS, support=cfg["support"], runs=outputs,
                combined=stats.combine(rows, outputs, predictions, cfg["bootstrap"]),
                updates_per_arm=cfg["epochs"]*math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"]))


def render(summary):
    lines = ["# 第二十三阶段 · 二阶方向残差配对训练", "",
             "M2 全流，A 一阶，O 普通二阶，F 取消参照分层，B 完整正交残差，B10 仅检验固定十倍幅度。"
             "正交校正看 B−O，载荷可用性分层看 B−F。F 保留载荷输入和有序类型中心化。", ""]
    for part, desc in summary["support"].items():
        count = desc["counts"]["B"]
        lines.append(f"- {part} 的 B 核可变流为 {count}/{desc['flows']}（{count/desc['flows']:.2%}）。")
    lines += ["", "## 配对 Macro-F1 差（百分点）", "",
              "95% 区间为共用组抽样的均值分位数。十包与其余为全体差的对称分解，末列为剔除十包后重新计分。",
              "", "|终点|比较|42|43|44|平均|种子标准差|正差|95% 区间|十包贡献|其余贡献|剔除十包|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in TAGS:
        for key, v in summary["combined"][tag].items():
            values = [r["endpoints"][tag]["contrasts"][key]["delta_pp"] for r in summary["runs"].values()]
            gains = "|".join(f"{x:+.5f}" for x in values)
            lo, hi = v["group_ci95_pp"]
            sub = "—" if v["excluding_ten_pp"] is None else f"{v['excluding_ten_pp']:+.5f}"
            lines.append(f"|{tag}|{key}|{gains}|{v['mean_pp']:+.5f}|{v['sd_pp']:.5f}|{v['positive']}/3|"
                         f"[{lo:+.5f}, {hi:+.5f}]|{v['ten_pp']:+.5f}|{v['other_pp']:+.5f}|{sub}|")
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
    lines += ["", "## 最佳轮修复 / 退步与尾窗", "",
              "|种子|比较|全体|十包|非十包|核可变且非十包|共同支持|尾均差 pp|尾窗胜轮|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        e = run["endpoints"]["best"]
        for a, b in (*PAIRS[:4], *PAIRS[-2:]):
            key = a+"-"+b
            c = e["contrasts"][key]
            tail = run["stability"]["contrasts"][key]
            cells = []
            shared = {"B-O": "common_BO", "B-F": "common_BF"}.get(key, "support")
            for panel in ("ten", "other", "support_other", shared):
                s = e["subgroups"][panel]
                p = s["pairs"][key] if s["n"] else None
                cells.append(f"{p['fixed']} / {p['lost']} (n={s['n']})" if p else "—")
            lines.append(f"|{seed}|{key}|{c['fixed']} / {c['lost']}|{'|'.join(cells)}|"
                         f"{tail['mean_pp']:+.5f}|{tail['wins']}|")
    lines += ["", "## 冻结端点干预", "",
              "写入与峰值比按原生残差统计。比值限写入超过阈值且基线非零的流。F1 为原生减替换后，正值表示替换有损。",
              "", "|种子|端点|原生→替换|写入 / 支持|峰值比中位数 %（分母）|概率变|翻转|修复 / 退步|"
              "F1 差 pp|十包贡献 pp|其余贡献 pp|", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        for tag, views in run["frozen"].items():
            for arm, result in views.items():
                r = result["response"]["all"]
                med = f"{r['ratio_pct'][1]:.6f} ({r['ratio_n']})" if r["ratio_n"] else "—"
                for view, sections in result["effects"].items():
                    d = sections["all"]
                    lines.append(f"|{seed}|{tag}|{arm}→{view}|{r['written']} / {r['eligible']}|{med}|"
                                 f"{d['probability_changed']}|{d['flips']}|{d['fixed']} / {d['lost']}|"
                                 f"{d['delta_pp']:+.6f}|{d['ten_pp']:+.6f}|{d['other_pp']:+.6f}|")
    lines += ["", "训练时间含单臂前反向及优化，不含公共组批和验证。校正与分层也可能改变支持和幅度。"
              "冻结干预只反映给定权重下的依赖。验证集反复参与研究和选模，区间不含种子方差及多重比较校正。"
              "逐类、载荷、模板及完整对照见 summary.json。"]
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
