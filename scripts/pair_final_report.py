"""Build the validation report and calculation audit from the exact allowlist."""
import gzip
import json
import math
import re

import numpy as np

import directional_joint_report as joint
from dpti_replay import LABELS, check, dump
from pair_final_design import (ADAM, ARMS, PARAMETERS, SEED, verify_init,
                               verify_paths, verify_probes)
from pair_final_replay import FIXED, PARTS, TAGS
from pair_final_stats import assess, measurements
from row_replication_report import FLAGS, ROWS
from scales_joint_support import COLUMNS, validate_flags

TRACES = {k: f"validation/{k}.u8.gz" for k in ARMS}
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(),
           *(p for paths in PARTS.values() for p in paths), *FIXED.values()]
PRIMARY = ["config.json", ROWS, FLAGS] + ["seed42/"+k for k in MEMBERS]
METRICS = "seed42/metrics.json"
RESULT = PRIMARY + [METRICS, "summary.json", "report.md", "audit.json"]


def recount(files, cfg):
    check(files["config.json"] == dump(cfg) and cfg["seed"] == SEED and cfg["seeds"] == [SEED]
          and list(cfg["arms"].items()) == list(ARMS.items()), "Wrong final S42 cohort")
    item = {k: files["seed42/"+k] for k in MEMBERS}
    item.update({"config.json": files["config.json"], ROWS: files[ROWS]})
    ledger, checks = (json.loads(item[k]) for k in ("ledger.json", "checks.json"))
    verify_init(checks["initial"])
    check(checks["adam_parameters"] == cfg["expected_adam_parameters"] == ADAM
          and checks["preparation_seconds"] == cfg["preparation_seconds"], "Optimizer or metadata drift")
    for k in ARMS:
        check(math.isfinite(checks["seconds"][k]) and checks["seconds"][k] >= 0
              and checks["extra_peak_bytes"][k] >= 0 and all(
                  re.fullmatch("[a-f0-9]{64}", checks["replay"][k][t]["state_sha256"]) for t in TAGS),
              "Timing or endpoint digest")
        verify_probes(k, checks["gradients"][k])
    rows, selected, _, traces = joint.verify_records(
        item, cfg, arms=ARMS, traces=TRACES, seed_value=SEED, parameter_counts=PARAMETERS, path_check=verify_paths)
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), "<i4").reshape(-1, len(COLUMNS))
    validate_flags(cfg, rows, flags)
    if cfg["epochs"] >= 40:
        for k in ARMS:
            selected[k]["epoch40"] = joint.metrics(joint.matrix(rows[:, 0], traces[k][40]))
    result = measurements(item, rows, flags, traces, ledger, selected, cfg["tail"], cfg["bootstrap"])
    steps = cfg["epochs"] * math.ceil(cfg["inputs"]["train"]["size"] / cfg["batch"])
    perf = {k: dict(last_pct=100*x["last"]["macro_f1"], best_pct=100*x["best"]["macro_f1"],
                    best_epoch=x["best"]["epoch"], tail_pct=result["tail"]["arms"][k]["mean_pct"],
                    wrong=x["last"]["wrong"], last_nll=x["last"]["val_nll"])
            for k, x in selected.items()}
    ep = result["endpoints"]["last"]
    summary = dict(seed=SEED, arms=list(ARMS), class_order=LABELS, arm_scores=perf,
                   stored_parameters=PARAMETERS, adam_parameters=ADAM,
                   updates_per_seed_arm=steps, total_updates=steps*len(ARMS),
                   primary=cfg["primary"], protocol=cfg["protocol"], source_commit=cfg["source_commit"],
                   contrasts=ep["contrasts"], interaction=ep["interaction"], tail=result["tail"]["contrasts"],
                   tail_interaction_pp=result["tail"]["interaction_pp"],
                   pair_replay=ep["frozen"]["Pair"], switches=ep["switches"], assessment=assess(result))
    return summary, result


def render(summary, result):
    verdict = summary["assessment"]

    def status(k):
        return "通过" if verdict[k] else "未通过"

    lines = ["# 原版 Pair 公平基线及消融", "",
             "仅 seed42。候选预先固定。主终点为固定末轮验证 Macro-F1，测试集封存。",
             "Equal 和 NoGate 固定主融合为 0.5。Uniform 保留动态主融合，只将配对边际设为均匀。",
             "Point 在真实连续位置重复左边。M0 不含 Z2，其余组都保留。",
             f"主比较正增益{status('primary_positive')}，四项分类优势{status('independent')}，"
             f"四项同权使用判据{status('usage')}。四个区间下界全正{status('all_lower_positive')}，"
             f"四项尾均差全正{status('all_tail_positive')}。", "",
             "|模型|起点 %|40轮 %|最佳轮|最佳 %|末轮 %|错|NLL|尾均 %|尾标准差 pp|翻转 %|存储参数|Adam 参数|训练秒|增量 MiB|",
             "|---|"+"---:|"*14]
    for k, a in result["arms"].items():
        t = result["tail"]["arms"][k]
        f = summary["arm_scores"][k]
        early = f"{100*a['epoch40']['macro_f1']:.5f}" if "epoch40" in a else "—"
        lines.append(f"|{k}|{100*a['zero']['macro_f1']:.5f}|{early}|{f['best_epoch']}|{f['best_pct']:.5f}|"
                     f"{f['last_pct']:.5f}|{f['wrong']}|{f['last_nll']:.7f}|{f['tail_pct']:.5f}|{t['sd_pp']:.5f}|"
                     f"{100*t['churn_rate']:.4f}|{PARAMETERS[k]}|{ADAM[k]['total']}|{a['train_seconds']:.1f}|"
                     f"{a['extra_peak_bytes']/2**20:.1f}|")
    lines += ["", "## 独立训练比较（百分点）", "",
              "|比较|末轮|验证组 95% 区间|各自最佳差|尾均差|尾胜轮|修复|退步|10 包贡献|20 包贡献|其余|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, v in summary["contrasts"].items():
        lo, hi = v["group_ci95_pp"]
        best = result["endpoints"]["best"]["contrasts"][key]
        tail = summary["tail"][key]
        lines.append(f"|{key}|{v['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{best['delta_pp']:+.5f}|"
                     f"{tail['mean_pp']:+.5f}|{tail['wins']}|{v['fixed']}|{v['lost']}|"
                     f"{v['ten_pp']:+.5f}|{v['twenty_pp']:+.5f}|{v['other_pp']:+.5f}|")
    interaction = summary["interaction"]
    lo, hi = interaction["group_ci95_pp"]
    lines += ["", f"Ordered 与 Pair 的交互 {interaction['name']} 为 {interaction['delta_pp']:+.5f}，"
              f"区间 [{lo:+.5f}, {hi:+.5f}]，尾均 {summary['tail_interaction_pp']:+.5f}。",
              "", "## 末轮 Pair 同权回放", "",
              "NLL 改善为参照减原生。ij 换 Packet，ji 换 Flow，additive 为四角可加参照。"
              "half_direct 固定直接融合，保留真实边际。half_both 同时固定两处。", "",
              "|参照|样本|NLL 改善|修复|退步|净正确|可作用数|可作用区 NLL 改善|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    views = {k: dict(all=v, eligible=v) for k, v in summary["pair_replay"]["views"].items()}
    views.update(summary["switches"]["views"])
    for name, view in views.items():
        a, e = view["all"], view["eligible"]
        if not a:
            lines.append(f"|{name}|0|—|—|—|—|0|—|")
            continue
        eligible = f"{e['n']}|{e['nll_gain']:+.7g}" if e else "0|—"
        lines.append(f"|{name}|{a['n']}|{a['nll_gain']:+.7g}|{a['fixed']}|{a['lost']}|"
                     f"{a['fixed']-a['lost']}|{eligible}|")
    lines += ["", "## 同权可加参照敏感性", "",
              "|匹配样本|数量|NLL 改善|布局等权|逐布局删除范围|", "|---|---:|---:|---:|---|"]
    for key, s in summary["pair_replay"]["strata"].items():
        if s:
            x = s["gain"]["additive"]
            span = "—" if x["delete_min"] is None else f"[{x['delete_min']:+.7g}, {x['delete_max']:+.7g}]"
            lines.append(f"|{key}|{s['n']}|{x['mean']:+.7g}|{x['equal_layout']:+.7g}|{span}|")
    lines += ["", "区间只覆盖本次验证组重采样，未校正多重比较。最佳轮及尾窗均为补充证据。"
              "本划分和 S42 已用于探索。同权回放仅说明已训练模型的内部响应。"
              "逐类混淆、条件子集、两端点与各组回放详见 seed42/metrics.json。无自动后续实验。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    summary, run = recount(files, cfg)
    result = {k: files[k] for k in PRIMARY}
    result[METRICS] = dump(run)
    result["summary.json"] = dump(summary)
    result["report.md"] = render(summary, run)
    result["audit.json"] = dump(dict(
        passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
        prior_results=cfg["prior_results"], seeds=[SEED], arms=list(ARMS),
        updates_per_seed_arm=summary["updates_per_seed_arm"], total_updates=summary["total_updates"],
        verified_endpoints=len(PARTS), paired_order=True, frozen_replay=True,
        test_reads=0, assessment=summary["assessment"], sha256={k: joint.sha(v) for k, v in result.items()}))
    return result
