"""Recompute paired training, uncertainty and replay from the public evidence alone."""
import gzip
import math

import numpy as np

import directional_joint_report as joint
from dpti_replay import LABELS, check, dump
from row_replication_report import ROWS, FLAGS, verify_seed
from scales_joint_support import COLUMNS, validate_flags
from pair_confirmation_stats import ARMS, PARTS, SEEDS, TAGS, measurements, summarize

INITIAL = {
    45: ("3c5d7d6e224b6ef54cbe90f89b43972026a8758d831e8320f1c4b7a39bc65e62",
         "8431feec89a5376b0c0fe4c7e3eaf0d34dd2ea69fa6ced628165f102694e154a"),
    46: ("6df9dd75a6854ed8fd9c5579ad294ae29542a0525ab2facc061a2f59041c696e",
         "4b022eb70e92727cf1f785908a50c0497b402e7f5e3307a94cd76c9a728b1822"),
    47: ("c6a0f9e9ac94dde12fe7e7cbe44fda321f223e7db3b7b7e7ab03ae11681de19b",
         "cb3b015673f8095d92ad32a17de349afdc6fd08abbe105bf04555526ae01a36e"),
}
PARAMETERS = {k: 869000 for k in ARMS}
TRACES = {k: f"validation/{k}.u8.gz" for k in ARMS}
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(), *(p for paths in PARTS.values() for p in paths)]
PRIMARY = ["config.json", ROWS, FLAGS] + [f"seed{s}/{k}" for s in SEEDS for k in MEMBERS]
RESULT = PRIMARY + [f"seed{s}/metrics.json" for s in SEEDS] + ["summary.json", "report.md", "audit.json"]


def verify_init(seed, init):
    check(seed in INITIAL and (init["common"], init["message"]) == INITIAL[seed]
          and init["parameters"] == PARAMETERS, "Pair initialization, seed or capacity drift")


def recount(files, cfg):
    check(files["config.json"] == dump(cfg) and cfg["seeds"] == list(SEEDS)
          and list(cfg["arms"].items()) == list(ARMS.items()), "Unregistered run")
    table = np.frombuffer(gzip.decompress(files[FLAGS]), "<i4").reshape(-1, len(COLUMNS))
    runs, predictions = {}, {}
    for seed in SEEDS:
        binding = dict(cfg, seed=seed)
        item = {k: files[f"seed{seed}/{k}"] for k in MEMBERS}
        item.update({"config.json": dump(binding), ROWS: files[ROWS]})
        ledger, rows, selected, _, traces = verify_seed(
            item, binding, arms=ARMS, traces=TRACES, parameters=PARAMETERS, check_init=verify_init)
        validate_flags(cfg, rows, table)
        if cfg["epochs"] >= 40:
            for k in ARMS:
                selected[k]["epoch40"] = joint.metrics(joint.matrix(rows[:, 0], traces[k][40]))
        runs[str(seed)] = measurements(item, rows, table, traces, ledger, selected, seed,
                                       predictions, cfg["tail"])
    summary = summarize(rows, runs, predictions, cfg["bootstrap"])
    steps = cfg["epochs"] * math.ceil(cfg["inputs"]["train"]["size"] / cfg["batch"])
    summary.update(seeds=list(SEEDS), arms=list(ARMS), class_order=LABELS,
                   updates_per_seed_arm=steps, total_updates=steps*len(SEEDS)*len(ARMS),
                   primary=cfg["primary"], protocol=cfg["protocol"], source_commit=cfg["source_commit"])
    return summary, runs


def number(x):
    return "—" if x is None else f"{x:+.7g}"


def render(summary, runs):
    a = summary["assessment"]
    status = lambda ok: "满足" if ok else "未满足"
    lines = ["# Pair 新种子复核", "",
             "只使用新种子 45、46、47。主终点为第 150 轮验证 Macro-F1，末 30 轮用于稳定性分析。测试集封存。", "",
             f"独立分类信号{status(a['independent'])}，机制使用信号{status(a['usage'])}。"
             f"核心候选条件{status(a['core_candidate'])}，更强复核条件{status(a['strong_confirmation'])}。", "",
             "|对照|末轮均差为正|至少两胜|尾均差为正|组区间全正|剔除任一种子仍正|稳定性|",
             "|---|---|---|---|---|---|---|"]
    for k, evidence in a["contrasts"].items():
        s = a["stability"][k]
        fields = ("positive_mean", "two_wins", "positive_tail", "interval_positive", "all_omissions_positive")
        cells = "|".join(status(evidence[field]) for field in fields)
        lines.append(f"|Pair−{k}|{cells}|{status(s['supported'])}，同时改善 {s['both_lower']}/3|")
    lines += ["", "## 训练与稳定性", "",
              "|种子|组|起点 %|40 轮 %|最佳轮|最佳 %|末轮 %|末轮错|尾均 %|尾标准差 pp|翻转率 %|反复翻转|持续错误|最大下降 pp|训练秒|增量 MiB|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in runs.items():
        for k, x in run["arms"].items():
            t = run["tail"]["arms"][k]
            early = f"{100*x['epoch40']['macro_f1']:.5f}" if "epoch40" in x else "—"
            lines.append(f"|{seed}|{k}|{100*x['zero']['macro_f1']:.5f}|{early}|{x['best']['epoch']}|"
                         f"{100*x['best']['macro_f1']:.5f}|{100*x['last']['macro_f1']:.5f}|{x['last']['wrong']}|"
                         f"{t['mean_pct']:.5f}|{t['sd_pp']:.5f}|{100*t['churn_rate']:.4f}|"
                         f"{t['movements']['repeated']}|{t['movements']['always_wrong']}|{t['max_drop_pp']:.5f}|"
                         f"{x['train_seconds']:.2f}|{x['extra_peak_bytes']/2**20:.1f}|")
    lines += ["", "训练时间含梯度检查与同步。显存按单步相对增量统计。", "",
              "## 同种子配对差值（百分点）", "",
              "|终点|比较|45|46|47|均差|标准差|正差|最小剔除均差|验证组 95% 区间|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for tag, pairs in summary["paired"].items():
        for name, v in pairs.items():
            scores = "|".join(f"{x:+.5f}" for x in v["values"])
            interval = "—"
            if "group_ci95_pp" in v:
                lo, hi = v["group_ci95_pp"]
                interval = f"[{lo:+.5f}, {hi:+.5f}]"
            lines.append(f"|{tag}|{name}|{scores}|{v['mean_pp']:+.5f}|{v['sd_pp']:.5f}|{v['positive']}/3|"
                         f"{min(v['omit_seed_mean_pp'].values()):+.5f}|{interval}|")
    lines += ["", "## 末轮错误及对全体 Macro-F1 的贡献", "",
              "|种子|比较|修复|退步|10 包 pp|20 包 pp|其余 pp|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for seed, run in runs.items():
        for name, v in run["endpoints"]["last"]["contrasts"].items():
            lines.append(f"|{seed}|{name}|{v['fixed']}|{v['lost']}|{v['ten_pp']:+.5f}|"
                         f"{v['twenty_pp']:+.5f}|{v['other_pp']:+.5f}|")
    lines += ["", "## 末轮固定权重回放", "",
              "正值表示原生残差降低 NLL。关闭用全体，其余比较只用可匹配流。净正确数比较原生与可加参照。", "",
              "|种子|组|关闭|错 Packet|错 Flow|双换|可加参照|净正确|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for seed, run in runs.items():
        for k in ("Add", "Pair"):
            views = run["endpoints"]["last"]["frozen"][k]["views"]
            gains = "|".join(number(v["nll_gain"] if v else None) for v in views.values())
            ref = views["additive"]
            net = ref["fixed"] - ref["lost"] if ref else "—"
            lines.append(f"|{seed}|{k}|{gains}|{net}|")
    lines += ["", f"Pair 有 {a['joint_usage_wins']}/3 个种子同时满足四项。下表为 Pair 相对可加参照的 NLL 改善。", "",
              "|匹配子集|样本|布局|伙伴|45|46|47|均值|布局等权|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = dict(matched="全部", unique="未重复模板", other="非 10/20 包", twenty="20 包")
    for name, v in a["replay"]["last"]["Pair"]["additive"].items():
        if v is None:
            lines.append(f"|{labels[name]}|0|—|—|—|—|—|—|—|")
            continue
        scores = "|".join(map(number, v["gains"]))
        lines.append(f"|{labels[name]}|{v['n']}|{v['layouts']}|{v['distinct_donors']}|{scores}|"
                     f"{number(v['mean'])}|{number(v['equal_layout'])}|")
    lines += ["", "逐布局删除范围见 summary.json。各类混淆、条件支持、删除敏感性及最佳轮回放见各种子 metrics.json。",
              "区间只反映验证组波动。伙伴可能复用。可加参照只解释固定模型内部的交互，"
              "当前对照无法拆分双中心化与联合值各自的贡献。结论限于此划分和三个初始化。"]
    return ("\n".join(lines) + "\n").encode()


def rebuild(files, cfg):
    summary, runs = recount(files, cfg)
    result = {k: files[k] for k in PRIMARY}
    result.update({f"seed{s}/metrics.json": dump(run) for s, run in runs.items()})
    result["summary.json"] = dump(summary)
    result["report.md"] = render(summary, runs)
    result["audit.json"] = dump(dict(
        passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
        prior_results=cfg["prior_results"], seeds=list(SEEDS), arms=list(ARMS),
        updates_per_seed_arm=summary["updates_per_seed_arm"], total_updates=summary["total_updates"],
        verified_endpoints=len(PARTS)*len(SEEDS), paired_order=True, frozen_replay=True,
        test_reads=0, assessment=summary["assessment"], sha256={k: joint.sha(v) for k, v in result.items()}))
    return result
