"""Reconstruct seed42 results from the anonymous allowlist, including both readbacks."""
import gzip
import json
import math

import numpy as np

import directional_joint_report as joint
from add_pair_replay import PARTS, VIEWS
from add_pair_stats import SEED, measurements, verdict
from dpti_replay import LABELS, check, dump
from row_replication_report import FLAGS, INITIAL, ROWS, verify_seed
from scales_joint_support import COLUMNS, validate_flags
from xgnid.add_pair import ARMS, CANDIDATE

PARAMETERS = {k: 869000 for k in ARMS}
ADAM = {k: dict(total=840520 if k == "M2" else 842824, residual=0 if k == "M2" else 2304)
        for k in ARMS}
TRACES = {k: f"validation/{k}.u8.gz" for k in ARMS}
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(), *(p for paths in PARTS.values() for p in paths)]
PRIMARY = ["config.json", ROWS, FLAGS] + [f"seed{SEED}/{k}" for k in MEMBERS]
METRICS = f"seed{SEED}/metrics.json"
RESULT = PRIMARY + [METRICS, "summary.json", "report.md", "audit.json"]


def verify_init(seed, init):
    check(seed == SEED and (init["common"], init["message"]) == INITIAL[SEED]
          and init["parameters"] == PARAMETERS, "Wrong seed42 initialization or capacity")


def recount(files, cfg):
    check(files["config.json"] == dump(cfg) and cfg["seed"] == SEED and cfg["seeds"] == [SEED]
          and list(cfg["arms"].items()) == list(ARMS.items()), "Unregistered AddPair run")
    table = np.frombuffer(gzip.decompress(files[FLAGS]), "<i4").reshape(-1, len(COLUMNS))
    item = {k: files[f"seed{SEED}/{k}"] for k in MEMBERS}
    item.update({"config.json": files["config.json"], ROWS: files[ROWS]})
    ledger, rows, selected, _, traces = verify_seed(
        item, cfg, arms=ARMS, traces=TRACES, parameters=PARAMETERS, check_init=verify_init)
    active = json.loads(item["checks.json"])["adam_parameters"]
    check(active == cfg["expected_adam_parameters"] == ADAM, "Adam participation drift")
    validate_flags(cfg, rows, table)
    if cfg["epochs"] >= 40:
        for k in ARMS:
            selected[k]["epoch40"] = joint.metrics(joint.matrix(rows[:, 0], traces[k][40]))
    run = measurements(item, rows, table, traces, ledger, selected, cfg["tail"], cfg["bootstrap"])
    steps = cfg["epochs"] * math.ceil(cfg["inputs"]["train"]["size"] / cfg["batch"])
    perf = {k: dict(last_pct=100*x["last"]["macro_f1"], best_pct=100*x["best"]["macro_f1"],
                    best_epoch=x["best"]["epoch"], tail_pct=run["tail"]["arms"][k]["mean_pct"])
            for k, x in selected.items()}
    last = run["endpoints"]["last"]
    summary = dict(seed=SEED, arms=list(ARMS), class_order=LABELS, arm_scores=perf, adam_parameters=active,
                   updates_per_seed_arm=steps, total_updates=steps*len(ARMS),
                   primary=cfg["primary"], protocol=cfg["protocol"], source_commit=cfg["source_commit"],
                   contrasts=last["contrasts"], tail=run["tail"]["contrasts"],
                   replay=last["frozen"], matched_comparisons=last["matched_comparisons"],
                   assessment=verdict(run))
    return summary, run


def render(summary, run):
    a = summary["assessment"]
    status = lambda ok: "满足" if ok else "未满足"
    lines = ["# AddPair 单种子定向改善", "",
             "仅 seed42。以固定末轮验证 Macro-F1 为主，最佳轮和尾窗仅供补充。测试集封存。",
             "改进版写入完整 Add 加 0.5 倍 Pair，两条路径共用所有 2304 个新增参数。", "",
             "按 Adam 已建档张量统计，M2 为 840520，三个扩展组各 842824。四组存储量均为 869000。", "",
             f"独立分类收益{status(a['independent'])}，八项机制判据{status(a['usage'])}，"
             f"单种子候选条件{status(a['single_seed_candidate'])}，更强证据{status(a['strong_single_seed'])}。",
             f"原版 Pair 四项机制判据{status(a['pair_usage'])}。", "",
             "|组|起点 %|40 轮 %|最佳轮|最佳 %|末轮 %|末轮错|末轮 NLL|尾均 %|尾标准差 pp|翻转率 %|反复翻转|持续错误|最大下降 pp|训练秒|增量 MiB|",
             "|---|" + "---:|"*15]
    for k, x in run["arms"].items():
        t = run["tail"]["arms"][k]
        last = x["last"]
        early = f"{100*x['epoch40']['macro_f1']:.5f}" if "epoch40" in x else "—"
        lines.append(f"|{k}|{100*x['zero']['macro_f1']:.5f}|{early}|{x['best']['epoch']}|"
                     f"{100*x['best']['macro_f1']:.5f}|{100*last['macro_f1']:.5f}|{last['wrong']}|"
                     f"{last['val_nll']:.7f}|{t['mean_pct']:.5f}|{t['sd_pp']:.5f}|{100*t['churn_rate']:.4f}|"
                     f"{t['movements']['repeated']}|{t['movements']['always_wrong']}|{t['max_drop_pp']:.5f}|"
                     f"{x['train_seconds']:.2f}|{x['extra_peak_bytes']/2**20:.1f}|")
    lines += ["", "## 配对差异（百分点）", "",
              "|比较|末轮|验证组 95% 区间|最佳轮差|尾均差|尾窗胜轮|修复|退步|10 包贡献|20 包贡献|其余贡献|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, v in summary["contrasts"].items():
        lo, hi = v["group_ci95_pp"]
        best = run["endpoints"]["best"]["contrasts"][key]
        tail = summary["tail"][key]
        lines.append(f"|{key}|{v['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{best['delta_pp']:+.5f}|"
                     f"{tail['mean_pp']:+.5f}|{tail['wins']}|{v['fixed']}|{v['lost']}|"
                     f"{v['ten_pp']:+.5f}|{v['twenty_pp']:+.5f}|{v['other_pp']:+.5f}|")
    lines += ["", "## 末轮同权干预", "",
              "正值表示原生 NLL 更低。no_pair 保留 Add，no_add 保留半权 Pair。"
              "pair_ij、pair_ji、pair_jj 只错换 Pair 通道。norm_add 只匹配残差范数。", "",
              "|训练组|参照|样本数|NLL 改善|修复|退步|净正确|", "|---|---|---:|---:|---:|---:|---:|"]
    for k in ("Add", "Pair", CANDIDATE):
        for name in VIEWS[k][1:]:
            x = summary["replay"][k]["views"][name]
            if x is None:
                lines.append(f"|{k}|{name}|0|—|—|—|—|")
                continue
            lines.append(f"|{k}|{name}|{x['n']}|{x['nll_gain']:+.7g}|{x['fixed']}|{x['lost']}|"
                         f"{x['fixed']-x['lost']}|")
    lines += ["", "## AddPair 对同权可加参照", "",
              "|匹配子集|样本|布局|伙伴|NLL 改善|布局等权|逐布局删除范围|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for name, v in summary["replay"][CANDIDATE]["strata"].items():
        if v is None:
            continue
        g = v["gain"]["additive"]
        span = "—" if g["delete_min"] is None else f"[{g['delete_min']:+.7g}, {g['delete_max']:+.7g}]"
        lines.append(f"|{name}|{v['n']}|{v['layouts']}|{v['distinct_donors']}|{g['mean']:+.7g}|"
                     f"{g['equal_layout']:+.7g}|{span}|")
    lines += ["", "## 匹配 WebBased", "",
              "|参照|样本数|NLL 改善|净正确|", "|---|---:|---:|---:|"]
    web = summary["matched_comparisons"]["web_matched"]
    if web:
        for name, x in web["references"].items():
            lines.append(f"|{name}|{web['n']}|{x['nll_gain']:+.7g}|{x['net']:+d}|")
    lines += ["", "Add 与 Pair 是各自独立训练的对照，其余各行来自 AddPair 同权干预。"
              "伙伴可复用，干预仅解释内部表示。验证组区间不包含初始化和选模不确定性。",
              "逐类指标、混淆、条件支持、删除敏感性与最佳轮回放见 seed42/metrics.json。"
              "本轮仅支持当前初始化和划分，不自动追加实验。"]
    return ("\n".join(lines) + "\n").encode()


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
