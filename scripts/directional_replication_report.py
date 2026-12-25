"""Anonymous evidence export and strict replay of all stage 20 reports."""
import gzip
import json
import math
import re

import numpy as np

import directional_joint_report as joint
import directional_replication_stats as stats
from directional_replication import ARMS, SEEDS, SWAPS, PAIRS, TAGS
from dpti_replay import check, dump, LABELS

TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
MEMBERS = ["ledger.json", "checks.json", *TRACES.values(), "frozen.npz"]
ROWS = "validation/rows.csv.gz"
FLAGS = "validation/partition.u8.gz"
INPUTS = ["config.json", ROWS, FLAGS]+[f"seed{s}/{k}" for s in SEEDS for k in MEMBERS]
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]
BASE42 = ("c14d7d8871230597a31f5248567d71a6eb2caad3b9e7dae879fea331a2c15741",
          "5b0d474da550e6cac317adb3b958136800ef83ac4bd164cca67b273171c517d5")


def seed_files(race, replay, conditions, frozen):
    evidence = joint.evidence(race, replay, conditions, race.binding["preparation_seconds"], traces=TRACES)
    check(json.loads(evidence.pop("config.json")) == race.binding, "Seed config serialization")
    raw = evidence.pop(ROWS)
    evidence["frozen.npz"] = frozen
    check(set(evidence) == set(MEMBERS), "Incomplete seed evidence")
    return raw, {f"seed{race.seed_value}/{k}": v for k, v in evidence.items()}


def validate_flags(cfg, flags, rows):
    for part in ("train", "val"):
        g = cfg["grouping"][part]
        check(g["identical"]+g["complement"]+g["changed"] == g["flows"] == cfg["inputs"][part]["size"]
              and 0 < g["changed"] <= g["eligible"] <= g["flows"]
              and g["complement"]+g["changed"] <= g["changed_bits"] <= g["packets"]
              and min(g["identical"], g["complement"]) >= 0 and
              all(re.fullmatch("[0-9a-f]{64}", g[k+"_sha256"]) for k in ("flags", "grouping", "totals")),
              "Invalid grouping summary")
    g = cfg["grouping"]["val"]
    possible = (rows[:, 2] >= 3) & (rows[:, 4] == 1)
    check(len(flags) == len(rows) and flags.max() <= 2 and not (flags[~possible] == 2).any()
          and not (flags[rows[:, 4] == 0] != 0).any()
          and not (flags[(rows[:, 2] % 2) == 1] == 1).any()
          and g["packets"] == int(rows[:, 2].sum()) and g["eligible"] == int(possible.sum())
          and g["flags_sha256"] == joint.sha(flags.tobytes())
          and all(int((flags == i).sum()) == g[k] for i, k in enumerate(("identical", "complement", "changed"))),
          "Validation grouping mismatch")


def recount(files, cfg):
    check(cfg == json.loads(files["config.json"]) and cfg["seeds"] == list(SEEDS), "Run binding")
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), dtype="u1")
    outputs, predictions = {}, {}
    initial = []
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
              and (seed != 42 or signature == BASE42) and init["parameters"]["M0"] == 864696,
              "Initialization fingerprint")
        initial.append(signature)
        check(checks["preparation_seconds"] == cfg["preparation_seconds"] and
              all(re.fullmatch("[0-9a-f]{64}", checks["replay"][k][tag]["state_sha256"])
                  for k in ARMS for tag in TAGS), "Preparation or replay state")
        rows, selected, best, traces = joint.verify_records(unit, binding, arms=ARMS,
                                                           traces=TRACES, seed_value=seed)
        validate_flags(cfg, flags, rows)
        endpoints = {}
        for tag in TAGS:
            p = best if tag == "best" else {k: v[-1] for k, v in traces.items()}
            for k, v in p.items():
                predictions[name, tag, k] = v
                endpoint = selected[k][tag]
                endpoint["val_nll"] = ledger[endpoint["epoch"]]["arms"][k]["val_nll"]
            endpoints[tag] = stats.endpoint(rows, flags, p, ledger, selected, tag)
        outputs[name] = dict(initial=init, arms=selected, endpoints=endpoints,
                             stability=stats.stability(rows, ledger, traces, cfg["tail"]),
                             frozen=stats.frozen(rows, flags, unit["frozen.npz"], selected, ledger, traces))
    check(all(len(set(column)) == len(SEEDS) for column in zip(*initial)), "Seeds reused initialization")
    combined = stats.pool_seeds(rows, outputs, predictions, cfg["bootstrap"])
    return dict(class_order=LABELS, grouping=cfg["grouping"], runs=outputs, combined=combined,
                updates_per_arm=cfg["epochs"]*math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"]))


def render(summary):
    lines = ["# 第二十阶段 · 方向感知消息传递复核", "",
             "M4 使用真实方向，R 使用流内固定随机划分。两者保留相同的真实接收查询。"
             "M2 采用全流汇总，M0 为 Ordered。验证数据参与了选模和早期探索。", ""]
    for part, g in summary["grouping"].items():
        lines.append(f"- {part} 共 {g['flows']} 条，双向至少三包 {g['eligible']} 条。"
                     f"原样 {g['identical']} 条，整体翻转 {g['complement']} 条，"
                     f"相对分组实变 {g['changed']} 条。")
    lines += ["", "## 配对差", "", "单位为 Macro-F1 百分点。区间仅反映配对组抽样，"
              "同一抽样跨种子共享。新种子均值只包含 43、44。", "",
              "|终点|比较|42|43|44|平均|种子标准差|正差次数|新种子均值|均值的 95% 区间|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in TAGS:
        for key, v in summary["combined"][tag].items():
            cells = [run["endpoints"][tag]["contrasts"][key] for run in summary["runs"].values()]
            gains = "|".join(f"{r['delta_pp']:+.5f}" for r in cells)
            lo, hi = v["group_ci95_pp"]
            lines.append(f"|{tag}|{key}|{gains}|{v['mean_pp']:+.5f}|{v['sd_pp']:.5f}|"
                         f"{v['positive']}/3|{v['fresh_mean_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|")
    lines += ["", "## 选模和尾窗", "", "F1 以百分数计，下降以百分点计。末列统计 20 包 Benign 误报为 Spoofing 的最大条数。", "",
              "|种子|臂|最佳轮|最佳 F1|错数|末轮 F1|尾均值|尾标准差|最大单轮下降|平均翻转率|峰值 NLL|误报峰值|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        for arm, details in run["arms"].items():
            best = details["best"]
            tail = run["stability"]["arms"][arm]
            lines.append(f"|{seed}|{arm}|{best['epoch']}|{best['macro_f1']*100:.5f}|{best['wrong']}|"
                         f"{details['last']['macro_f1']*100:.5f}|{tail['mean_pct']:.5f}|{tail['sd_pp']:.5f}|"
                         f"{tail['max_drop_pp']:.5f}|{tail['churn_rate']:.3%}|{tail['peak_val_nll']:.6f}|"
                         f"{tail['peak_benign20_to_spoofing']}|")
    lines += ["", "## 主比较的适用范围", "",
              "|种子|比较|最佳轮修复 / 退步|双向多包|实变|实变且唯一模板|尾窗均差 pp|尾窗胜出轮数|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        e = run["endpoints"]["best"]
        for a, b in PAIRS[:2]:
            key = a+"-"+b
            row = e["contrasts"][key]
            tail = run["stability"]["contrasts"][key]
            cells = []
            for panel in ("dual_multi", "changed", "changed_unique"):
                s = e["subgroups"][panel]
                p = s["pairs"][key] if s["n"] else None
                cells.append(f"{p['fixed']} / {p['lost']} (n={s['n']})" if p else "—")
            lines.append(f"|{seed}|{key}|{row['fixed']} / {row['lost']}|{'|'.join(cells)}|"
                         f"{tail['mean_pp']:+.5f}|{tail['wins']}|")
    lines += ["", "## 固定权重的分组依赖", "",
              "均为原生减去替换后的 F1。M4 换成随机分组，R 换成真实方向。", "",
              "|种子|终点|权重|互换差 pp|全流差 pp|互换修复 / 退步|", "|---|---|---|---:|---:|---:|"]
    for seed, run in summary["runs"].items():
        for tag in TAGS:
            for w in SWAPS:
                r = run["frozen"][tag][w]
                d = r["exchange"]
                lines.append(f"|{seed}|{tag}|{w}|{d['delta_pp']:+.6f}|{r['global']['delta_pp']:+.6f}|"
                             f"{d['fixed']} / {d['lost']}|")
    lines += ["", "同权敏感性、独立训练差异和外部泛化有各自的证据要求。只使用一个固定随机划分。"
              "各轮相关，不能当作独立重复。完整类别、长度、方向、模板、NLL 和稳定性分项见 summary.json。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    summary = recount(files, cfg)
    out = {k: files[k] for k in INPUTS}
    out["summary.json"] = dump(summary)
    out["report.md"] = render(summary)
    out["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                  seeds=cfg["seeds"], paired_order=True, source_graph_replay=True,
                                  verified_endpoints=len(SEEDS)*len(ARMS)*len(TAGS), test_reads=0,
                                  updates_per_arm=summary["updates_per_arm"],
                                  sha256={k: joint.sha(v) for k, v in out.items()}))
    return out
