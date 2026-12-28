"""Independent reconstruction from the allowlisted validation artifacts."""
import gzip
import json
import math
import re

import numpy as np

from directional_cf_report import pack, unpack
import directional_joint_report as joint
from directional_replication_report import BASE42
from directional_replication_stats import draws, ci, stability
from dpti_replay import LABELS, check, dump
from paired_fusion_replay import FIELDS, TAGS, PAIRS, VIEWS
from paired_fusion_stats import decision, frozen_metrics
from scales_joint_stats import lengths
from scales_joint_support import COLUMNS, masks, validate_flags
from xgnid.paired_fusion import ARMS, EXTRA

COMMON = "21eec16726b021d7b971e63514e0bc8999c16f7ec3d877ff661fdb470f5889fb"
PARAMETERS = {k:866696+EXTRA for k in ARMS}
TRACES = {k:"validation/"+k+".u8.gz" for k in ARMS}
FLAGS = "validation/support.i32.gz"
PARTS = {(tag, arm):[f"frozen/{tag}_{arm}_{i}.npz" for i in range(2)]
         for tag in TAGS for arm in VIEWS}
INPUTS = ["config.json", "checks.json", "ledger.json", "validation/rows.csv.gz",
          FLAGS, *TRACES.values(), *(k for paths in PARTS.values() for k in paths)]
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]


def export(race, replay, conditions, table, frozen):
    files = joint.evidence(race, replay, conditions, race.binding["preparation_seconds"], traces=TRACES)
    files[FLAGS] = gzip.compress(table.astype("<i4").tobytes(), mtime=0)
    for key, paths in PARTS.items():
        for path, idx in zip(paths, np.array_split(np.arange(len(table)), len(paths))):
            files[path] = pack({field:frozen[key][field][idx] for field in FIELDS})
    check(set(files) == set(INPUTS), "Incomplete public evidence")
    return files


def check_init(init):
    check(init["common"] == COMMON and init["message"] == BASE42[1]
          and init["parameters"] == PARAMETERS, "Wrong seed, common model or capacity")


def check_updates(probes):
    for arm in ARMS:
        changes = [v["fusion_update"] for v in probes[arm]]
        check(len(changes) == 3 and all(len(x) == 9 and min(x) >= 0 for x in changes),
              "Bad parameter evidence")
        if arm == "M2":
            check(not np.any(changes), "Baseline used new parameters")
        else:
            check(changes[0][0] > 0 and not any(changes[0][1:]) and min(changes[2]) > 0,
                  "Missing affine or write updates")


def recount(files, cfg):
    ledger, checks = (json.loads(files[k]) for k in ("ledger.json", "checks.json"))
    check_init(checks["initial"])
    check_updates(checks["gradients"])
    check(checks["preparation_seconds"] == cfg["preparation_seconds"] and
          all(re.fullmatch("[0-9a-f]{64}", checks["replay"][k][tag]["state_sha256"])
              for k in ARMS for tag in TAGS) and
          all(math.isfinite(checks["seconds"][k]) and checks["seconds"][k] >= 0
              and checks["extra_peak_bytes"][k] >= 0 for k in ARMS), "Replay or cost")
    rows, selected, best, traces = joint.verify_records(files, cfg, arms=ARMS, traces=TRACES,
                                                       seed_value=42, parameter_counts=PARAMETERS)
    flags = np.frombuffer(gzip.decompress(files[FLAGS]), dtype="<i4").reshape(-1, len(COLUMNS))
    validate_flags(cfg, rows, flags)
    tail = stability(rows, ledger, traces, cfg["tail"], arms=ARMS, pairs=PAIRS)
    predictions = {(tag, k): best[k] if tag == "best" else traces[k][-1] for tag in TAGS for k in ARMS}
    sims = draws(rows, predictions, cfg["bootstrap"])
    y, _, n = rows.T[:3]
    extras = masks(rows, flags)
    extras.update({f"n{j:02d}":n == j for j in range(1, 21)})
    endpoints = {}
    for tag in TAGS:
        pred = {k:predictions[tag, k] for k in ARMS}
        for k in ARMS:
            point = selected[k][tag]
            point["val_nll"] = ledger[point["epoch"]]["arms"][k]["val_nll"]
        contrasts = {}
        for a, b in PAIRS:
            x, z = selected[a][tag], selected[b][tag]
            contrasts[a+"-"+b] = dict(delta_pp=100*(x["macro_f1"]-z["macro_f1"]),
                    group_ci95_pp=ci(sims[tag, a]-sims[tag, b]), nll_gain=z["val_nll"]-x["val_nll"],
                    **joint.paired(y, pred[a], pred[b]), **lengths(y, n, pred[a], pred[b]))
        frozen = {}
        for k in VIEWS:
            parts = [unpack(files[path]) for path in PARTS[tag, k]]
            for part, ids in zip(parts, np.array_split(np.arange(len(rows)), len(parts))):
                check(set(part) == set(FIELDS) and all(len(x) == len(ids) for x in part.values()),
                      "Wrong replay shard")
            values = {field:np.concatenate([part[field] for part in parts]) for field in FIELDS}
            frozen[k] = frozen_metrics(rows, flags, k, values, pred[k], selected[k][tag]["val_nll"])
        endpoints[tag] = dict(contrasts=contrasts, frozen=frozen,
                              subgroups=joint.panels(rows, pred, pairs=PAIRS, extra=extras))
    final = endpoints["last"]
    return dict(class_order=LABELS, arms=selected, endpoints=endpoints, stability=tail,
                updates_per_arm=cfg["epochs"]*math.ceil(cfg["inputs"]["train"]["size"]/cfg["batch"]),
                screen=decision(final["contrasts"], tail["contrasts"], final["frozen"]))


def render(summary):
    lines = ["# D32 门控边际约束的跨分支配对残差", "",
             "固定划分，seed42。末轮是主终点。最佳轮由验证集选择。测试集封存。", "",
             "|组|初始 %|最佳轮|最佳 %|末轮 %|末轮错|尾均 %|尾标准差 pp|训练秒|增量 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, x in summary["arms"].items():
        tail = summary["stability"]["arms"][arm]
        lines.append(f"|{arm}|{100*x['zero']['macro_f1']:.5f}|{x['best']['epoch']}|"
                     f"{100*x['best']['macro_f1']:.5f}|{100*x['last']['macro_f1']:.5f}|{x['last']['wrong']}|"
                     f"{tail['mean_pct']:.5f}|{tail['sd_pp']:.5f}|{x['train_seconds']:.1f}|"
                     f"{x['extra_peak_bytes']/2**20:.1f}|")
    lines += ["", "训练计时含同步与优化，排除公共组批、验证、保存和回滚。增量为相对每步起点的显存峰值。",
              "", "|终点|比较|差值 pp|组抽样 95% 区间|修复|退步|错类切换|去 10 和 20 包 pp|",
              "|---|---|---:|---|---:|---:|---:|---:|"]
    for tag, endpoint in summary["endpoints"].items():
        for key, x in endpoint["contrasts"].items():
            lo, hi = x["group_ci95_pp"]
            rest = "—" if x["no10_20_pp"] is None else f"{x['no10_20_pp']:+.5f}"
            lines.append(f"|{tag}|{key}|{x['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|"
                         f"{x['fixed']}|{x['lost']}|{x['wrong_switch']}|{rest}|")
    lines += ["", "## 同权回放", "",
              "正值表示真实配对的平均负对数损失较低。关闭、改 Row 和改 Uniform 使用全体，错配与可加参照只用匹配流。",
              "", "|终点|组|参照|支持数|概率变化数|NLL 改善|修复|退步|",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for tag, endpoint in summary["endpoints"].items():
        for arm, x in endpoint["frozen"].items():
            for name, v in x["views"].items():
                if v:
                    lines.append(f"|{tag}|{arm}|{name}|{v['n']}|{v['changed']}|{v['nll_gain']:+.8g}|"
                                 f"{v['fixed']}|{v['lost']}|")
    match = summary["endpoints"]["last"]["frozen"]["Pair"]["strata"]["matched"]
    if match:
        lines += ["", f"Pair 末轮覆盖 {match['n']} 条匹配流和 {match['layouts']} 个布局层，"
                  f"使用 {match['donors']} 个供体，最多重复 {match['max_reuse']} 次。"
                  f"写入四角差范数超过阈值 {match['nonzero_four']} 条。"]
        for key in ("ij", "ji", "additive", "four_logp", "local_logp"):
            g = match["gains"][key]
            lines.append(f"- {key} 按流 {g['mean']:+.8g}，按布局层 {g['equal_layout']:+.8g}，"
                         f"逐层删除最小值 {g['delete_min']}。")
    else:
        lines += ["", "缺少合法匹配，无法识别配对价值。"]
    status = summary["screen"]
    lines += ["", f"末轮结构响应 {status['structural_response']}，使用依据 {status['usage']}，"
              f"多种子复核信号 {status['replication_signal']}。",
              "", "配对供体允许复用。四角分数受分类头影响。区间仅反映验证组重采样。"
              "本轮不能确立跨种子收益、独有信息或外部泛化。无自动后续训练。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    summary = recount(files, cfg)
    result = {k:files[k] for k in INPUTS}
    result.update({"summary.json":dump(summary), "report.md":render(summary)})
    result["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                     sha256={k:joint.sha(v) for k, v in result.items()}, test_reads=0,
                                     paired_order=True, strict_replay=True, screen=summary["screen"],
                                     updates_per_arm=summary["updates_per_arm"]))
    return result
