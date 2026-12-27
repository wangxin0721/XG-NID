"""Recount exclusively from allowlisted anonymous arrays on both publication passes."""
import gzip
import json

import directional_conditions_data as data
import directional_conditions_stats as stats
from directional_cf_report import unpack
from directional_joint_report import sha
from directional_replication import SEEDS, TAGS
from dpti_replay import check, dump, LABELS

INPUTS = ["config.json", "reference.npz", "index.npz"]
INPUTS += [data.path(s, t) for s in SEEDS for t in TAGS]
RESULT = INPUTS+["panels.json.gz", "summary.json", "report.md", "audit.json"]
FOCUS = ["全体", "双向至少三包", "其中全空", "仅一侧有载荷", "两侧有载荷", "单次切换", "反复切换",
         "3–9 包", "10–20 包", "原分组实变且唯一模板"]
MATCHES = ["部分非空中两侧减一侧", "反复减单次切换", "10–20 减 3–9 包"]


def fmt(x):
    return "—" if x is None else f"{x:+.5f}"


def render(summary, cfg):
    lines = [
        "# 第二十一阶段 · M4 在哪些流量条件下受益或受损",
        "",
        "来源 " + cfg["source_commit"] + "。复用第二十阶段选模验证集。只做冻结推理，未接触测试样本。",
        "M2 为全流，R 为固定随机分组，M0 为 Ordered。跨权重差包含训练轨迹与选模差异。",
        "swap 和 global 分别在 M4 内换为旧随机分组和全流，R-true 在 R 内换为真实分组。",
        "free 与 keep 都保留组大小，keep 另保留每组非空包数。正值表示原生方向一侧获益，"
        "R-true 的正值表示 R 依赖原随机分组。换组依赖不能直接解释为重新训练收益。",
        "",
        "## 总体差和逐类抵消",
        "",
        "单位为 Macro-F1 百分点。正负两列来自三种子平均后的八类 F1 差各除以 8。",
        "",
        "|终点|比较|42|43|44|均值|43/44|正贡献|负贡献|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, ep in summary["endpoints"].items():
        for name, pair in ep["pairs"].items():
            vals = [pair[k]["macro_pp"] for k in stats.SETS]
            vals += [pair["mean"][k] for k in ("positive_pp", "negative_pp")]
            lines.append(f"|{tag}|{name}|"+"|".join(map(fmt, vals))+"|")
    for tag, ep in summary["endpoints"].items():
        lines += ["", f"## {tag} 重点比较", "",
                  "方向、载荷和长短分组均在双向至少三包内统计。末行按全体验证流取原分组实变且唯一模板。",
                  "修复、退步和净正确按种子及抽次平均。区间为组自助抽样的准确率差，单位为百分点。",
                  "NLL 收益取右减左。星号表示少于 30 组。空格无估计，重叠面板不可相加。"]
        for name in stats.INTERVALS:
            pair = ep["pairs"][name]
            mean = pair["mean"]
            lines += ["", f"### {name}", "",
                      "|条件|行/组|修复|退步|净正确|净正确 42/43/44|准确率差 [95%]|NLL 收益|全局 F1 贡献|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for label, (key, v) in zip(FOCUS, mean["focus"].items()):
                ci = pair["group_bootstrap_mean"][key]["accuracy_pp_95"]
                interval = "" if ci is None else " ["+", ".join(map(fmt, ci))+"]"
                signs = "/".join(f"{x:+.2f}" for x in pair["agreement"][key]["net_by_seed"])
                stars = "*" if v[2] else ""
                lines.append(f"|{label}{stars}|{v[0]}/{v[1]}|{fmt(v[3])}|{fmt(v[4])}|{fmt(v[6])}|"
                             f"{signs if v[0] else '—'}|{fmt(v[7])}{interval}|{fmt(v[8])}|{fmt(v[9])}|")
            lines += ["", "|真实类|修复|退步|错类互换|按真实行归因 pp|该类 F1 差 pp|该类贡献 pp|",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for i, label in enumerate(LABELS):
                v = mean["true_class"][i]
                lines.append(f"|{label}|{fmt(v[3])}|{fmt(v[4])}|{fmt(v[5])}|{fmt(v[9])}|"
                             f"{fmt(mean['f1_delta_pp'][i])}|{fmt(mean['class_credit_pp'][i])}|")
            lines += ["", "|条件收益差|两侧行数|重叠层|共同权重|准确率差之差 pp|NLL 收益差|",
                      "|---|---:|---:|---:|---:|---:|"]
            for label, v in zip(MATCHES, mean["conditional"].values()):
                effect = v["accuracy_pp_and_nll_gain"]
                acc, gain = effect["difference"] if effect else (None, None)
                lines.append(f"|{label}|{v['left']}/{v['right']}|{v['overlap_cells']}|{v['weight']}|"
                             f"{fmt(acc)}|{fmt(gain)}|")
        lines += ["", "### 配对置换", "",
                  "前四列成对计数为至少一次响应的行数，按种子平均，顺序均为自由 / 受限。"
                  "末两列仅比较同一流内两种分组均实变的同次抽取，先在流内平均。",
                  "", "|条件|分组实变|消息变化|概率变化|标签改变|共同流/组|共同抽次|原生减自由 pp|原生减受限 pp|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, v in zip(FOCUS, ep["responses"]["mean"].values()):
            counts = "|".join(f"{a:.2f}/{b:.2f}" for a, b in v["any_draw_rows"].values())
            vals = v["common_free_keep_acc_pp_nll"] or [None]*4
            star = "*" if v["common_sparse"] else ""
            lines.append(f"|{label}|{counts}|{v['common_rows']}/{v['common_groups']}{star}|"
                         f"{v['common_draws']}|{fmt(vals[0])}|{fmt(vals[1])}|")
    lines += ["", "## 解读边界", "",
              "按真实行归因与按 F1 类归因是两种拆分，均还原总体差。错类互换也会改变误报。",
              "共同支持仅平衡了预先登记的条件，置换仍会改变 IP 字节归属或扰动程度。"
              "区间未包含训练、选模和多重比较不确定性。两次终点可能重复，同一验证集上只作探索。",
              "summary.json 保留分种子结果及匹配支持。panels.json.gz 按预定顺序保留 90 格和 720 个逐类格。"]
    return ("\n".join(lines)+"\n").encode()


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def rebuild(files, cfg):
    check(json.loads(files["config.json"]) == cfg, "Configuration drift")
    _, rows, flags, refs, swaps = data.reference(files["reference.npz"])
    index = unpack(files["index.npz"])
    data.validate_index(rows, index)
    tables = {}
    for seed in SEEDS:
        for tag in TAGS:
            table = unpack(files[data.path(seed, tag)])
            data.validate(table, rows, index, refs[seed], tag)
            tables[seed, tag] = table
    summary, panels = stats.analyze(rows, flags, index, tables, swaps)
    out = {k: files[k] for k in INPUTS}
    out["panels.json.gz"] = gzip.compress(compact(panels), mtime=0)
    out["summary.json"] = compact(summary)
    out["report.md"] = render(summary, cfg)
    out["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                  prior_results=data.FINAL, prior_receipt_sha256=data.SEAL,
                                  prior_files=27, frozen_endpoints=24, rows=len(rows),
                                  verified_prediction_digests=True, updates=0, test_reads=0,
                                  verified_margins_and_nulls=True, exact_global_attribution=True,
                                  sha256={k: sha(v) for k, v in out.items()}))
    return out
