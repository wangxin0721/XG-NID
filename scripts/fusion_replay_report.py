"""Rebuild every table from anonymous traces and frozen log probabilities."""
import json

import numpy as np

from directional_joint_report import sha
from dpti_replay import check, dump, LABELS
import fusion_replay_inputs as data
from fusion_replay_probe import ARMS, EPOCH
from fusion_replay_history import history
from fusion_replay_stats import endpoint, bootstrap, consistency

PRIMARY = ["config.json","environment.json",*data.REF,*data.EVIDENCE]
RESULT = PRIMARY+["history.json","summary.json","report.md","audit.json"]
WORDS = dict(benefit="同向改善", harm="同向损失", native_preference="各自偏好原生",
             inconclusive="方向不一", sparse="稀疏", empty="无支持")


def render(h, s):
    lines = ["# Row 与 Pair 的固定权重诊断", "",
             "仅用 seed42 既有验证结果。末轮为 40，最佳轮均为 34。无重训、无选模和测试读取。",
             "", "## 末十轮与错例波动", "",
             "|组|均值 %|标准差 pp|单轮最大下跌 pp|平均翻转率 %|反复翻转流|持续错误流|平均 NLL|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in h["arms"].items():
        x = r["conditions"]["all"]
        lines.append(f"|{k}|{r['mean_pct']:.6f}|{r['sd_pp']:.6f}|{r['worst_step_drop_pp']:.6f}|"
                     f"{100*x['churn']:.5f}|{x['repeated']}|{x['always_wrong']}|{r['mean_nll']:.6f}|")
    lines += ["", "翻转从 30→31 开始。下表的类别协方差贡献合计为各臂末十轮样本方差。",
              "", "|类别|Row 方差贡献|Pair 方差贡献|Row 反复翻转|Pair 反复翻转|",
              "|---|---:|---:|---:|---:|"]
    for j, name in enumerate(LABELS):
        r,p = (h["arms"][arm] for arm in ARMS)
        a,b = (v["conditions"][name] for v in (r,p))
        if a:
            lines.append(f"|{name}|{r['class_cov_pp2'][j]:+.7f}|{p['class_cov_pp2'][j]:+.7f}|"
                         f"{a['repeated']}|{b['repeated']}|")
    lines += ["", "## Pair 相对两组的长度贡献", "",
              "|比较|轮次|总差 pp|10 包|20 包|其余|", "|---|---:|---:|---:|---:|---:|"]
    for k,v in h["pair_minus"].items():
        for e in EPOCH.values():
            q = v["epochs"][e-1]
            lines.append(f"|Pair−{k}|{e}|{q['gain_pp']:+.6f}|{q['ten_pp']:+.6f}|"
                         f"{q['twenty_pp']:+.6f}|{q['other_pp']:+.6f}|")
        lines.append(f"|Pair−{k}|31–40|{v['tail_pp']:+.6f}|"+
                     "|".join(f"{x:+.6f}" for x in v["contribution_mean"])+"|")
    lines += ["", "贡献按整体验证混淆矩阵的六种替换顺序平均。删除 10 与 20 包后的各类样本量为 "+
              str(s["counts_without_caps"])+"。小类样本不足时删除法敏感。",
              "", "## 同权算子切换", "",
              "dR 与 dP 分别是 Row 权重和 Pair 权重下由 Row 切为 Pair 的平均 log p(真类) 增量。"
              "O 是两者均值，W 为训练权重差，正值有利于 Pair。区间按验证组同步重采样。",
              "", "|轮次|条件|流数|dR|dP|O|O 的 95% 区间|W|原生差|判读|",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for t,ep in s["endpoints"].items():
        for key in ("all","twenty","shorter","low_margin","other_margin","template_unique",
                    "twenty_no_major","empty","partial","full","dual","one_way"):
            r = ep["conditions"][key]
            if not r:
                continue
            d = r["logp"]
            ci = s["bootstrap"].get(key,{}).get("ci95",{}).get(t+"_operator")
            span = "—" if ci is None else f"[{ci[0]:+.6f},{ci[1]:+.6f}]"
            lines.append(f"|{EPOCH[t]}|{key}|{r['n']}|{d['dR']:+.6f}|{d['dP']:+.6f}|"
                         f"{d['operator']:+.6f}|{span}|{d['weights']:+.6f}|{d['native']:+.6f}|"
                         f"{WORDS[s['consistency'][key][t]]}|")
    lines += ["", "## 双侧校正、幅度与连续转移", "",
              "Flow、Packet 两列以两种顺序分摊同权增量。等幅列将 Pair 写入缩放至 Row 范数。"
              "一步、错序和错配列报告符合条件样本在干预后的算子增量，支持数见 summary.json。",
              "", "|轮次|条件|权重|修复/退步|Flow|Packet|等幅|均匀|一步|错序|错配|",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(x):
        return "—" if x is None else f"{x:+.6f}"
    for t,ep in s["endpoints"].items():
        for key in ("all","twenty","shorter"):
            if not ep["conditions"][key]:
                continue
            for k in ARMS:
                r = ep["conditions"][key]["by_weight"][k]
                z = ep["interventions"][key]["by_weight"][k]
                num = [r["flow"],r["packet"],r.get("equal_gain"),r["flat_gain"]]
                num += [z[v]["operator_under_intervention"] if z[v] else None for v in ("single","roll","donor")]
                lines.append(f"|{EPOCH[t]}|{key}|{k}|{r['fixed']}/{r['lost']}|"+"|".join(map(fmt,num))+"|")
    lines += ["", "## 20 包与短流的共同支持", "",
              "下表比较两侧的 Pair−Row 效果差。joint 按类别、方向、载荷可用性分层。每侧每格至少 20 条。",
              "", "|轮次|对侧|分层|保留行数|原生准确率差 pp|调整后 pp|O 差|调整后 O 差|",
              "|---|---|---|---|---:|---:|---:|---:|"]
    for t,ep in s["endpoints"].items():
        for key, comparisons in ep["standardization"].items():
            for level,r in comparisons.items():
                values = [fmt(r[what]["difference"][metric] if r[what] else None)
                          for metric in ("native_accuracy_pp","operator_logp") for what in ("crude","adjusted")]
                lines.append(f"|{EPOCH[t]}|{key}|{level}|{r['retained']}|"+"|".join(values)+"|")
    lines += ["", "两轮均同向且支持充足的集合见 summary.json 的 consistency。"
              "训练路径和其他轮次表征不可恢复，末十轮只用于描述。两套权重的原生偏好不能说明某个算子普遍更好。"
              "20 包只表示观测上限。对照不能判定真实终止或截断，未控制的构成差异仍可能存在。"
              "同一验证集已反复使用，保留原五臂筛选结论。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    check(files["config.json"] == dump(cfg), "Protocol changed")
    env = json.loads(files["environment.json"])
    check(env["tf32"] is False and env["cuda"] != "None" and env["deterministic_warn_only"], "Device drift")
    _, rows, table, traces, ledger, refs, old = data.reference(files)
    h = history(rows,traces,ledger)
    results, per_row = {}, {}
    for tag in EPOCH:
        replay = {arm:data.read(files,tag,arm,rows,table,refs[arm][tag],old[tag,arm]) for arm in ARMS}
        results[tag], per_row[tag] = endpoint(rows,table,traces,tag,replay)
        full = results[tag]["conditions"]["all"]
        check(abs(full["macro_pp"]["native"]-h["pair_minus"]["Row"]["epochs"][EPOCH[tag]-1]["gain_pp"])<1.e-9,
              "Endpoint F1 differs from archived trajectory")
    summary = dict(class_order=LABELS, rows=len(rows), counts_without_caps=np.bincount(
        rows[~np.isin(rows[:,2],[10,20]),0],minlength=8).tolist(), endpoints=results,
        bootstrap=bootstrap(rows,per_row,cfg["bootstrap"]), consistency=consistency(results),
        row_advantages=h["row_advantages"], model_updates=0, test_reads=0)
    out = {k:files[k] for k in PRIMARY}
    out.update({"summary.json":dump(summary),"history.json":dump(h),"report.md":render(h,summary)})
    out["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
        prior_results=data.FINAL, prior_receipt_sha256=data.SEAL, model_updates=0, train_graph_reads=0,
        test_reads=0, validation=len(rows), checkpoints=len(EPOCH)*len(ARMS), history_epochs=40,
        native_verified=True, sha256={k:sha(v) for k,v in out.items()}))
    return out
