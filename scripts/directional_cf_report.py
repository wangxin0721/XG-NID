"""Recount the exported anonymous records on disk and after both readbacks."""
import io
import json

import numpy as np

from directional_cf_inputs import BEST, TAGS, match, sha
from directional_cf_stats import compare, CONTRASTS
from dpti_replay import check, dump, LABELS
from xgnid.directional_counterfactual import NATIVE, MODES, DRAWS, EPS, PRIMARY, scenarios


def path(tag, arm):
    return f"evidence/{tag}_{arm}.npz"


INPUTS = ["config.json", "reference.json", "replay.json", "index.npz"]
INPUTS += [path(tag, arm) for tag in TAGS for arm in NATIVE]
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]


def pack(values):
    buf = io.BytesIO()
    np.savez_compressed(buf, **values)
    return buf.getvalue()


def unpack(buf):
    with np.load(io.BytesIO(buf), allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def validate(data, arm, rows, codes, partners, ref, replay, epoch):
    n = len(rows)
    names = scenarios(arm)
    shapes = {"pred": (n, len(names)), "nll": (n, len(names)), "dp": (n, len(names)),
              "dm": (n, len(MODES)), "native": (n, 8), "local": (n, 8), "donors": (n, DRAWS, 8),
              "far": (n,), "valid_pair": (n,), "pair": (n,), "slot_counts": (n, 4), "cancellation": (n,)}
    check(set(data) == set(shapes) and all(data[k].shape == s and np.isfinite(data[k]).all()
                                          for k, s in shapes.items()), "Evidence shape or finiteness")
    idx = names.index(NATIVE[arm])
    pred, nll = data["pred"], data["nll"]
    check(pred.dtype == np.uint8 and pred.max() < 8 and (nll >= 0).all()
          and ref["epoch"] == replay["epoch"] == epoch and ref["state_sha256"] == replay["state_sha256"]
          and ref["predictions_sha256"] == replay["predictions_sha256"] == sha(pred[:, idx].tobytes())
          and abs(nll[:, idx].mean(dtype=float)-ref["nll"]) <= 1e-5
          and abs(replay["nll"]-ref["nll"]) <= 1e-5, "Original replay or selected checkpoint mismatch")
    for k in ("native", "local", "donors"):
        p = data[k]
        expected = partners >= 0 if k == "donors" else 1
        check(p.min() >= 0 and p.max() <= 1 and np.allclose(p.sum(-1), expected, atol=2e-6, rtol=0),
              "Probabilities or donor padding")
        if k != "donors":
            j = idx if k == "native" else names.index("local")
            check(np.allclose(p[np.arange(n), rows[:, 0]], np.exp(-nll[:, j]), atol=1e-6, rtol=0)
                  and np.allclose(p.max(1), p[np.arange(n), pred[:, j]], atol=1e-6, rtol=0),
                  "Prediction/probability coherence")
    single = rows[:, 2] == 1
    far = data["far"]
    check(data["valid_pair"].dtype == far.dtype == np.bool_ and np.array_equal(far, codes[:, 2])
          and not data["valid_pair"][~far].any() and not data["pair"][~far].any()
          and (data["dm"] >= 0).all() and (data["dp"] >= 0).all()
          and not data["dm"][single].any() and not data["dm"][:, idx].any()
          and np.array_equal(pred[single], np.broadcast_to(pred[single, idx, None], pred[single].shape))
          and (data["dp"][single] <= EPS).all() and (data["dp"][:, idx] <= EPS).all()
          and (data["dm"][rows[:, 2] <= 2, names.index("adjacent")] <= EPS).all(),
          "Bypass, adjacency or support")
    negative = np.ones(n, dtype=bool) if NATIVE[arm][0] == "G" else ~far
    j = names.index("far")
    check(not data["dm"][negative, j].any() and not data["pair"][negative].any()
          and np.array_equal(pred[negative, j], pred[negative, idx])
          and (data["dp"][negative, j] <= EPS).all(), "Direction-swap negative control")
    for suffix in ("00", "01", "10", "11"):
        one = rows[:, 4] == 0
        i, j = (names.index(prefix+suffix) for prefix in ("G", "D"))
        check(np.array_equal(pred[one, i], pred[one, j])
              and np.allclose(nll[one, i], nll[one, j], rtol=0, atol=1e-6), "One-way equivalence")
    channels, saturated, both, usable = data["slot_counts"].T
    check((data["slot_counts"] >= 0).all() and (saturated <= channels).all() and
          (channels <= 32*rows[:, 2]).all() and (usable <= both).all() and (both <= rows[:, 2]).all()
          and (data["cancellation"] >= -1e-5).all() and (data["cancellation"] <= usable+1e-5).all(),
          "Slot diagnostics")


def render(summary):
    lines = ["# 第十九阶段 · 固定权重反事实验证", "",
             "同一行比较使用完全相同的训练权重。正差支持左侧，ΔNLL 为右减左。最佳轮为主分析，末轮仅检查敏感性。"
             "验证集已参与选模，所有干预均为模型内部操作。", ""]
    for tag in TAGS:
        result = summary[tag]
        lines += ["## "+("最佳轮" if tag == "best" else "第 150 轮"), "",
                  "|权重|左−右|ΔMacro-F1 pp|组抽样 95% 区间|修复 / 退步|ΔNLL|池化 / Ordered pp|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for arm, row in result["arms"].items():
            for base in PRIMARY[arm]:
                name = NATIVE[arm]+"-"+base
                r = row["contrasts"][name]
                lo, hi = r["ci95_pp"]
                lines.append(f"|{arm}|{name}|{r['delta_pp']:+.6f}|[{lo:+.5f}, {hi:+.5f}]|"
                             f"{r['fixed']} / {r['lost']}|{r['nll_gain']:+.7f}|"
                             f"{r['pool_pp']:+.5f} / {r['ordered_pp']:+.5f}|")
        lines += ["", "G 和 D 分别表示全流和分方向汇总。两位数字依次表示是否扣除学习表示和可加统计。"
                  "池化与 Ordered 贡献平均两种替换顺序。", "",
                  "|权重|同权交互 pp|95% 区间|学习与统计扣除交互 G / D pp|双槽有效包 / 总包|远端交换两步变化 / 合格|",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, row in result["arms"].items():
            i = row["contrasts"]["interaction"]
            lo, hi = i["ci95_pp"]
            s, r, a = row["slots"], row["remote"], row["self_interaction_pp"]
            lines.append(f"|{arm}|{i['delta_pp']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|{a['G']:+.5f} / {a['D']:+.5f}|"
                         f"{s['dual_active']} / {s['packet_count']}|{r['first_pair_changed']} / {r['valid_first_pair']}|")
        lines += ["", "|跨权重对照|总差 pp|同权模式项 pp|权重项 pp|", "|---|---:|---:|---:|"]
        for name, x in result["decomposition_pp"].items():
            lines.append(f"|{name}|{x['total']:+.6f}|{x['mode']:+.6f}|{x['weights']:+.6f}|")
        lines += ["", "最后两行分别沿排除和方向两个顺序分解跨模型交互。权重项含优化轨迹和选中轮次。", ""]
        for parent, info in result["M5_recovery"].items():
            lines.append(f"- 将 M5 切换为 {parent} 模式，在 {parent} 正确且 M5 错误的 {info['parent_only']} 条中"
                         f"修复 {info['recovered']} 条，同时引入 {info['new_errors']} 条新错。")
        lines += ["", "|权重|供体范围|支持 / 概率响应|局部参照增益|V|B|T|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for arm, row in result["arms"].items():
            for key in ("supported", "mixed"):
                ref = row["correspondence"][key]
                means = ref["means"]
                values = "|".join(f"{means[k]:+.7f}" if means else "—" for k in ("local_gain", "V", "B", "T"))
                lines.append(f"|{arm}|{key}|{ref['n']} / {ref['active']}|{values}|")
        lines += [""]
    lines += ["V 衡量真实配对相对同结构错配的 Brier 收益，B 用供体类别分布替换真实标签，T=V−B。"
              "mixed 要求至少一个实际抽取的供体标签不同。各行先平均供体再平均接收者。", "",
              "完整的分组、单项恢复、局部与邻接对照、通道交互、抵消与饱和诊断见 summary.json。"
              "区间条件于已有 seed42 选模结果。解释时请同时检查退步、结构适用范围和末轮敏感性。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg, ref_sha, row_sha):
    check(json.loads(files["config.json"]) == cfg and sha(files["reference.json"]) == ref_sha,
          "Protocol or stage 18 references")
    refs = json.loads(files["reference.json"])["replay"]
    replay = json.loads(files["replay.json"])
    table = unpack(files["index.npz"])
    rows, codes, donors = (table[k] for k in ("rows", "codes", "partners"))
    check(rows.shape == (cfg["validation"], 7) and sha(rows.astype("<i8").tobytes()) == row_sha
          and codes.shape == (len(rows), 3) and set(table) == {"rows", "codes", "partners"}
          and np.array_equal(match(rows[:, 1], rows[:, 2], codes), donors), "Index or donor plan")
    summary = dict(class_order=LABELS, validation=len(rows), groups=len(np.unique(rows[:, 1])))
    for tag in TAGS:
        data = {k: unpack(files[path(tag, k)]) for k in NATIVE}
        for k, v in data.items():
            validate(v, k, rows, codes, donors, refs[k][tag], replay[tag][k], BEST[k] if tag == "best" else 150)
        summary[tag] = compare(rows, donors, data, cfg["bootstrap"])
    output = {k: files[k] for k in INPUTS}
    output["report.md"] = render(summary)
    output["summary.json"] = dump(summary)
    output["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                     prior_results=cfg["prior_results"], verified_checkpoints=8,
                                     validation=len(rows), model_updates=0, test_reads=0, raw_replay=True,
                                     group_resampling=cfg["bootstrap"], state_and_bn_unchanged=True,
                                     sha256={k: sha(v) for k, v in output.items()}))
    return output
