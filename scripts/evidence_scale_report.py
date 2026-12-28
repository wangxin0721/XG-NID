"""Recompute structural support and shortcut panels from anonymous per-flow evidence."""
import json

import numpy as np

from directional_cf_report import pack, unpack
from directional_joint_report import sha
from dpti_replay import check, dump
from evidence_scale_match import partners
from evidence_scale_replay import TESTS, READOUTS, COUNTS, AMPLITUDES
from xgnid.evidence_scales import EPS

META = "label group fold n filled dual context layout template swap donor".split()
FIELDS = META+COUNTS+AMPLITUDES+["edges", "pairs", "gaps"]
SHARDS = [f"evidence/part{i:02d}.npz" for i in range(32)]
INPUTS = ["config.json", "mechanics.json"]+SHARDS
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]


def export(rows):
    return {path:pack({k:rows[k][ids] for k in FIELDS}) for path, ids in
            zip(SHARDS, np.array_split(np.arange(len(rows["n"])), len(SHARDS)))}


def validate(v, cfg):
    size = cfg["rows"]
    for name in FIELDS:
        tail = () if name in META else (3,) if name in COUNTS+AMPLITUDES else (
            (len(TESTS), 3) if name == "gaps" else (len(TESTS),))
        arr = v[name]
        check(arr.shape == (size,)+tail and arr.dtype.kind in
              ("f" if name in AMPLITUDES+["gaps"] else "iu")
              and np.isfinite(arr).all() and (arr >= 0).all(), "Field "+name)
    y, g, t, n, h, d, c, ell, z, swap, donor = (v[k].astype("i8") for k in META)
    check(np.bincount(y).tolist() == cfg["class_counts"] and np.bincount(t).tolist() == cfg["fold_rows"]
          and np.unique(g).tolist() == list(range(cfg["groups"]))
          and len(np.unique(8*g+y)) == cfg["groups"]
          and [len(np.unique(g[t==j])) for j in range(3)] == cfg["fold_groups"], "Fold or class drift")
    check(1 <= n.min() <= n.max() <= 20 and n.sum() == cfg["packets"]
          and (n-1).sum() == cfg["edges"] and [int((n==k).sum()) for k in (1,2)] == cfg["short"]
          and (h<=n).all() and (d<=1).all() and not d[n==1].any(), "Cohort sizes")
    for key, parent in ((c, ((t*21+n)*21+h)*2+d), (ell, c), (z, ell)):
        vals, first = np.unique(key, return_index=True)
        check(np.array_equal(vals, np.arange(len(vals))) and np.all(np.diff(first)>0)
              and np.array_equal(parent[first[key]], parent), "Nested equivalence classes")
    check(np.array_equal(donor, partners(t, g, ell, z)) and swap.max() <= 4
          and not swap[h<2].any() and not (swap[n<6]>=2).any(), "Matching drift")
    support = (n[:, None]-np.arange(3)).clip(min=0)
    a, b = v["available"], v["complete"]
    check((b<=a).all() and (a<=support).all() and (a[:,0]==h).all() and (b[:,0]==h).all()
          and not a[h==0].any() and (b[h==n]==support[h==n]).all()
          and np.array_equal(a>0,(support>0)&(h[:,None]>0)), "Window support")
    for name in COUNTS[2:]:
        limit = support if name == "layout_nz" else a
        check((v[name] <= limit).all(), "Excess windows "+name)
    for peak, count in zip(("payload", "layout", "beyond"), ("payload_nz", "layout_nz", "beyond")):
        check(np.array_equal(v[peak+"_peak"] > EPS, v[count] > 0), "Peak mismatch "+peak)
    check(not v["beyond"][:,0].any() and np.array_equal(v["ordinary_peak"][:,0], v["payload_peak"][:,0])
          and not v["ordinary_peak"][a==0].any(), "Invalid pointwise comparison")
    for prefix, mask in (("donor", donor == np.arange(size)), ("swap", swap==0)):
        check(not v[prefix+"_windows"][mask].any() and not v[prefix+"_mean"][mask].any()
              and v[prefix+"_mean"].max() <= 1, "Unmatched exchange")
    check(not v["swap_mean"][:, 0].any() and not v["swap_mean"][swap>=3, 1].any(),
          "Preserved marginal changed")
    check((v["edges"] <= support[:,1:2]).all() and (v["pairs"] <= support[:,2:3]).all()
          and not v["gaps"][n==1,:,1].any(), "Readout support")
    valid = np.column_stack([n>0, a>0, (a>b).any(1), a[:,1]>0, donor != np.arange(size), swap>0])
    for key in ("edges", "pairs", "gaps"):
        check(not v[key][~valid].any(), "Negative control "+key)


def partition(key, group, label, template):
    """Compute in-sample collisions, never use them for selecting a model or donor."""
    _, pos = np.unique(key, return_inverse=True)
    pos = pos.ravel()
    def diverse(value):
        top = np.zeros(pos.max()+1, dtype="i8")
        low = np.full_like(top, np.iinfo("i8").max)
        np.maximum.at(top, pos, value)
        np.minimum.at(low, pos, value)
        return (top != low)[pos]
    classes = np.bincount(pos*8+label, minlength=8*(pos.max()+1)).reshape(-1, 8)
    cross, mixed, multiple = [diverse(arr) for arr in (group, label, template)]
    return dict(cells=len(classes), minority=len(key)-int(classes.max(1).sum()),
                cross_group=int(cross.sum()), mixed_labels=int(mixed.sum()),
                mixed_supported=int((cross & mixed & multiple).sum())), cross & mixed & multiple


def collisions(v, sel):
    n, y, g, z = [v[k][sel].astype(int) for k in ("n", "label", "group", "template")]
    result = {}
    for name, key in (("scale", np.minimum(n, 3)), ("n", n), ("context", v["context"][sel]),
                      ("layout", v["layout"][sel]), ("template", z)):
        result[name], ok = partition(key, g, y, z)
        if name == "layout":
            enough = ok
    errors = [r["minority"] for r in result.values()]
    check(sorted(errors, reverse=True) == errors, "Refinement increased minority count")
    return result, enough


def numbers(x):
    return np.round(x.astype("f8"), 10).tolist()


def length_effect(v, sel):
    n = v["n"][sel].astype(int)
    peaks = np.column_stack((v["layout_peak"][sel], v["payload_peak"][sel]))
    total = ((peaks-peaks.mean(0))**2).sum(0)
    between = np.zeros(6)
    for k in np.unique(n):
        sub = peaks[n==k]
        between += len(sub)*(sub.mean(0)-peaks.mean(0))**2
    return [round(float(x/y), 9) if y>1e-24 else None for x,y in zip(between, total)]


def panel(v, mask, supported):
    ids = np.flatnonzero(mask)
    n = v["n"][ids].astype(int)
    gaps = v["gaps"][ids]
    ok = supported[ids] & (v["donor"][ids] != ids)
    delta = v["donor_windows"][ids] > 0
    hit = gaps[:, 1:4, 2] > EPS
    evidence = (ok & (n!=10) & (n!=20))[:,None] & delta & hit
    out = dict(flows=len(n), groups=len(np.unique(v["group"][ids])),
               windows=(n[:, None]-np.arange(3)).clip(min=0).sum(0).tolist(),
               donor=int((v["donor"][ids]!=ids).sum()), mixed_support=int(ok.sum()),
               swap_ge=[int((v["swap"][ids]>=k).sum()) for k in range(1,5)],
               research_support=evidence.sum(0).tolist(),
               beyond_support=(evidence & (v["beyond"][ids]>0)).sum(0).tolist())
    out["units"] = {k:v[k][ids].sum(0).tolist() for k in COUNTS+["edges", "pairs"]}
    out["flows_hit"] = {k:np.count_nonzero(v[k][ids], axis=0).tolist() for k in COUNTS+["edges", "pairs"]}
    mixed = v["available"][ids]-v["complete"][ids]
    out["units"]["mixed"] = mixed.sum(0).tolist()
    out["flows_hit"]["mixed"] = np.count_nonzero(mixed, axis=0).tolist()
    out["readout_hit"] = (gaps > EPS).sum(0).tolist()
    if len(n):
        out["mean_peaks"] = {k:numbers(v[k][ids].mean(0)) for k in AMPLITUDES}
        out["mean_gap"] = numbers(gaps.mean(0, dtype="f8"))
        p, u = v["payload_peak"][ids], v["ordinary_peak"][ids]
        out["relative_peaks"] = [round(float(x/y), 9) if y>0 else None
                                  for x,y in zip(p.sum(0), u.sum(0))]
    return out

def summary(v, cfg):
    validate(v, cfg)
    n, h, d, t, swap = (v[k] for k in ("n", "filled", "dual", "fold", "swap"))
    first = np.zeros(len(t), dtype=bool)
    first[np.unique(v["template"], return_index=True)[1]] = True
    matched = v["donor"] != np.arange(len(t))
    strata = dict(one=n==1, two=n==2, multi=n>=3)
    availability = dict(empty=h==0, partial=(h>0)&(h<n), full=h==n)
    masks = dict(all=n>0, **strata, **availability, short34=(n>=3)&(n<=4), mid59=(n>=5)&(n<=9),
                 ten=n==10, long11_19=(n>=11)&(n<=19), twenty=n==20, other=n!=10,
                 no10_20=(n!=10)&(n!=20), one_way=d==0, two_way=d==1, donor=matched,
                 exchange=swap>0, interior=swap>=2, fixed_pairs=swap>=3, fixed_margins=swap==4,
                 dedup=first)
    masks.update({a+"_"+b:u&w for a,u in strata.items() for b,w in availability.items()})
    masks.update({label:v["label"]==i for i,label in enumerate(cfg["class_order"])})
    masks.update({f"n{k:02d}":n==k for k in range(1,21)})
    coverage, bias, eta, reason = {}, {}, {}, {}
    enough = np.zeros(len(t), dtype=bool)
    for j, f in enumerate("ABC"):
        sel = t==j
        bias[f], enough[sel] = collisions(v, sel)
        eta[f] = length_effect(v, sel)
        for key, sub in dict(masks, mixed_layout=enough&matched,
                             mixed_dedup=enough&matched&first).items():
            coverage[f+"/"+key] = panel(v, sel&sub, enough)
        row = coverage[f+"/all"]
        reason[f] = []
        for i in range(3):
            reason[f].append(next((reason for flag, reason in (
                (not row["units"]["available"][i], "unsupported"),
                (not row["units"]["payload_nz"][i], "zero"),
                (i>0 and not row["units"]["beyond"][i], "scalar_only"),
                (not row["readout_hit"][i+1][2], "joint_silent"),
                (not row["research_support"][i], "insufficient_matched_support"),
                (i==0, "pointwise_only"),
                (not row["beyond_support"][i], "matched_scalar_only"))
                if flag), "structural_clue_only"))
    shared = [i+1 for i in (1,2) if all(reason[s][i]=="structural_clue_only" for s in "BC")]
    return dict(coverage=coverage, collisions=bias, eta_squared=eta, interpretation=reason,
                shared_structural_clues=shared, classification_evaluated=False, automatic_followup=False)


def render(s):
    lines = ["# 第二十五阶段 · 证据可用性与尺度预检", "",
             "仅训练图。A、B、C 是训练内部探索分区。固定 M2，不评估分类。", "",
             "## 结构与写入", "",
             "三元组按单包、相邻双包、连续三包排列。计数为至少出现一次的流数。", "",
             "|分区|流|有内容窗口|混合窗口|非零内容写入|超出标量替代|边际联合响应|",
             "|---|---:|---|---|---|---|---|"]
    def fmt(items):
        return "/".join(map(str, items))
    for f in "ABC":
        for name in ("all","one","two","multi","empty","partial","full","ten","twenty","no10_20"):
            r = s["coverage"][f+"/"+name]
            hits = r["flows_hit"]
            values = [fmt(hits[k]) for k in ("available", "mixed", "payload_nz", "beyond")]
            values.append(fmt([r["readout_hit"][j][2] for j in (1,2,3)]))
            lines.append(f"|{f}/{name}|{r['flows']}|"+"|".join(values)+"|")
    lines += ["", "## 相对强度与读出对照", "",
              "峰值比为逐流最大通道幅度之和的比值，分母是普通窗口。η² 为精确包数解释的内容峰值方差比例。"
              "读出列为联合表示发生变化的流数，供体和流内交换只列有支持的样本。", "",
              "|分区|内容与普通窗口峰值比|内容 η²|布局对零|关闭混合窗口|改用普通窗口|同布局换内容|流内交换|",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    def compact(values):
        return fmt(["—" if value is None else f"{value:.4g}" for value in values])
    for f in "ABC":
        row = s["coverage"][f+"/all"]
        hits = row["readout_hit"]
        lines.append(f"|{f}|{compact(row['relative_peaks'])}|{compact(s['eta_squared'][f][3:])}|"
                     f"{hits[0][2]}|{hits[4][2]}|{hits[5][2]}|"
                     f"{hits[6][2]}/{row['donor']}|{hits[7][2]}/{row['swap_ge'][0]}|")
    lines += ["", "## 固定布局与长度捷径", ""
              "少数类数按尺度存在、精确包数、方向与可用位及协议、完整布局、内容模板逐层计算。"
              "只是样本内碰撞。严格交换固定三包窗的所有两位置边际。", "",
              "|分区|少数类数|供体|多类多模板且有供体|供体改变窗口|可交换|严格交换|严格三阶均值变化|去10/20包的交集|",
              "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for f in "ABC":
        r = s["coverage"][f+"/all"]
        u = s["coverage"][f+"/fixed_margins"]
        errors = fmt([z["minority"] for z in s["collisions"][f].values()])
        lines.append(f"|{f}|{errors}|{r['donor']}|{r['mixed_support']}|{fmt(r['flows_hit']['donor_windows'])}|"
                     f"{r['swap_ge'][0]}|{u['flows']}|{u['units']['swap_mean'][2]}|{fmt(r['research_support'])}|")
    lines += ["", "交集要求同布局多类多模板、跨组替换改变对应尺度写入、对应边际改变联合读出。"
              "这两项不构成因果中介检验。零供体或零交换时无对应证据。", "",
              "## 数学退化与边界", "",
              "单包等同普通局部增量。高阶仅消去锚定开关立方体上的低阶项。空载荷仍走布局。"
              "原网络可以利用长度。额外写入有响应不能证明训练已利用该信号。", ""]
    lines += [f"- {f} 依次为 "+", ".join(reasons) for f,reasons in s["interpretation"].items()]
    lines += ["", "两折共同满足结构线索的高阶尺度为 "+str(s["shared_structural_clues"])+"。"
              "不自动晋级。详细强度、精确长度、类别、去重与八种对照见 summary.json。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, cfg):
    check(json.loads(files["config.json"]) == cfg, "Config drift")
    shards = [unpack(files[k]) for k in SHARDS]
    check(all(set(row)==set(FIELDS) for row in shards), "Unexpected evidence fields")
    data = {k:np.concatenate([row[k] for row in shards]) for k in FIELDS}
    result = summary(data, cfg)
    out = {k:files[k] for k in INPUTS}
    out["summary.json"] = (json.dumps(result, separators=(",", ":"), allow_nan=False)+"\n").encode()
    out["report.md"] = render(result)
    out["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
        prior_results=cfg["prior_results"], state_sha256=cfg["state_sha256"], train_rows=cfg["rows"],
        updates=0, validation_reads=0, test_reads=0, interpretation=result["interpretation"],
        sha256={k:sha(v) for k,v in out.items()}))
    return out
