"""Recompute stage 22 coverage from allowlisted, anonymous integer evidence."""
import json
import numpy as np

from directional_cf_report import pack, unpack
from directional_joint_report import sha
from directional_residual_checks import EPS, TOL
from dpti_replay import check, dump, LABELS

META = "label group fold n filled n0 filled0 switches".split()
PACKETS = ("exchange eligible_edge varied linear only_expectation no_type_center pair "
           "free free_delta reverse_delta payload_delta m4_vs_m2 write_a write_b write_ab ab_vs_a "
           "changed_sender comparable order_witness").split()
EDGES = "far_edges far_witness transition step".split()
FLOW = "prefix_available prefix_witness ordered".split()
METRICS = PACKETS+EDGES+["continuous"]+FLOW
SHARDS = [f"evidence/part{i:02}.npz" for i in range(8)]
INPUTS = ["config.json", "mechanics.json", "batches.npz"]+SHARDS
RESULT = INPUTS+["summary.json", "report.md", "audit.json"]
LENS = ["1", "2", "3-4", "5-9", "10", "11-19", "20"]
DIR = ["one_way", "one_switch", "repeated"]
PAY = ["empty", "partial_0", "partial_1", "partial_both", "full"]


def validate(v, cfg):
    size = cfg["rows"]
    check(set(v) == set(META+METRICS+["amplitudes", "blocks"]), "Unexpected evidence fields")
    for k in META+METRICS:
        x = v[k]
        check(x.shape == (size,) and x.dtype.kind in "iu" and (x >= 0).all(), "Invalid field "+k)
    y, g, fold, n, f, n0, f0, sw = (v[k].astype("i8") for k in META)
    check(n.min() >= 1 and n.max() <= 20 and n.sum() == cfg["packets"]
          and (n-1).sum() == cfg["edges"] and ((n >= 3) & (sw > 0)).sum() == cfg["dual3"]
          and np.bincount(y).tolist() == cfg["class_counts"], "Cohort or class count drift")
    check(((n0 <= n) & (f0 <= n0) & (f0 <= f) & (f-f0 <= n-n0) & (sw < n)
           & (sw <= 2*np.minimum(n0, n-n0)) & ((sw > 0) == ((n0 > 0) & (n0 < n)))).all(),
          "Invalid condition margins")
    groups, first = np.unique(g, return_index=True)
    check(np.array_equal(groups, np.arange(cfg["groups"])) and (fold < 3).all()
          and (fold == fold[first[g]]).all() and (y == y[first[g]]).all(), "Group or split drift")
    check([int((fold == i).sum()) for i in range(3)] == cfg["fold_rows"] and
          [int((fold[first] == i).sum()) for i in range(3)] == cfg["fold_groups"], "A/B/C drift")
    for k in METRICS:
        limit = (n if k in PACKETS else n-1 if k in EDGES else
                 np.maximum(n-2, 0) if k == "continuous" else 1)
        check((v[k] <= limit).all(), "Impossible coverage "+k)
    for a, b in [("linear", "exchange"), ("eligible_edge", "exchange"), ("varied", "eligible_edge"),
                 ("pair", "varied"), ("write_b", "varied"), ("write_a", "exchange"),
                 ("order_witness", "comparable"), ("order_witness", "varied"),
                 ("far_witness", "far_edges"), ("prefix_witness", "prefix_available")]:
        check((v[a] <= v[b]).all(), "Support mismatch "+a)
    check(not v["exchange"][(n < 3) | (sw == 0)].any() and not v["eligible_edge"][n < 5].any()
          and not v["prefix_available"][n < 6].any(), "Invalid low support")
    for k in ("transition", "step", "continuous", "ordered", "far_witness", "prefix_witness"):
        check(not v[k][v["varied"] == 0].any(), "Nonzero structural null "+k)
    amp, blocks = v["amplitudes"], v["blocks"]
    check(amp.shape == (size, 4) and np.isfinite(amp).all() and (amp >= 0).all(), "Amplitude")
    for j, k in enumerate(("write_a", "write_b", "pair"), 1):
        check(np.array_equal(amp[:, j] > EPS, v[k] > 0), "Peak drift "+k)
    check(blocks.shape == ((size+cfg["batch"]-1)//cfg["batch"], 5) and
          np.isfinite(blocks).all() and (blocks >= 0).all() and blocks[:, :3].max() <= TOL,
          "Oracle, shift or identity check failed")


def panels(v):
    y, g, part, n, f, n0, f0, sw = (v[k].astype("i8") for k in META)
    leng = np.searchsorted([1, 2, 4, 9, 10, 19, 20], n)
    direction = np.minimum(sw, 2)
    pay = np.select([f == 0, f == n, f == f0, f0 == 0], [0, 4, 1, 2], 3)
    code = (((leng*3+direction)*5+pay)*8+y)
    data = np.column_stack([v[k] for k in METRICS])
    def counts(mask):
        return dict(flows=int(mask.sum()), groups=len(np.unique(g[mask])),
                    packets=int(n[mask].sum()), edges=int((n[mask]-1).sum()),
                    consecutive=int(np.maximum(n[mask]-2, 0).sum()),
                    affected_flows=dict(zip(METRICS, (data[mask] > 0).sum(0).tolist())),
                    units=dict(zip(METRICS, data[mask].sum(0).tolist())))
    masks = {"all": n > 0, "dual3": (n >= 3) & (sw > 0), "dual5": (n >= 5) & (sw > 0)}
    for arr, keys, prefix in ((y, LABELS, "class"), (part, "ABC", "fold"),
                              (leng, LENS, "length"), (direction, DIR, "direction"), (pay, PAY, "payload")):
        masks.update({prefix+"/"+name: arr == i for i, name in enumerate(keys)})
    margins = {key: counts(mask) for key, mask in masks.items()}
    dim = len(LENS)*3*5*8
    rows = np.bincount(code, minlength=dim)
    groups = np.bincount(np.unique(code*(len(g)+1)+g)//(len(g)+1), minlength=dim)
    fields = [rows, groups]+[np.bincount(code, weights=x, minlength=dim) for x in
                            (n, n-1, np.maximum(n-2, 0))]
    fields.extend(np.bincount(code, weights=x > 0, minlength=dim) for x in data.T)
    fields.extend(np.bincount(code, weights=x, minlength=dim) for x in data.T)
    matrix = np.stack(fields, 1).astype("i8")
    check(np.array_equal(matrix[:, 5:5+len(METRICS)].sum(0), (data > 0).sum(0))
          and np.array_equal(matrix[:, 5+len(METRICS):].sum(0), data.sum(0)), "Grid mismatch")
    grid = dict(order=[LENS, DIR, PAY, LABELS], fastest="class",
                columns=["flows", "groups", "packets", "edges", "consecutive"]+
                ["flows_"+k for k in METRICS]+["units_"+k for k in METRICS], rows=matrix.tolist())
    return margins, grid


def summarize(v):
    margins, grid = panels(v)
    allrows = margins["all"]
    counts = allrows["affected_flows"]
    missing = [k for k in ("pair", "far_witness", "continuous") if not counts[k]]
    amp = v["amplitudes"]
    use = (amp[:, 0] > EPS) & (amp[:, 2] > EPS)
    ratio = amp[use, 2]/amp[use, 0]
    blocks = v["blocks"]
    return dict(margins=margins, cross=grid,
                max_errors=dict(zip(["direct", "linear", "shift"], blocks[:, :3].max(0).tolist())),
                time_seconds=dict(zip(["read", "probes"], blocks[:, 3:].sum(0).tolist())),
                b_over_base=dict(n=len(ratio), p10_p50_p90=np.quantile(ratio, [.1, .5, .9]).tolist()
                                 if len(ratio) else None),
                missing_structural_evidence=missing,
                interpretation="missing_support" if missing else "structural_response_only",
                classification_evaluated=False, training_authorized=False)


def percent(a, b):
    return "—" if not b else f"{100*a/b:.3f}%"


def render(summary, mechanics):
    margins = summary["margins"]
    base = margins["all"]
    flows, units = base["affected_flows"], base["units"]
    e = mechanics["enumeration"]
    missing = summary["missing_structural_evidence"]
    conclusion = ("缺失的预登记证据为 "+"、".join(missing)+"。停止推进。" if missing else
                  "训练图存在二阶残差、远处扰动反例和连续两步响应。只支持结构可响应。")
    lines = ["# 第二十二阶段 · 方向残差预检", "", conclusion,
             "固定 M2 末轮，仅训练图，无拟合、无选模、无分类评价。已有 GAT 与 M2 保留自身信息。",
             f"精确枚举 {e['designs']} 种边际、{e['assignments']} 个方向分配。"
             f"最大投影误差 {e['errors']['projection']:.3g}。一阶线性项等价于分层加权均值差。",
             "二阶核在固定接收者的参照下正交于单包方向函数。仍可写为有序边分组和，不证明首创或模型获益。",
             "", "## 支持与响应", "", "|检验|涉及流|占全部流|响应单位 / 可用单位|",
             "|---|---:|---:|---:|"]
    labels = ["一阶可交换", "二阶合格边存在", "类型内核变化", "A", "仅减配对期望",
              "无类型去均值", "B", "自由分组参照", "取消分层差异", "反转边特征差异", "去直方图差异",
              "M4 相对 M2", "写入 A", "写入 B", "写入 A+B", "组合相对 A", "移位发送者",
              "可比接收者", "顺序反例", "可比远处边", "远处反例", "原始转移差", "一步映射",
              "连续两步映射", "固定前四包可比流", "固定前四包反例", "Ordered 读出"]
    check(len(labels) == len(METRICS), "Coverage labels")
    for key, label in zip(METRICS, labels):
        den = (base["packets"] if key in PACKETS else base["edges"] if key in EDGES else
               base["consecutive"] if key == "continuous" else base["flows"])
        for num, divisor in (("order_witness", "comparable"), ("far_witness", "far_edges"),
                             ("prefix_witness", "prefix_available")):
            if key == num:
                den = units[divisor]
        lines.append(f"|{label}|{flows[key]}|{percent(flows[key], base['flows'])}|{units[key]} / {den}|")
    lines += ["", "## 分层", "", "分子为至少出现一次响应的流数，括号为占同行流数的比例。",
              "", "|条件|流 / 组|可变核|二阶内容|写入 B|连续两步|远处反例|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in margins.items():
        a, size = row["affected_flows"], row["flows"]
        vals = [f"{a[k]} ({percent(a[k], size)})" for k in
                ("varied", "pair", "write_b", "continuous", "far_witness")]
        lines.append(f"|{name}|{size} / {row['groups']}|"+"|".join(vals)+"|")
    lines += ["", "仅计变化超过 1e−7。少于五包时 B 必为零，A 可提前生效。"
              "载荷对照只去掉直方图，保留长度和非空标记。移位不改真实查询、主干或 M2 基线。",
              "固定前四包的补充反例使用第 2→3 包，单列分母，不能代替全流移位的负结果。",
              "全交叉表在 summary.json。CPU 时间包含所有诊断，对正式推理延迟没有估计作用。"]
    return ("\n".join(lines)+"\n").encode()


def export(evidence):
    data = {"batches.npz": pack({"blocks": evidence["blocks"]})}
    for key, idx in zip(SHARDS, np.array_split(np.arange(len(evidence["n"])), len(SHARDS))):
        data[key] = pack({k: v[idx] for k, v in evidence.items() if k != "blocks"})
    return data


def collect(files):
    parts = [unpack(files[k]) for k in SHARDS]
    names = set(META+METRICS+["amplitudes"])
    blocks = unpack(files["batches.npz"])
    check(all(set(p) == names for p in parts) and set(blocks) == {"blocks"}, "Unexpected shard")
    return {**{k: np.concatenate([p[k] for p in parts]) for k in names}, **blocks}


def rebuild(files, cfg):
    check(json.loads(files["config.json"]) == cfg, "Config drift")
    evidence = collect(files)
    validate(evidence, cfg)
    mechanics = json.loads(files["mechanics.json"])
    summary = summarize(evidence)
    result = {k: files[k] for k in INPUTS}
    result["summary.json"] = json.dumps(summary, separators=(",", ":"), allow_nan=False).encode()
    result["report.md"] = render(summary, mechanics)
    result["audit.json"] = dump(dict(passed=True, source_commit=cfg["source_commit"], protocol=cfg["protocol"],
                                     prior_results=cfg["prior_results"], frozen_state=cfg["state_sha256"],
                                     train_rows=cfg["rows"], oracle_batches=len(evidence["blocks"]),
                                     validation_reads=0, test_reads=0, updates=0, added_parameters=0,
                                     interpretation=summary["interpretation"],
                                     sha256={k: sha(v) for k, v in result.items()}))
    return result
