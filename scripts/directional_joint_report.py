"""Rebuild every model selection and paired comparison from anonymous validation exports."""
import gzip
import hashlib
import io
import json
import math

import numpy as np
import torch

from dpti_replay import LABELS, check, dump
from directional_joint_train import ARMS, order_sha, verify_paths

FIELDS = "label,group,packets,filled,dual,unique_packet,unique_template"
TRACES = {k: "validation/"+k+".u8.gz" for k in ARMS}
PRIMARY = ["config.json", "ledger.json", "checks.json", "validation/rows.csv.gz", *TRACES.values()]
RESULT = PRIMARY+["summary.json", "report.md", "audit.json"]
PAIRS = list(dict.fromkeys([("M5", "M4"), ("M5", "M3"), ("M3", "M2"), ("M4", "M2")] +
                           [("M5", k) for k in ARMS if k != "M5"] +
                           [(k, "M0") for k in ARMS if k != "M0"]))
INTERACTION = "(M5-M4)-(M3-M2)"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evidence(race, replay, conditions, cost, *, traces=TRACES):
    s = race.s
    table = io.StringIO()
    np.savetxt(table, np.asarray(conditions), delimiter=",", fmt="%d", header=FIELDS, comments="")
    checks = dict(initial=race.init, gradients=s["probes"], replay=replay, seconds=s["time"],
                  extra_peak_bytes=s["peak"], preparation_seconds=cost,
                  bn_steps={k: [int(m.num_batches_tracked) for m in net.modules()
                               if isinstance(m, torch.nn.BatchNorm1d)] for k, net in race.nets.items()})
    files = {"config.json": dump(race.binding), "ledger.json": dump(s["history"]), "checks.json": dump(checks),
             "validation/rows.csv.gz": gzip.compress(table.getvalue().encode(), mtime=0)}
    for k, name in traces.items():
        data = torch.stack(s["predictions"][k]).numpy().tobytes()
        files[name] = gzip.compress(data, mtime=0)
    return files


def metrics(cm):
    tp = np.diag(cm)
    actual, pred = cm.sum(1), cm.sum(0)
    f1 = 2*tp/np.maximum(1, actual+pred)
    return dict(macro_f1=sum(f1.tolist())/8, wrong=int(cm.sum()-tp.sum()),
                precision=(tp/np.maximum(1, pred)).tolist(), recall=(tp/np.maximum(1, actual)).tolist(),
                f1=f1.tolist(), confusion=cm.tolist())


def matrix(y, p):
    return np.bincount(8*y+p, minlength=64).reshape(8, 8)


def differences(values):
    result = {a+"-"+b: 100*(values[a]-values[b]) for a, b in PAIRS}
    result[INTERACTION] = result["M5-M4"]-result["M3-M2"]
    return result


def bootstrap(y, preds, group, reps):
    """One common resampling of whole groups for all arms in each draw."""
    count = int(group.max())+1
    gen = np.random.default_rng(42)
    codes = np.stack([8*y+preds[k]+64*j for j, k in enumerate(ARMS)]).ravel()
    values = np.empty((len(ARMS), reps))
    for i in range(reps):
        multiplicity = np.bincount(gen.integers(count, size=count), minlength=count)[group]
        w = np.tile(multiplicity, len(ARMS))
        cm = np.bincount(codes, weights=w, minlength=64*len(ARMS)).reshape(-1, 8, 8)
        denom = cm.sum(1)+cm.sum(2)
        values[:, i] = (2*cm.diagonal(axis1=1, axis2=2)/np.maximum(1, denom)).mean(1)
    return {k: np.percentile(vec, [2.5, 97.5]).tolist()
            for k, vec in differences(dict(zip(ARMS, values))).items()}


def paired(y, a, b):
    return dict(fixed=int(((a == y) & (b != y)).sum()), lost=int(((a != y) & (b == y)).sum()),
                wrong_switch=int(((a != y) & (b != y) & (a != b)).sum()))


def panels(data, preds, *, pairs=PAIRS, extra=None):
    y, _, n, f, d, u, t = data.T
    masks = dict(one=n == 1, two=n == 2, multi=n >= 3, dual_multi=(d == 1) & (n >= 3),
                 one_way=d == 0, empty=f == 0, partial=(f > 0) & (f < n), full=f == n,
                 recon_two=(y == 3) & (n == 2), recon_ten=(y == 3) & (n == 10),
                 recon_other_multi=(y == 3) & (n >= 3) & (n != 10),
                 unique_packet=u == 1, unique_template=t == 1)
    masks.update({name: y == j for j, name in enumerate(LABELS)})
    if extra:
        masks.update(extra)
    out = {}
    for name, mask in masks.items():
        truth = y[mask]
        if not len(truth):
            out[name] = dict(n=0, correct=None, pairs=None)
            continue
        sub = {k: p[mask] for k, p in preds.items()}
        out[name] = dict(n=len(truth), correct={k: int((v == truth).sum()) for k, v in sub.items()},
                         pairs={a+"-"+b: paired(truth, sub[a], sub[b]) for a, b in pairs})
    return out


def verify_records(files, expected, *, arms, traces, seed_value, parameter_counts=None, path_check=verify_paths):
    cfg, history, checks = (json.loads(files[k]) for k in PRIMARY[:3])
    check(expected == cfg and list(cfg["arms"].items()) == list(arms.items())
          and list(traces) == list(arms), "Config or source drift")
    epochs, train, val = cfg["epochs"], cfg["inputs"]["train"]["size"], cfg["inputs"]["val"]["size"]
    raw = gzip.decompress(files["validation/rows.csv.gz"])
    check(raw.splitlines()[0] == FIELDS.encode(), "Unexpected validation fields")
    data = np.loadtxt(io.BytesIO(raw), dtype=np.int64, delimiter=",", skiprows=1)
    check(data.shape == (val, 7) and len(history) == epochs+1, "Validation dimensions")
    y, group, n, f, dual, u, t = data.T
    check((data >= 0).all() and (data[:, 4:] <= 1).all() and (n >= 1).all() and (n <= 20).all()
          and (f <= n).all() and (t <= u).all() and ((t == 0) | (f > 0)).all()
          and ((n >= 2) | (dual == 0)).all() and np.bincount(y, minlength=8).tolist() ==
          cfg["inputs"]["val"]["counts"] and np.unique(group).tolist() ==
          list(range(cfg["inputs"]["val"]["groups"])) and len(np.unique(8*group+y)) == len(np.unique(group)),
          "Validation group or condition drift")
    check(sha(data.astype("<i8").tobytes()) == cfg["validation_index_sha256"], "Validation binding")
    generator = torch.Generator().manual_seed(seed_value)
    batches = math.ceil(train/cfg["batch"])
    counts = checks["initial"]["parameters"]
    if parameter_counts is None:
        parameter_counts = {k: counts["M0"] + (0 if k == "M0" else 2000) for k in arms}
    check(counts == parameter_counts, "Unexpected model parameter counts")
    for j, row in enumerate(history):
        wanted = order_sha(torch.randperm(train, generator=generator)) if j else None
        check(row["updates"] == j*batches and row["epoch"] == j and row["order"] == wanted
              and set(row["arms"]) == set(arms), "Sample order or budget drift")
    selected, preds, zero = {}, {}, None
    arrays = {}
    for k, name in traces.items():
        pred = np.frombuffer(gzip.decompress(files[name]), dtype=np.uint8).reshape(epochs+1, val)
        arrays[k] = pred
        check(pred.max() < 8 and (zero is None or np.array_equal(zero, pred[0])), "Initial prediction drift")
        zero = pred[0]
        all_metrics = []
        for j, p in enumerate(pred):
            actual = metrics(matrix(y, p))
            obs = history[j]["arms"][k]
            check(obs["wrong"] == actual["wrong"] and abs(obs["macro_f1"]-actual["macro_f1"]) < 1e-14
                  and math.isfinite(obs["val_nll"]) and obs["val_nll"] >= 0
                  and (j == 0 or (math.isfinite(obs["train_nll"]) and obs["train_nll"] >= 0)),
                  "Epoch metrics drift")
            all_metrics.append(dict(epoch=j, **actual))

        def best(end):
            return max(all_metrics[1:end+1], key=lambda x: x["macro_f1"])

        chosen = best(epochs)
        preds[k] = pred[chosen["epoch"]]
        selected[k] = dict(zero=all_metrics[0], best=chosen, last=all_metrics[-1],
                           windows={str(b): best(b) for b in (30, 100) if b <= epochs},
                           train_seconds=checks["seconds"][k], extra_peak_bytes=checks["extra_peak_bytes"][k])
        for tag in ("best", "last"):
            saved = checks["replay"][k][tag]
            epoch = selected[k][tag]["epoch"]
            check(saved["epoch"] == epoch and saved["predictions_sha256"] == sha(pred[epoch].tobytes())
                  and abs(saved["nll"]-history[epoch]["arms"][k]["val_nll"]) <= 1e-5, "Replay audit")
        check(checks["bn_steps"][k] == [epochs*batches]*8 and len(checks["gradients"][k]) == 3,
              "BN or gradient audit")
        path_check(k, checks["gradients"][k])
    return data, selected, preds, arrays


def recount(files, expected):
    data, selected, preds, _ = verify_records(files, expected, arms=ARMS, traces=TRACES, seed_value=42)
    y, group = data.T[:2]
    epochs = expected["epochs"]
    batches = math.ceil(expected["inputs"]["train"]["size"]/expected["batch"])
    gains = differences({k: r["best"]["macro_f1"] for k, r in selected.items()})
    intervals = bootstrap(y, preds, group, expected["bootstrap"])
    contrasts = {k: dict(delta_pp=v, group_ci95_pp=intervals[k]) for k, v in gains.items()}
    for a, b in PAIRS:
        contrasts[a+"-"+b].update(paired(y, preds[a], preds[b]))
    return dict(arms=selected, comparisons=contrasts, subgroups=panels(data, preds),
                order_verified=True, updates_per_arm=epochs*batches, class_order=LABELS)


def render(summary):
    lines = ["# 第十八阶段 · 固定初始化联合训练", "",
             "仅用固定训练与验证划分。验证集参与逐轮选择，结果限定于本次 seed42。测试集封存。", "",
             "|臂|消息|最佳轮|验证 Macro-F1 %|错误|末轮 %|训练秒|增量峰值 MiB|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in summary["arms"].items():
        b = v["best"]
        lines.append(f"|{k}|{ARMS[k] or 'Ordered'}|{b['epoch']}|{100*b['macro_f1']:.6f}|{b['wrong']}|"
                     f"{100*v['last']['macro_f1']:.6f}|{v['train_seconds']:.2f}|{v['extra_peak_bytes']/2**20:.2f}|")
    lines += ["", "训练计时含前反向、梯度检查、优化及同步，不含公共组批、验证、保存和故障回滚。"
              "显存按每臂单步相对开始时分配量的峰值计。", "",
              "|比较|差值 pp|配对组抽样 95% 区间 pp|修复|退步|错类切换|",
              "|---|---:|---:|---:|---:|---:|"]
    for k, v in summary["comparisons"].items():
        lo, hi = v["group_ci95_pp"]
        lines.append(f"|{k}|{v['delta_pp']:+.6f}|[{lo:+.6f}, {hi:+.6f}]|"
                     f"{v.get('fixed','—')}|{v.get('lost','—')}|{v.get('wrong_switch','—')}|")
    lines += ["", "M5−M4 检验方向已分组时双重排除的增量，M5−M3 检验留一下的方向增量。"
              "区间只反映所选验证预测的组抽样波动，未校正多重比较和选模偏差。"
              "不同臂学习后权重不同，实际机制利用有待同权干预。", "",
              "|验证子集|支持数|各臂正确数 M0 至 M7|", "|---|---:|---|"]
    for k, v in summary["subgroups"].items():
        row = " / ".join(str(v["correct"][x]) for x in ARMS) if v["n"] else "—"
        lines.append(f"|{k}|{v['n']}|{row}|")
    lines += ["", "子集有交叉。完整混淆矩阵、逐类指标、预算窗口和子集配对变化见 summary.json。"
              "validation 中各 u8.gz 解压后为逐轮逐行的无符号单字节预测，含第 0 轮。"]
    return ("\n".join(lines)+"\n").encode()


def rebuild(files, expected):
    summary = recount(files, expected)
    result = {k: files[k] for k in PRIMARY}
    result.update({"summary.json": dump(summary), "report.md": render(summary)})
    result["audit.json"] = dump(dict(passed=True, source_commit=expected["source_commit"],
                                     protocol=expected["protocol"], prior_results=expected["prior_results"],
                                     files={k: sha(v) for k, v in result.items()},
                                     test_reads=0, paired_order=True, strict_replay=True,
                                     updates_per_arm=summary["updates_per_arm"]))
    return result
