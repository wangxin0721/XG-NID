"""Score paired predictions and partition correspondence effects within matched layouts."""
import numpy as np

from directional_joint_report import paired
from dpti_replay import check
from paired_fusion_replay import VIEWS, FIELDS, STATS, EPS
from scales_joint_support import masks


def stratified(gain, layout):
    """Layout weighting and delete-one-layout range, without iid donor assumptions."""
    _, ids, n = np.unique(layout, return_inverse=True, return_counts=True)
    total = np.bincount(ids.ravel(), weights=gain)
    result = dict(mean=float(gain.mean()), positive=int((gain > EPS).sum()),
                  negative=int((gain < -EPS).sum()), equal_layout=float((total/n).mean()),
                  delete_min=None, delete_max=None)
    if len(n) > 1:
        remaining = (gain.sum()-total)/(len(layout)-n)
        result.update(delete_min=float(remaining.min()), delete_max=float(remaining.max()))
    return result


def frozen_metrics(rows, table, arm, data, native, actual_nll):
    names, n = VIEWS[arm], len(rows)
    shapes = dict(pred=(n, len(names)), nll=(n, len(names)), dp=(n, len(names)-1),
                  stats=(n, len(STATS)))
    check(set(data) == set(FIELDS) and all(v.shape == shapes[k] and np.isfinite(v).all()
          and v.dtype == (np.uint8 if k == "pred" else np.float32) for k, v in data.items()),
          "Invalid intervention evidence")
    p, loss, dp, stats = [data[k] for k in FIELDS]
    loss, stats = loss.astype(float), stats.astype(float)
    info = dict(zip(STATS, stats.T))
    check(p.max() < 8 and np.array_equal(p[:, 0], native) and loss.min() >= 0
          and abs(loss[:, 0].mean()-actual_nll) <= 1.e-5 and dp.min() >= 0 and dp.max() <= 1
          and all(x.min() >= 0 for k,x in info.items() if k != "local_logp")
          and all(info[k].max() <= 1.00001 for k in ("tv_flow", "tv_packet", "relative_four")),
          "Non-native scores or bad intervention range")
    y = rows[:, 0]
    layout, donor = table[:, -4], table[:, -2]
    sub = masks(rows, table)
    matched = sub["donor"]
    check(all(np.all(x[~matched, 2:6] == x[~matched, :1]) for x in (p, loss))
          and not np.any(dp[~matched, 1:5]) and not info["four_norm"][~matched].any()
          and not info["local_logp"][~matched].any(), "Unmatched input changed")
    if arm == "Add":
        check(info["four_norm"].max() <= 1.e-4*(1+info["residual_norm"].max()),
              "Add must have zero representation contrast up to rounding")
    views = {}
    for j, name in enumerate(names[1:], 1):
        use = matched if name in ("ij", "ji", "jj", "additive") else np.ones(n, dtype=bool)
        if not use.any():
            views[name] = None
            continue
        views[name] = dict(n=int(use.sum()), changed=int((dp[use, j-1] > EPS).sum()),
                           prediction_change=int((p[use, 0] != p[use, j]).sum()),
                           mean_dp=float(dp[use, j-1].mean(dtype=float)),
                           nll_gain=float((loss[use, j]-loss[use, 0]).mean()),
                           **paired(y[use], p[use, 0], p[use, j]))
    gains = {key:loss[:, j]-loss[:, 0] for j, key in enumerate(names[1:], 1)}
    gains["four_logp"] = -loss[:, 0]+loss[:, 2]+loss[:, 3]-loss[:, 4]
    gains["local_logp"] = info["local_logp"]
    outcomes = {}
    for key, use in dict(matched=matched, mixed=sub["mixed_layout"], unique=matched & sub["unique_template"],
                         other=matched & sub["other"], two=matched & sub["two"]).items():
        if not use.any():
            outcomes[key] = None
            continue
        _, counts = np.unique(donor[use], return_counts=True)
        outcomes[key] = dict(n=int(use.sum()), layouts=len(np.unique(layout[use])),
                             donors=len(counts), max_reuse=int(counts.max()),
                             nonzero_four=int((info["four_norm"][use] > EPS).sum()),
                             mean_four_norm=float(info["four_norm"][use].mean()),
                             gains={k:stratified(x[use], layout[use]) for k, x in gains.items()})
    return dict(views=views, strata=outcomes,
                means={k:float(x.mean()) for k, x in info.items()},
                nonzero_write=int((info["residual_norm"] > EPS).sum()))


def decision(final, tail, replay):
    pair = replay["Pair"]
    matches = pair["strata"]["matched"]
    has_support = matches is not None
    usage = has_support and all(pair["views"][k]["nll_gain"] > 0 for k in ("off", "ij", "additive"))
    primary = {b:final["Pair-"+b]["delta_pp"] > 0 for b in ("Row", "Uniform", "Add", "M2")}
    sustained = {b:tail["Pair-"+b]["mean_pp"] > 0 for b in ("Row", "Add")}
    structure = has_support and matches["nonzero_four"] > 0
    return dict(structural_response=structure, matched_support=has_support, usage=usage,
                fixed_endpoint=primary, sustained=sustained,
                replication_signal=structure and usage and all(primary.values()) and all(sustained.values()))
