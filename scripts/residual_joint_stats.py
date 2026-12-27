"""Matched estimates from per-row anonymous evidence, no fitting or model import for scoring."""
import numpy as np

from directional_cf_report import unpack
from directional_joint_report import matrix, metrics, paired, panels
from directional_replication_stats import ci, draws
from dpti_replay import check
from residual_joint_replay import (TAGS, PAIRS, VIEWS, FIELDS, EPS, available)


def f1(y, p):
    return 100*metrics(matrix(y, p))["macro_f1"]


def lengths(y, size, a, b):
    """Exact two-player decomposition on the *full* confusion matrix."""
    ten = size == 10
    fa, fb = f1(y, a), f1(y, b)
    t = f1(y, np.where(ten, a, b))
    other = f1(y, np.where(ten, b, a))
    left, right = ((t-fb)+(fa-other))/2, ((other-fb)+(fa-t))/2
    check(abs(left+right-(fa-fb)) < 1e-10, "Length contributions do not add up")
    sub = f1(y[~ten], a[~ten])-f1(y[~ten], b[~ten]) if (~ten).any() else None
    return dict(ten_pp=left, other_pp=right, excluding_ten_pp=sub)


def masks(rows, flags):
    n, dual, unique = rows[:, 2], rows[:, 4], rows[:, 6]
    b = available(flags, "B")
    return dict(ten=n == 10, other=n != 10, dual5=(dual == 1) & (n >= 5), short=n <= 4,
                partial_both=flags[:, 0] == 1, support=b, outside=~b,
                support_ten=b & (n == 10), support_other=b & (n != 10),
                support_unique=b & (unique == 1), support_both=b & (flags[:, 0] == 1),
                common_BO=b & available(flags, "O"), common_BF=b & available(flags, "F"),
                common_BOF=b & available(flags, "O") & available(flags, "F"),
                B_without_F=b & ~available(flags, "F"), F_without_B=~b & available(flags, "F"))


def endpoint(rows, flags, pred, selected, tag):
    y, _, n = rows.T[:3]
    by_pair = {}
    for a, b in PAIRS:
        x, z = selected[a][tag], selected[b][tag]
        by_pair[a+"-"+b] = dict(delta_pp=100*(x["macro_f1"]-z["macro_f1"]),
            nll_gain=z["val_nll"]-x["val_nll"], **paired(y, pred[a], pred[b]),
            **lengths(y, n, pred[a], pred[b]))
    return dict(contrasts=by_pair, subgroups=panels(rows, pred, pairs=PAIRS, extra=masks(rows, flags)))


def combine(rows, runs, predictions, reps):
    """Share group draws across seeds. Never replicate a row for each seed."""
    simulations = draws(rows, predictions, reps)
    result = {}
    for tag in TAGS:
        out = result[tag] = {}
        for a, b in PAIRS:
            key = a+"-"+b
            values, samples = [], []
            for seed, run in runs.items():
                delta = simulations[seed, tag, a]-simulations[seed, tag, b]
                row = run["endpoints"][tag]["contrasts"][key]
                row["group_ci95_pp"] = ci(delta)
                samples.append(delta)
                values.append(row)
            arr = np.array([v["delta_pp"] for v in values])
            out[key] = dict(mean_pp=float(arr.mean()), sd_pp=float(arr.std(ddof=1)),
                            minimum_pp=float(arr.min()), maximum_pp=float(arr.max()),
                            positive=int((arr > 0).sum()), group_ci95_pp=ci(np.mean(samples, axis=0)))
            for name in ("ten_pp", "other_pp", "excluding_ten_pp"):
                col = [v[name] for v in values]
                out[key][name] = None if None in col else float(np.mean(col))
    return result


def quantiles(a):
    return np.percentile(a, [10, 50, 90]).tolist() if len(a) else None


def response(base, delta, support, mask):
    active = mask & (delta > EPS)
    valid = active & (base > 0)
    ratio = 100*delta[valid].astype(float)/base[valid]
    return dict(n=int(mask.sum()), eligible=int((support & mask).sum()),
                written=int(active.sum()), ratio_n=len(ratio), ratio_pct=quantiles(ratio),
                absolute_peak=quantiles(delta[active]))


def intervention(rows, mask, pred, nll, dp, j):
    count = int(mask.sum())
    if not count:
        return dict(n=0)
    y, p, q = rows[mask, 0], pred[mask, 0], pred[mask, j]
    prob = dp[mask, j-1]
    return dict(n=count, probability_changed=int((prob > EPS).sum()),
                flips=int((p != q).sum()), **paired(y, p, q),
                nll_gain=float((nll[mask, j]-nll[mask, 0]).mean()), max_dp=float(prob.max()))


def frozen(rows, flags, blob, selected, traces):
    raw = unpack(blob)
    check(set(raw) == {f"{t}_{k}_{s}" for t in TAGS for k in VIEWS for s in FIELDS},
          "Unexpected frozen fields")
    strata = masks(rows, flags)
    strata["all"] = np.ones(len(rows), dtype=bool)
    result = {}
    for tag in TAGS:
        out = result[tag] = {}
        for arm, views in VIEWS.items():
            pred, nll, dp, peak = (raw[f"{tag}_{arm}_{k}"] for k in FIELDS)
            ref = selected[arm][tag]
            shape = len(rows), len(views)
            check(pred.shape == nll.shape == peak.shape == shape and dp.shape == (len(rows), len(views)-1)
                  and pred.dtype == np.uint8 and pred.max() < 8
                  and all(v.dtype == np.float32 and np.isfinite(v).all() and v.min() >= 0
                          for v in (nll, dp, peak)) and dp.max() <= 1.
                  and np.array_equal(pred[:, 0], traces[arm][ref["epoch"]])
                  and abs(nll[:, 0].mean(dtype=float)-ref["val_nll"]) <= 1e-5, "Frozen native drift")
            nll = nll.astype(float)
            for view in views:
                if view == "M2":
                    continue
                j = views.index(view)
                delta = peak[:, j if j else 1]
                check(not delta[~available(flags, view)].any(), "Unsupported write")
                null = delta == 0
                check(np.array_equal(pred[null, j], pred[null, 1])
                      and np.allclose(nll[null, j], nll[null, 1], atol=1e-6, rtol=1e-6),
                      "Zero-write prediction changed")
            support = available(flags, arm)
            check(not (dp[~support, 0] > EPS).any(), "Probability changed outside support")
            if arm == "B":
                pure = (rows[:, 3] == 0) | (rows[:, 3] == rows[:, 2])
                check(not (dp[pure, views.index("F")-1] > EPS).any(), "Single-stratum mismatch")
            out[arm] = dict(response={k: response(peak[:, 0], peak[:, 1], support, mask)
                                       for k, mask in strata.items()}, effects={})
            for j, view in enumerate(views[1:], 1):
                effect = {k: intervention(rows, m, pred, nll, dp, j) for k, m in strata.items()}
                effect["all"]["delta_pp"] = f1(rows[:, 0], pred[:, 0])-f1(rows[:, 0], pred[:, j])
                effect["all"].update(lengths(rows[:, 0], rows[:, 2], pred[:, 0], pred[:, j]))
                out[arm]["effects"][view] = effect
    return result
