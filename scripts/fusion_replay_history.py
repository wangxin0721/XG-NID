"""Recount prediction-only stability and the 20-packet contribution without interpolation."""
import numpy as np

from directional_joint_report import matrix, metrics
from dpti_replay import LABELS, check
from scales_joint_stats import lengths

TAIL = 10


def masks(rows):
    y, _, n, h, dual, u, t = rows.T
    groups = dict(all=n>0, one=n==1, two=n==2, n3_9=(n>=3)&(n<=9), ten=n==10,
                  n11_19=(n>10)&(n<20), twenty=n==20, shorter=n<20,
                  near=(n>=15)&(n<20), packet_unique=u==1, template_unique=t==1,
                  without_mirai_ddos=(y!=4)&(y!=6))
    conditions = dict(dual=dual==1, one_way=dual==0, empty=h==0, partial=(h>0)&(h<n), full=h==n)
    conditions.update({name:y==j for j,name in enumerate(LABELS)})
    groups.update(conditions)
    for label, use in (("twenty",n==20), ("shorter", n!=20)):
        for key, mask in conditions.items():
            groups[label+"_"+key] = mask & use
        groups[label+"_unique"] = use & (t==1)
        groups[label+"_no_major"] = use & (y!=4) & (y!=6)
    return groups


def attribution(y, n, pair, control):
    # Marginal contribution of replacing the 20-packet predictions in all six orders.
    def classes(p):
        return np.array(metrics(matrix(y,p))["f1"])*100/8
    effect = np.zeros(8)
    for before, weight in (((),2), ((10,),1), ((-1,),1), ((10,-1),2)):
        rest = (n!=10)&(n!=20)
        swap = ((10 in before)&(n==10)) | ((-1 in before)&rest)
        p = np.where(swap, pair, control)
        effect += weight*(classes(np.where(n==20, pair, p))-classes(p))/6
    values = lengths(y, n, pair, control)
    check(abs(effect.sum()-values["twenty_pp"]) < 1.e-9, "Twenty-packet attribution")
    return dict(**values, twenty_per_class_pp=effect.tolist())


def movements(y, pred, mask):
    if not mask.any():
        return None
    hit = pred[:,mask] == y[mask]
    flips = pred[1:,mask]!=pred[:-1,mask]
    return dict(n=int(mask.sum()), flips=int(flips.sum()), churn=float(flips.mean()),
                repeated=int((flips.sum(0)>=2).sum()), always_wrong=int((~hit[1:]).all(0).sum()),
                ever_wrong=int((~hit[1:]).any(0).sum()), repairs=int((hit[1:]&~hit[:-1]).sum()),
                harms=int((~hit[1:]&hit[:-1]).sum()), errors=(~hit[1:]).sum(1).tolist())


def correct_comparison(rows, p, q, mask):
    if not mask.any():
        return None
    a, b = p[...,mask]==rows[mask,0], q[...,mask]==rows[mask,0]
    return dict(n=int(mask.sum()), fixed=int((a&~b).sum()), lost=int((~a&b).sum()),
                both_wrong=int((~a&~b).sum()), net=int(a.sum()-b.sum()))


def history(rows, traces, ledger):
    y, _, n = rows.T[:3]
    groups = masks(rows)
    series, results = {}, {}
    check(len(ledger)==41, "Need all epoch records")
    for arm in ("Row","Pair","M2"):
        p = traces[arm].astype(int)
        check(p.shape==(41,len(rows)) and p.min()>=0 and p.max()<8, "Prediction shape")
        trajectory, scores = [], []
        for e, pred in enumerate(p):
            stat = metrics(matrix(y,pred))
            recorded = ledger[e]["arms"][arm]
            check(recorded["wrong"]==stat["wrong"] and abs(recorded["macro_f1"]-stat["macro_f1"])<1.e-12,
                  "Archived validation trajectory")
            scores.append(100*np.array(stat["f1"]))
            trajectory.append(dict(epoch=e, macro_pct=100*stat["macro_f1"], wrong=stat["wrong"],
                                   nll=recorded["val_nll"], class_pct=scores[-1].tolist(),
                                   flips=int((pred!=p[e-1]).sum()) if e else None))
        series[arm] = np.array(scores).mean(1)
        classes = np.array(scores[-TAIL:])
        rates = classes.mean(1)
        cov = ((classes-classes.mean(0))*(rates-rates.mean())[:,None]).sum(0)/(8*(TAIL-1))
        check(abs(cov.sum()-rates.var(ddof=1))<1.e-9, "Class covariance identity")
        changes = np.diff(series[arm][-TAIL-1:])
        losses = np.array([r["nll"] for r in trajectory[-TAIL:]])
        running = series[arm][-TAIL-1:]
        results[arm] = dict(epochs=trajectory, mean_pct=float(rates.mean()), sd_pp=float(rates.std(ddof=1)),
             worst_step_drop_pp=max(0.,float(-changes.min())),
             peak_to_trough_pp=float((np.maximum.accumulate(running)-running).max()),
             mean_nll=float(losses.mean()), sd_nll=float(losses.std(ddof=1)),
             class_cov_pp2=cov.tolist(), class_mean_pct=classes.mean(0).tolist(),
             conditions={name:movements(y,p[-TAIL-1:],use) for name,use in groups.items()})
    pair = traces["Pair"]
    comparisons = {}
    for k in ("Row","M2"):
        base = traces[k]
        d = series["Pair"]-series[k]
        parts = []
        for e in range(1,41):
            a = attribution(y,n,pair[e],base[e])
            a.update(epoch=e, gain_pp=float(d[e]), overlap=correct_comparison(rows,pair[e],base[e],n>0),
                     twenty=correct_comparison(rows,pair[e],base[e],n==20))
            parts.append(a)
        tail = np.array([[r[key] for key in ("ten_pp","twenty_pp","other_pp")] for r in parts[-TAIL:]])
        conditions = {name:correct_comparison(rows,pair[-TAIL:],base[-TAIL:],mask)
                      for name,mask in groups.items()}
        comparisons[k] = dict(epochs=parts, tail_net_counts=conditions, tail_pp=float(d[-TAIL:].mean()),
                tail_wins=int((d[-TAIL:]>0).sum()), contribution_mean=tail.mean(0).tolist(),
                contribution_positive=(tail>0).sum(0).tolist(),
                tail_twenty_class_pp=np.mean([x["twenty_per_class_pp"] for x in parts[-TAIL:]],axis=0).tolist())
    row, candidate = results["Row"], results["Pair"]
    signs = dict(higher_mean=row["mean_pct"]>candidate["mean_pct"], lower_sd=row["sd_pp"]<candidate["sd_pp"],
                 lower_churn=row["conditions"]["all"]["churn"]<candidate["conditions"]["all"]["churn"],
                 fewer_repeated=row["conditions"]["all"]["repeated"]<candidate["conditions"]["all"]["repeated"])
    return dict(class_order=LABELS, first_tail_epoch=31, transition_origin=30, arms=results,
                pair_minus=comparisons, row_advantages=signs)
