"""Rebuild paired length contributions, stability and within-checkpoint contrasts."""
from itertools import permutations

import numpy as np

from directional_joint_report import matrix, metrics, paired, panels
from directional_replication_stats import ci, draws
from dpti_replay import check
from scales_joint_replay import TAGS, PAIRS, VIEWS, FIELDS, EPS, PEAKS
from scales_joint_support import masks
from xgnid.scales_joint import DEPTH


def f1(y,p):
    return 100*metrics(matrix(y,p))["macro_f1"]


LENGTHS = ("ten_pp","twenty_pp","other_pp","no10_pp","no20_pp","no10_20_pp")


def lengths(y,n,a,b):
    """Average all six orders of replacing three disjoint strata in the full matrix."""
    group = np.where(n==10,1,np.where(n==20,2,4))
    score = {i:f1(y,np.where(group&i,a,b)) for i in range(8)}
    out = np.zeros(3)
    for ordering in permutations(range(3)):
        before = 0
        for j in ordering:
            after = before|(1<<j)
            out[j] += (score[after]-score[before])/6.
            before = after
    check(abs(out.sum()-(score[7]-score[0])) < 1e-10,"Length decomposition")
    result = dict(zip(LENGTHS[:3],out.tolist()))
    for j,key in enumerate(LENGTHS[3:],1):
        keep = (group&j)==0
        result[key] = f1(y[keep],a[keep])-f1(y[keep],b[keep]) if keep.any() else None
    return result


def endpoint(rows,flags,pred,selected,tag):
    y, _, n = rows.T[:3]
    by_pair = {}
    for a,b in PAIRS:
        x,z = selected[a][tag],selected[b][tag]
        by_pair[a+"-"+b] = dict(delta_pp=100*(x["macro_f1"]-z["macro_f1"]),
            nll_gain=z["val_nll"]-x["val_nll"], **paired(y,pred[a],pred[b]),
            **lengths(y,n,pred[a],pred[b]))
    sub = masks(rows,flags)
    sub.update({f"n{k:02d}":n==k for k in range(1,21)})
    return dict(contrasts=by_pair,subgroups=panels(rows,pred,pairs=PAIRS,extra=sub))


def combine(rows,runs,predictions,reps):
    simulations = draws(rows,predictions,reps)
    result = {}
    for tag in TAGS:
        out = result[tag] = {}
        for a,b in PAIRS:
            key = a+"-"+b
            samples,values = [],[]
            for seed,run in runs.items():
                delta = simulations[seed,tag,a]-simulations[seed,tag,b]
                row = run["endpoints"][tag]["contrasts"][key]
                row["group_ci95_pp"] = ci(delta)
                samples.append(delta)
                values.append(row)
            out[key] = dispersion([v["delta_pp"] for v in values])
            out[key]["group_ci95_pp"] = ci(np.mean(samples,axis=0))
            for name in LENGTHS:
                col = [v[name] for v in values]
                out[key][name] = None if None in col else float(np.mean(col))
    return result


def dispersion(values):
    x = np.asarray(values,dtype=float)
    return dict(mean_pp=float(x.mean()),sd_pp=float(x.std(ddof=1)),positive=int((x>0).sum()),
                minimum_pp=float(x.min()),maximum_pp=float(x.max()))


def response(peak,mask):
    ref,l,p,ul,up,skip = peak[mask].astype(float).T
    high,ordinary = np.maximum(l,p),np.maximum(ul,up)
    def ratio(x,y):
        ok = (x>EPS)&(y>0)
        q = np.percentile(100*x[ok]/y[ok],[10,50,90]).tolist() if ok.any() else None
        return dict(n=int(ok.sum()),pct=q,peak_sum_ratio=float(x.sum()/y.sum()) if y.sum() else None)
    return dict(eligible=len(ref),layout=int((l>EPS).sum()),content=int((p>EPS).sum()),
                unmatched=int(skip.sum()),high_vs_M2=ratio(high,ref),
                content_vs_U=ratio(p,up),layout_vs_U=ratio(l,ul))


def intervention(rows,mask,pred,nll,dp,change,j):
    if not mask.any():
        return dict(n=0)
    y,p,q = rows[mask,0],pred[mask,0],pred[mask,j]
    prob = dp[mask,j-1]
    return dict(n=len(y),written=int((change[mask,j-1]>EPS).sum()),
                probability_changed=int((prob>EPS).sum()),flips=int((p!=q).sum()),
                **paired(y,p,q),nll_gain=float((nll[mask,j]-nll[mask,0]).mean()),
                max_dp=float(prob.max()))


def frozen(rows,flags,results,selected,traces):
    n,h = rows[:,2:4].T
    strata = masks(rows,flags)
    strata["all"] = n>0
    out = {}
    for tag in TAGS:
        out[tag] = {}
        for arm,views in VIEWS.items():
            data = results[tag,arm]
            check(set(data)==set(FIELDS),"Unexpected frozen fields")
            pred,nll,dp,change,peak = (data[k] for k in FIELDS)
            ref = selected[arm][tag]
            check(pred.shape==nll.shape==(len(n),len(views)) and pred.dtype==np.uint8 and pred.max()<8
                  and dp.shape==change.shape==(len(n),len(views)-1) and peak.shape==(len(n),len(PEAKS))
                  and all(v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0
                          for v in (nll,dp,change,peak)) and dp.max()<=1 and (peak[:,5]<=1).all()
                  and np.array_equal(pred[:,0],traces[arm][ref["epoch"]])
                  and abs(nll[:,0].mean(dtype=float)-ref["val_nll"])<=1e-5,"Frozen native drift")
            k = DEPTH[arm]
            eligible = n>=k
            content = eligible & (h>0)
            check(not peak[~eligible,1:].any() and not peak[~content,2::2].any(),
                  "Unsupported scale response")
            if arm in ("S1","U2"):
                check(np.array_equal(peak[:,1:3],peak[:,3:5]),"Ordinary control drift")
            nll = nll.astype(float)
            result = out[tag][arm] = dict(response={m:response(peak,eligible&strata[m])
                for m in ("all","ten","twenty","other","empty","partial","full")},effects={})
            for j,view in enumerate(views[1:],1):
                valid = eligible.copy()
                if view=="U3":           # also replaces J2
                    valid = n>=2
                if view in ("no_P","no_mixed","donor","swap"):
                    valid &= content
                if view=="no_mixed":
                    valid &= strata["mixed"+str(k)]
                if view in ("donor","swap"):
                    valid &= strata[view]
                null = change[:,j-1]==0
                check(not change[~valid,j-1].any() and not (dp[null,j-1]>EPS).any()
                      and np.array_equal(pred[null,j],pred[null,0])
                      and np.allclose(nll[null,j],nll[null,0],atol=1e-6,rtol=1e-6),
                      "Unsupported or zero-change intervention")
                names = ["ten","twenty","other","two","empty","partial","full","unique_template"]
                if view=="donor":
                    names += ["donor","mixed_layout","matched_other","matched"+str(k)]
                elif view=="swap":
                    names += ["swap","interior","fixed_pairs","fixed_margins"]
                sections = dict(all=strata["all"],eligible=valid)
                sections.update({name:valid&strata[name] for name in names})
                effect = {m:intervention(rows,z,pred,nll,dp,change,j) for m,z in sections.items()}
                y = rows[:,0]
                effect["all"]["delta_pp"] = f1(y,pred[:,0])-f1(y,pred[:,j])
                effect["all"].update(lengths(y,n,pred[:,0],pred[:,j]))
                result["effects"][view] = effect
    return out
